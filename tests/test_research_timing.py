"""V1.3 step 4: market timing (择时) research."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.market.engine import classify_market
from backend.research.timing import (
    evaluate, exposures, ma_robustness, market_features, simulate, tool_states,
)


def _bars(rows):
    return pd.DataFrame(rows, columns=["ts_code", "trade_date", "close", "high", "pre_close", "is_st"])


def test_limit_days_follow_the_board_and_st_rules():
    f = market_features(_bars([
        ("000001.SZ", "d1", 11.00, 11.00, 10.00, 0),   # main board +10%: limit up
        ("300001.SZ", "d1", 12.00, 12.00, 10.00, 0),   # ChiNext +20%: limit up
        ("300002.SZ", "d1", 11.00, 11.00, 10.00, 0),   # ChiNext +10%: not a limit
        ("000002.SZ", "d1", 10.50, 10.50, 10.00, 1),   # ST +5%: limit up
        ("000003.SZ", "d1", 10.50, 11.00, 10.00, 0),   # touched the limit, closed below: broken
        ("000004.SZ", "d1", 9.00, 9.20, 10.00, 0),     # limit down
        ("001001.SZ", "d1", 14.40, 14.40, 10.00, 0),   # +44%: a new listing, not a limit day
    ]))
    row = f.loc["d1"]
    assert (row["limit_up"], row["broken"], row["limit_down"]) == (3, 1, 1)
    assert row["total"] == 7 and row["advance"] == 6 and row["breadth"] == pytest.approx(6 / 7)
    assert row["success_rate"] == pytest.approx(3 / 4)


def test_streak_and_yesterdays_limit_ups():
    rows = []
    for code, closes in {"000001.SZ": [10, 11, 12.1, 13.31, 13.0], "000002.SZ": [10, 11, 10.5, 11.55, 12.71]}.items():
        for k in range(1, len(closes)):
            rows.append((code, f"d{k}", closes[k], closes[k], closes[k - 1], 0))
    f = market_features(_bars(rows))
    assert list(f["max_consecutive"]) == [1, 2, 3, 2]
    # d2: only yesterday's (d1) limit-ups count: both stocks, +10% and -4.5%.
    assert f.loc["d2", "yesterday_perf"] == pytest.approx((10.0 + (10.5 / 11 - 1) * 100) / 2, abs=1e-6)
    # d4: both were limit-up on d3; one fell, one rose.
    assert f.loc["d4", "yesterday_perf"] == pytest.approx(((13.0 / 13.31 - 1) + (12.71 / 11.55 - 1)) * 50, abs=1e-6)
    assert f.loc["d3", "yesterday_perf"] == pytest.approx((12.1 / 11 - 1) * 100, abs=1e-6)  # only stock 1


def _index(opens, closes):
    days = [f"2026{k:04d}" for k in range(1, len(closes) + 1)]
    return pd.DataFrame({"open": opens, "close": closes}, index=days)


def test_position_changes_at_the_next_open_and_pays_for_the_change():
    idx = _index([10, 10.5, 9.0], [10, 10.0, 9.9])
    full = simulate(idx, pd.Series(1.0, index=idx.index), cost=0.0)
    assert list(full.round(10)) == pytest.approx([1.0, 1.0, 0.99])
    # The first row is the starting position. "Buy" decided at day 2's close fills at day 3's open:
    # day 3's gap down is missed, its intraday move is held, and the change pays 0.1%.
    buy = simulate(idx, pd.Series([0.0, 1.0, 1.0], index=idx.index), cost=0.001)
    assert buy.iloc[1] == pytest.approx(1.0)
    assert buy.iloc[2] == pytest.approx((1 - 0.001) * (9.9 / 9.0))
    # "Sell" decided at day 2's close: the night (10.0 -> 9.0) is still held, then sold at the open.
    sell = simulate(idx, pd.Series([1.0, 0.0, 0.0], index=idx.index), cost=0.001)
    assert sell.iloc[1] == pytest.approx(1.0)
    assert sell.iloc[2] == pytest.approx((9.0 / 10.0) * (1 - 0.001))


def test_moving_average_rules_and_flat_comparison():
    closes = list(np.linspace(10, 12, 70)) + list(np.linspace(12, 10, 30))
    idx = _index(closes, closes)
    features = pd.DataFrame({"breadth": 0.6}, index=idx.index)
    states = pd.DataFrame({"tool_exposure": 0.5, "tool_cap": 0.5}, index=idx.index)
    rules = exposures(idx, features, states)
    assert rules["ma20"].iloc[:19].isna().all() and rules["ma20"].iloc[60] == 1.0 and rules["ma20"].iloc[-1] == 0.0
    assert rules["breadth10"].iloc[-1] == 1.0 and rules["combo"].iloc[-1] == pytest.approx(1 / 3)
    res = evaluate(idx, rules, start=idx.index[60], split=idx.index[80], cost=0.0)
    half = res["全部"]["half"]
    assert half["flat_return"] == pytest.approx(half["return"]) and half["switches"] == 0
    assert half["return_no_cost"] == pytest.approx(half["return"])


def test_tool_states_use_the_live_engine_mapping():
    features = pd.DataFrame({"total": [1000], "advance": [800], "decline": [200], "limit_up": [60], "limit_down": [0],
                             "broken": [20], "max_consecutive": [5], "breadth": [0.8], "success_rate": [0.75],
                             "yesterday_perf": [3.0]}, index=["d1"])
    s = tool_states(features, pd.Series({"d1": 1.0})).loc["d1"]
    state, _, exposure = classify_market(s["score"])
    assert s["state"] == state and s["tool_exposure"] == exposure
    assert s["tool_cap"] == (0.5 if state in ("亢奋", "强势", "偏强", "中性") else 0.2)


def test_moving_average_neighbours_match_the_rule():
    closes = list(np.linspace(10, 12, 70)) + list(np.linspace(12, 10, 30))
    idx = _index(closes, closes)
    rows = ma_robustness(idx, start=idx.index[60], split=idx.index[80], end=idx.index[-1], windows=(20, 60))
    assert [r["window"] for r in rows] == [20, 60]
    rule = exposures(idx, pd.DataFrame({"breadth": 0.6}, index=idx.index),
                     pd.DataFrame({"tool_exposure": 0.5, "tool_cap": 0.5}, index=idx.index))
    same = evaluate(idx, rule[["ma60"]], start=idx.index[60], split=idx.index[80])["样本外"]["ma60"]
    assert rows[1]["return_样本外"] == pytest.approx(same["return"])
    assert rows[1]["switches_样本外"] == same["switches"]
