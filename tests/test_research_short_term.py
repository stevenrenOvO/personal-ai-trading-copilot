"""V1.3 step 5: the short-term picks are traded the way the page can be followed (offline)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from backend.research.band_backtest import Costs
from backend.research.short_term import analyse, collect_picks, evaluate, markdown, price_panel

DAYS = [f"202609{d:02d}" for d in (1, 2, 3, 4, 7, 8, 9)]


def _bars(rows):
    out = []
    for code, values in rows.items():
        prev = None
        for day, (o, h, l, c, pre) in zip(DAYS, values):
            out.append({"ts_code": code, "trade_date": day, "open": o, "high": h, "low": l, "close": c,
                        "pre_close": pre if pre is not None else (prev if prev is not None else c)})
            prev = c
    return pd.DataFrame(out)


def test_limit_up_open_is_not_bought_and_locked_limit_down_moves_the_sale():
    bars = _bars({
        "000001.SZ": [(10, 10, 10, 10, None), (10.2, 10.5, 10, 10.4, None), (10.4, 10.6, 10.3, 10.5, None),
                      (10.5, 10.6, 10.4, 10.5, None), (10.5, 10.6, 10.4, 10.5, None), (10.5, 10.5, 10.5, 10.5, None),
                      (10.5, 10.5, 10.5, 10.5, None)],
        "000002.SZ": [(10, 10, 10, 10, None), (11, 11, 11, 11, 10), (11, 11, 11, 11, None), (11, 11, 11, 11, None),
                      (11, 11, 11, 11, None), (11, 11, 11, 11, None), (11, 11, 11, 11, None)],
        "000003.SZ": [(10, 10, 10, 10, None), (10, 10.2, 9.9, 10, None), (9.0, 9.0, 9.0, 9.0, 10),  # locked down
                      (8.8, 9.2, 8.7, 9.0, 9.0), (9.0, 9.1, 8.9, 9.0, None), (9.0, 9.1, 8.9, 9.0, None),
                      (9.0, 9.1, 8.9, 9.0, None)],
    })
    picks = {DAYS[0]: [{"ts_code": "000001.SZ", "tier": "A"}, {"ts_code": "000002.SZ", "tier": "A"},
                       {"ts_code": "000003.SZ", "tier": "B"}]}
    costs = Costs(position_value=None, slippage=0, stamp_tax_rate=0, commission_rate=0)
    trades, control = evaluate(picks, price_panel(bars), costs=costs)
    t = trades.set_index("ts_code")
    assert t.loc["000001.SZ", "filled"] and t.loc["000001.SZ", "r1"] == pytest.approx(10.4 / 10.2 - 1)
    assert not t.loc["000002.SZ", "filled"] and "涨停" in t.loc["000002.SZ", "reason"]
    # bought 10.0 on day 2; day 3 is locked at the down limit, so the 1-day sale happens at day 4's open
    assert t.loc["000003.SZ", "r1"] == pytest.approx(8.8 / 10 - 1) and t.loc["000003.SZ", "days1"] == 2
    assert not np.isnan(control.set_index("entry_date").loc[DAYS[1], "c1"])
    result = analyse(trades, control, split=DAYS[3])
    assert result["by_tier"]["A"]["signals"] == 2 and result["by_tier"]["A"]["filled"] == 1
    text = markdown({**result, "generated_at": "now", "costs": costs.to_dict()},
                    period={"start": DAYS[0], "end": DAYS[-1], "split": DAYS[3]})
    assert "A 级" in text and "买不到" in text


def test_dividend_gap_is_not_counted_as_a_loss():
    bars = _bars({"000001.SZ": [(10, 10, 10, 10, None), (10, 10, 10, 10, None), (9.5, 9.5, 9.5, 9.5, 9.5),
                                (9.5, 9.5, 9.5, 9.5, None), (9.5, 9.5, 9.5, 9.5, None), (9.5, 9.5, 9.5, 9.5, None),
                                (9.5, 9.5, 9.5, 9.5, None)]})   # 0.5 yuan dividend on day 3
    trades, _ = evaluate({DAYS[0]: [{"ts_code": "000001.SZ", "tier": "A"}]}, price_panel(bars),
                         costs=Costs(position_value=None, slippage=0, stamp_tax_rate=0, commission_rate=0))
    assert trades["r1"].iloc[0] == pytest.approx(0.0)


def test_picks_are_cached_and_only_new_days_are_built(tmp_path):
    cache = tmp_path / "picks.json"
    built = []

    def build(day):
        built.append(day)
        return [{"ts_code": "000001.SZ", "tier": "A"}]

    collect_picks(None, DAYS[:3], cache, build=build, report=lambda m: None)
    collect_picks(None, DAYS[:5], cache, build=build, report=lambda m: None)
    assert built == DAYS[:5] and set(json.loads(cache.read_text(encoding="utf-8"))) == set(DAYS[:5])
