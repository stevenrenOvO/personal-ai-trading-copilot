"""The backtest must use the same rule the daily page uses, and trade as the tool instructs."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from backend.personal.band_rules import BUY, evaluate
from backend.research.band_backtest import Costs, daily_signals, simulate_trades, trade_stats


def _series(seed: int, n: int = 320) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = np.where((np.arange(n) // 60) % 2 == 0, 0.003, -0.002)   # alternating up/down legs
    close = 10 * np.exp(np.cumsum(drift + rng.normal(0, 0.018, n)))
    vol = 1e6 * np.exp(rng.normal(0, 0.35, n))
    days = pd.bdate_range("2024-01-02", periods=n)
    keep = rng.random(n) > 0.03                                       # a few missing sessions (suspensions)
    return pd.DataFrame({"trade_date": days.strftime("%Y%m%d"), "close": close, "vol": vol})[keep] \
        .reset_index(drop=True)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_vectorised_signals_match_the_daily_rule_day_by_day(seed):
    frame = _series(seed)
    sig = daily_signals(frame)
    verdicts = Counter()
    for t in range(95, len(frame)):
        prefix = frame.iloc[: t + 1]
        expected = evaluate(prefix, last_week_complete=bool(sig["week_complete"].iloc[t]))
        got = sig.iloc[t]
        assert got["entry"] == expected["entry"], (seed, t, got["entry"], expected["entry"])
        verdicts[got["entry"]] += 1
        if expected.get("ma"):
            assert got["stop"] == expected["ma"]["suggested_stop"]
            assert bool(got["broken"]) == expected["ma"]["effective_break"]
            assert int(got["below_streak"]) == expected["ma"]["below_streak"]
    assert len(verdicts) >= 3  # the series exercises several branches


def test_buy_signals_appear_and_match_across_seeds():
    total = Counter()
    for seed in range(1, 25):
        total.update(daily_signals(_series(seed))["entry"])
    assert total[BUY] > 0


def _bars_from(frame: pd.DataFrame) -> pd.DataFrame:
    c = frame["close"]
    return pd.DataFrame({"trade_date": frame["trade_date"], "open": c, "high": c * 1.01, "low": c * 0.99,
                         "close": c, "qfq_open": c, "qfq_high": c * 1.01, "qfq_low": c * 0.99, "qfq_close": c,
                         "vol": frame["vol"]})


def test_trades_follow_the_instructions():
    days = pd.bdate_range("2024-01-02", periods=8).strftime("%Y%m%d")
    sig = pd.DataFrame({"trade_date": days, "entry": ["x", BUY, "x", "x", "x", "x", "x", "x"],
                        "stop": [9.0] * 8, "broken": [False] * 8})
    close = [10, 10, 10.1, 10.3, 10.2, 9.5, 9.4, 9.4]
    bars = pd.DataFrame({"trade_date": days, "open": close, "high": [c * 1.01 for c in close],
                         "low": [c * 0.99 for c in close], "close": close})
    for col in ("open", "high", "low", "close"):
        bars["qfq_" + col] = bars[col]
    bars.loc[5, "low"] = bars.loc[5, "qfq_low"] = 8.8          # day 5 dips under the 9.0 stop
    trades = simulate_trades("000001.SZ", bars, sig, costs=Costs(position_value=None, slippage=0))
    assert len(trades) == 1
    tr = trades[0]
    assert tr["signal_date"] == days[1] and tr["entry_date"] == days[2] and tr["entry_price"] == 10.1
    assert tr["exit_date"] == days[5] and tr["exit_price"] == 9.0 and tr["reason"] == "触及21日线止损"
    assert tr["return"] == pytest.approx(9.0 / 10.1 - 1 - 2 * 0.00025 - 0.0005)

    # A gap-up open above close x 1.02 skips the buy, as the order says.
    bars.loc[2, "qfq_open"] = bars.loc[2, "open"] = 10.3
    skipped = simulate_trades("000001.SZ", bars, sig, costs=Costs(position_value=None, slippage=0))
    assert skipped[0]["status"] == "skipped" and "开盘高于限价" in skipped[0]["reason"]


def test_close_break_sells_next_open_and_min_commission_is_counted():
    days = pd.bdate_range("2024-01-02", periods=6).strftime("%Y%m%d")
    sig = pd.DataFrame({"trade_date": days, "entry": ["x", BUY, "x", "x", "x", "x"],
                        "stop": [8.0] * 6, "broken": [False, False, False, True, False, False]})
    close = [10, 10, 10, 9.6, 9.5, 9.5]
    bars = pd.DataFrame({"trade_date": days, "open": close, "high": close, "low": close, "close": close})
    for col in ("open", "high", "low", "close"):
        bars["qfq_" + col] = bars[col]
    tr = simulate_trades("000001.SZ", bars, sig, costs=Costs(slippage=0, position_value=2000))[0]
    assert tr["exit_date"] == days[4] and tr["exit_price"] == 9.5 and "次日开盘卖出" in tr["reason"]
    assert tr["return"] == pytest.approx(9.5 / 10 - 1 - 2 * 5 / 2000 - 0.0005)  # 5-yuan minimum on 2,000 yuan
    stats = trade_stats([tr, {"status": "skipped"}])
    assert stats["closed"] == 1 and stats["skipped"] == 1 and stats["win_rate"] == 0.0
    assert stats["sample_note"].startswith("样本不足")


def test_path_marks_each_held_close_and_ends_with_the_net_exit():
    days = pd.bdate_range("2024-01-02", periods=6).strftime("%Y%m%d")
    sig = pd.DataFrame({"trade_date": days, "entry": ["x", BUY, "x", "x", "x", "x"],
                        "stop": [8.0] * 6, "broken": [False, False, False, True, False, False]})
    close = [10, 10, 10, 9.6, 9.5, 9.5]
    bars = pd.DataFrame({"trade_date": days, "open": close, "high": close, "low": close, "close": close})
    for col in ("open", "high", "low", "close"):
        bars["qfq_" + col] = bars[col]
    tr = simulate_trades("000001.SZ", bars, sig, costs=Costs(slippage=0, position_value=None), with_path=True)[0]
    assert [d for d, _ in tr["path"]] == list(days[2:5])
    assert tr["path"][1][1] == pytest.approx(0.96) and tr["path"][-1][1] == pytest.approx(1 + tr["return"])


def test_account_holds_at_most_the_slots_and_splits_free_cash():
    from backend.research.band_backtest import portfolio

    def trade(code, entry, exit_, value):
        return {"ts_code": code, "status": "closed", "entry_date": entry, "return": value - 1,
                "path": [(entry, 1.0), (exit_, value)]}

    trades = [trade("A", "20240102", "20240103", 1.10), trade("B", "20240102", "20240103", 1.10),
              trade("C", "20240102", "20240103", 1.10),           # a third stock the same day: no free slot
              trade("A", "20240103", "20240104", 0.90)]           # A again after it was sold
    acc = portfolio(trades, capital=1000.0, slots=2, seeds=range(5))
    assert acc["trades_median"] == 3
    # day 1: 2 x 500 in; day 2: both sold at +10% -> 1100 cash, A re-bought with 1100 / 2 = 550; day 3: -10%
    assert acc["return_median"] == pytest.approx((1100 - 55) / 1000 - 1)
    assert acc["max_drawdown_median"] == pytest.approx(1045 / 1100 - 1)
