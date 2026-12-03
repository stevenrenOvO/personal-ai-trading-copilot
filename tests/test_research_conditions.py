"""V1.3 step 3: the condition panel must describe the same 买点 the daily rule gives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.personal.band_rules import BUY
from backend.research.band_backtest import daily_signals
from backend.research.conditions import CONDITIONS, analyse, markdown, stock_panel
from tests.test_band_backtest import _series


def _bars(frame: pd.DataFrame) -> pd.DataFrame:
    c = frame["close"]
    return pd.DataFrame({"trade_date": frame["trade_date"], "open": c * 0.995, "high": c * 1.01, "low": c * 0.99,
                         "close": c, "vol": frame["vol"], "qfq_open": c * 0.995, "qfq_high": c * 1.01,
                         "qfq_low": c * 0.99, "qfq_close": c})


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_all_conditions_together_are_exactly_the_buy_point(seed):
    frame = _series(seed)
    panel = stock_panel(_bars(frame), "000001.SZ")
    sig = daily_signals(frame).set_index("trade_date")
    together = np.ones(len(panel), dtype=bool)
    for key in CONDITIONS:
        together &= panel[key].to_numpy()
    assert (together == (sig.loc[panel["trade_date"], "entry"].to_numpy() == BUY)).all()


def test_forward_returns_buy_at_the_next_open():
    frame = _series(4)
    bars = _bars(frame)
    panel = stock_panel(bars, "000001.SZ").set_index("trade_date")
    day = panel.index[10]
    t = bars.index[bars["trade_date"] == day][0]
    assert panel.loc[day, "r5"] == pytest.approx(bars["qfq_close"][t + 5] / bars["qfq_open"][t + 1] - 1)


def test_analysis_and_report_cover_every_condition():
    parts = [stock_panel(_bars(_series(s)), f"00000{s}.SZ") for s in range(1, 7)]
    panel = pd.concat(parts, ignore_index=True)
    for h in (5, 10, 20):
        panel[f"x{h}"] = panel[f"r{h}"] - panel.groupby("trade_date")[f"r{h}"].transform("mean")
    result = analyse(panel, oos_start="20240901")
    assert set(result["leave_one_out"]) == set(CONDITIONS)
    text = markdown({**result, "generated_at": "now"}, period={"start": "a", "end": "b", "oos_start": "c"})
    assert "去掉一个条件" in text and "样本外" in text
