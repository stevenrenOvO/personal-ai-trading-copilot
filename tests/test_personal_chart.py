"""V1.3 step 6: the stock K-line chart reads the same bars and rule as the stock's status."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from backend.personal.band_rules import BUY, evaluate
from tests.test_api_v1 import _call, _make_runtime
from tests.test_personal_v12 import BASE, bars


@pytest.fixture
def qfq(monkeypatch):
    closes = BASE + [14.4]
    frame = bars(closes, [1e6] * (len(closes) - 1) + [2e6], start="2026-04-01")
    monkeypatch.setattr("backend.data.providers.tencent.fetch_qfq_daily", lambda code, **kw: frame.copy())
    monkeypatch.setattr("backend.personal.service.evaluation_day", lambda runtime: frame["trade_date"].iloc[-1])
    return frame


def _chart(runtime, query="ts_code=000001.SZ"):
    code, data = _call("GET", f"/personal/chart?{query}", runtime)
    assert code == 200, data
    return data["data"]


def test_chart_matches_the_stock_status(tmp_path, qfq):
    runtime = _make_runtime(tmp_path)
    assert _call("POST", "/personal/watchlist", runtime, {"ts_code": "000001.SZ"})[0] == 200
    status = _call("GET", "/personal/watchlist/status", runtime)[1]["data"]["items"][0]
    chart = _chart(runtime, "ts_code=000001.SZ&days=60")

    assert chart["entry"] == status["entry"] == BUY and chart["consistent"] is True
    assert len(chart["bars"]) == 60 and chart["bars"][-1]["d"] == qfq["trade_date"].iloc[-1]
    assert chart["bars"][-1]["entry"] == BUY and chart["buy_points"] == [qfq["trade_date"].iloc[-1]]
    assert chart["stop_now"] == status["ma"]["suggested_stop"] == chart["bars"][-1]["stop"]
    # MA21 over the full series, not just the 60 bars shown.
    ma = qfq["close"].rolling(21).mean()
    for row, expect in zip(chart["bars"], ma.iloc[-60:]):
        assert row["ma21"] == pytest.approx(expect, abs=1e-3)
    assert chart["bars"][-1]["dif"] == pytest.approx(status["macd"]["dif"], abs=1e-4)
    assert chart["bars"][-1]["dea"] == pytest.approx(status["macd"]["dea"], abs=1e-4)


def test_every_day_on_the_chart_is_the_rule_on_that_day(tmp_path, qfq):
    chart = _chart(_make_runtime(tmp_path))
    dates = list(qfq["trade_date"])
    week = [datetime.strptime(d, "%Y%m%d").isocalendar()[:2] for d in dates]
    for row in chart["bars"][-40:]:
        i = dates.index(row["d"])
        complete = week[i + 1] != week[i] if i + 1 < len(dates) else None
        assert row["entry"] == evaluate(qfq.iloc[: i + 1], last_week_complete=complete)["entry"], row["d"]


@pytest.mark.parametrize("week_done", [True, False])
def test_calendar_week_end_is_used_for_the_last_bar(tmp_path, qfq, monkeypatch, week_done):
    # The trading calendar knows whether the last bar closes its week (holidays); the chart must
    # use that answer exactly as the stock status does.
    monkeypatch.setattr("backend.personal.service._week_complete", lambda runtime, last: week_done)
    runtime = _make_runtime(tmp_path)
    assert _call("POST", "/personal/watchlist", runtime, {"ts_code": "000001.SZ"})[0] == 200
    status = _call("GET", "/personal/watchlist/status", runtime)[1]["data"]["items"][0]
    chart = _chart(runtime)
    assert chart["consistent"] is True and chart["entry"] == status["entry"]
    assert chart["entry"] == evaluate(qfq, last_week_complete=week_done)["entry"]


def test_range_is_limited_to_the_offered_choices(tmp_path, qfq):
    runtime = _make_runtime(tmp_path)
    assert _chart(runtime, "ts_code=000001.SZ&days=999")["days"] == 120
    assert len(_chart(runtime, "ts_code=000001.SZ&days=250")["bars"]) == len(qfq)  # fewer bars than asked
    assert _chart(runtime, "ts_code=000001.SZ&days=abc")["days"] == 120
    assert _call("GET", "/personal/chart?ts_code=", runtime)[0] == 400


def test_holding_adds_cost_and_exit_stop(tmp_path, qfq):
    runtime = _make_runtime(tmp_path)
    entry_date = qfq["trade_date"].iloc[-10]
    assert _call("POST", "/personal/watchlist", runtime, {"ts_code": "000001.SZ"})[0] == 200
    assert _call("POST", "/personal/watchlist/hold", runtime,
                 {"ts_code": "000001.SZ", "cost": 13.7, "shares": 100, "entry_date": entry_date})[0] == 200
    chart = _chart(runtime)
    assert chart["holding"]["entry_date"] == entry_date
    assert chart["holding"]["cost"] == pytest.approx(13.7, abs=1e-3)
    assert chart["exit"]["stop"] is not None


def test_no_bars_is_reported_not_drawn(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.data.providers.tencent.fetch_qfq_daily", lambda code, **kw: pd.DataFrame())
    monkeypatch.setattr("backend.personal.service.evaluation_day", lambda runtime: "20261127")
    chart = _chart(_make_runtime(tmp_path))
    assert chart["bars"] == [] and chart["reason"]
