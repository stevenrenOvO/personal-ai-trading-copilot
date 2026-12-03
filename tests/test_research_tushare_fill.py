"""Filling the research history from Tushare's whole-market daily bars."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.research import tushare_fill as tf
from backend.research.store import ResearchStore


def _day_rows(code, rows):
    return pd.DataFrame([{"ts_code": code, "trade_date": d, "open": o, "high": h, "low": l, "close": c,
                          "pre_close": p, "vol": v} for d, o, h, l, c, p, v in rows])


def test_forward_adjustment_from_pre_close():
    # Day 3 goes ex-dividend: previous close 10.0, exchange pre_close 9.0 (factor 0.9).
    rows = _day_rows("600000.SH", [
        ("20260101", 10.0, 10.2, 9.8, 10.0, 10.0, 100),
        ("20260102", 10.0, 10.5, 9.9, 10.0, 10.0, 200),
        ("20260105", 9.0, 9.5, 8.9, 9.45, 9.0, 300),
    ])
    bars = tf.bars_from_days(rows)
    assert list(bars["vol"]) == [10000, 20000, 30000]              # lots -> shares
    assert list(bars["close"]) == [10.0, 10.0, 9.45]                # raw prices untouched
    assert list(bars["qfq_close"]) == pytest.approx([9.0, 9.0, 9.45])  # earlier bars scaled by 0.9
    assert bars["qfq_high"].iloc[0] == pytest.approx(10.2 * 0.9, abs=1e-4)
    # No fake move across the ex-dividend day on the adjusted series.
    assert bars["qfq_close"].iloc[2] / bars["qfq_close"].iloc[1] - 1 == pytest.approx(0.05)


def test_download_resumes_and_fill_skips_codes_baostock_has(tmp_path, monkeypatch):
    store = ResearchStore(tmp_path / "bars.db")
    days = ["20260101", "20260102"]
    data = {d: pd.concat([_day_rows("600000.SH", [(d, 10, 10, 10, 10, 10, 1)]),
                          _day_rows("000001.SZ", [(d, 5, 5, 5, 5, 5, 1)])]) for d in days}
    calls = []
    fetch = lambda d: calls.append(d) or data[d]  # noqa: E731

    def flaky(d):
        if d == "20260102":
            raise RuntimeError("rate limit")
        return fetch(d)

    first = tf.download_days(store, days, fetch=flaky, pause=0, sleep=lambda s: None, max_failures=1, report=lambda m: None)
    assert (first["days"], first["failed"], first["left"]) == (1, 1, 1)
    assert tf.fetched_days(store) == {"20260101"}
    tf.download_days(store, days, fetch=fetch, pause=0, sleep=lambda s: None, report=lambda m: None)
    assert tf.fetched_days(store) == set(days)
    calls.clear()
    assert tf.download_days(store, days, fetch=fetch, pause=0, sleep=lambda s: None, report=lambda m: None)["days"] == 0
    assert calls == []                                               # nothing fetched twice

    # 000001.SZ already came from BaoStock: it must keep its bars and source.
    store.replace_bars("000001.SZ", pd.DataFrame({"trade_date": days, "close": [5.0, 5.0]}), source="baostock")
    monkeypatch.setattr(tf, "universe", lambda cache=None: [("600000.SH", "浦发银行", "stock", "L"),
                                                           ("000001.SZ", "平安银行", "stock", "L"),
                                                           ("600999.SH", "没有数据", "stock", "D")])
    counts = tf.fill_codes(store, end="20260102", report=lambda m: None)
    assert counts == {"filled": 1, "no_data": 1, "kept_other_source": 0}
    src = store.sources().set_index("ts_code")
    assert src.loc["600000.SH", "bars_source"] == tf.SOURCE and src.loc["000001.SZ", "bars_source"] == "baostock"
    assert len(store.bars("600000.SH")) == 2

    # Default CLI mode: one source for every stock.
    counts = tf.fill_codes(store, end="20260102", rebuild_all=True, report=lambda m: None)
    assert counts == {"filled": 2, "no_data": 1, "kept_other_source": 0}
    src = store.sources().set_index("ts_code")
    assert src.loc["000001.SZ", "bars_source"] == tf.SOURCE
    assert list(store.bars("000001.SZ")["vol"]) == [100, 100]
