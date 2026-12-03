"""V1.3 research history: storage, resume and source records (offline)."""

from __future__ import annotations

import pandas as pd

from backend.research.backfill import run_status
from backend.research.store import ResearchStore


def _bars(days, base=10.0):
    return pd.DataFrame({"trade_date": days, "open": base, "high": base * 1.01, "low": base * 0.99,
                         "close": base, "vol": 1e6, "qfq_open": base * 0.9, "qfq_high": base * 0.91,
                         "qfq_low": base * 0.89, "qfq_close": base * 0.9})


def test_store_keeps_both_price_series_records_sources_and_skips_finished_codes(tmp_path):
    store = ResearchStore(tmp_path / "bars.db")
    store.replace_bars("000001.SZ", _bars(["20240102", "20240103"]), source="tushare", name="平安银行", kind="stock", listed="L")
    store.record_bars_error("000002.SZ", "下载失败：timed out", name="万科A", kind="stock", listed="L")
    store.record_bars_error("000003.SZ", "数据源没有这段时间的日线", name="退市股", kind="stock", listed="D")
    store.replace_bars("000300.SH", _bars(["20240102", "20240103"]), source="baostock", name="沪深300", kind="index", listed="L")
    bars = store.bars("000001.SZ")
    assert bars["trade_date"].tolist() == ["20240102", "20240103"] and bars["qfq_close"].iloc[0] == 9.0
    src = store.sources().set_index("ts_code")
    assert src.loc["000001.SZ", "bars_source"] == "tushare" and src.loc["000001.SZ", "rows"] == 2
    assert "下载失败" in src.loc["000002.SZ", "bars_error"] and "没有这段时间" in src.loc["000003.SZ", "bars_error"]
    assert src.loc["000003.SZ", "listed"] == "D"
    assert store.codes(("stock",)) == ["000001.SZ"] and store.codes(("index",)) == ["000300.SH"]
    # Finished codes, and a delisted code the source has no bars for, are not downloaded again.
    assert {"000001.SZ", "000003.SZ", "000300.SH"} <= store.done_codes(end="20240103")
    assert "000002.SZ" not in store.done_codes(end="20240103")
    # A re-download replaces the whole series (forward adjustment rescales history).
    store.replace_bars("000001.SZ", _bars(["20240103"], base=20.0), source="tushare")
    assert store.bars("000001.SZ")["close"].tolist() == [20.0]
    assert store.coverage()["codes"] == 2


def test_status_backfill_is_resumable_and_records_errors(tmp_path):
    store = ResearchStore(tmp_path / "bars.db")
    store.replace_bars("000001.SZ", _bars(["20240102"]), source="tencent")
    store.replace_bars("000002.SZ", _bars(["20240102"]), source="tencent")

    class Result:
        def __init__(self, rows, error="0"):
            self.rows, self.error_code, self.error_msg = list(rows), error, "bad code" if error != "0" else ""

        def next(self):
            return bool(self.rows)

        def get_row_data(self):
            return self.rows.pop(0)

    class Session:
        def __init__(self):
            self.asked = []

        def login(self):
            return Result([])

        def logout(self):
            return None

        def query_history_k_data_plus(self, code, fields, **kw):
            self.asked.append(code)
            if code == "sz.000002":
                return Result([], error="10004011")
            return Result([["2024-01-02", "123456.7", "1.25", "1", "1"]])

    session = Session()
    counts = run_status(store, "20240102", "20240102", session=session, report=lambda m: None)
    assert counts == {"ok": 1, "failed": 1} and session.asked == ["sz.000001", "sz.000002"]
    src = store.sources().set_index("ts_code")
    assert src.loc["000001.SZ", "status_rows"] == 1 and "bad code" in src.loc["000002.SZ", "status_error"]
    session.asked.clear()
    run_status(store, "20240102", "20240102", session=session, report=lambda m: None)
    assert session.asked == ["sz.000002"]  # only the failed one is retried


def test_baostock_bars_compute_forward_adjusted_prices_and_drop_suspended_days():
    from backend.research.backfill import fetch_baostock

    class Result:
        def __init__(self, rows, fields=None):
            self.rows, self.error_code, self.error_msg, self.fields = list(rows), "0", "", fields

        def next(self):
            return bool(self.rows)

        def get_row_data(self):
            return self.rows.pop(0)

    class Session:
        def query_history_k_data_plus(self, code, fields, **kw):
            return Result([["2024-06-20", "10", "10.5", "9.8", "10.2", "1000", "10200", "1.1", "1", "0"],
                           ["2024-06-21", "10.2", "10.2", "10.2", "10.2", "0", "0", "0", "0", "0"],   # suspended
                           ["2024-06-24", "9.0", "9.3", "8.9", "9.2", "2000", "18400", "2.0", "1", "1"]])

        def query_adjust_factor(self, **kw):
            return Result([["sz.000001", "2023-06-10", "0.8", "1.2", "1.2"], ["sz.000001", "2024-06-24", "1.0", "1.5", "1.0"]],
                          fields=["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"])

    bars, status = fetch_baostock(Session(), "000001.SZ", "20240620", "20240624")
    assert bars["trade_date"].tolist() == ["20240620", "20240624"]          # the suspended day is not a bar
    assert bars["qfq_close"].tolist() == [10.2 * 0.8, 9.2 * 1.0]            # factor in force on each day
    assert status["trading"].tolist() == [1, 0, 1] and status["is_st"].tolist() == [0, 0, 1]
    assert status["turn"].tolist() == [1.1, 0.0, 2.0]


def test_baostock_backfill_logs_in_again_after_a_dropped_connection_and_stops_when_the_source_is_down(tmp_path):
    from backend.research.backfill import run_bars_baostock

    class Result:
        def __init__(self, rows, error="0", fields=None):
            self.rows, self.error_code, self.error_msg, self.fields = list(rows), error, "网络接收错误。", fields

        def next(self):
            return bool(self.rows)

        def get_row_data(self):
            return self.rows.pop(0)

    class Session:
        def __init__(self, broken_until):
            self.logins, self.calls, self.broken_until = 0, 0, broken_until

        def login(self):
            self.logins += 1
            return Result([])

        def logout(self):
            return None

        def query_history_k_data_plus(self, code, fields, **kw):
            self.calls += 1
            if self.calls <= self.broken_until:
                return Result([], error="10002007")
            return Result([["2024-06-20", "10", "10.5", "9.8", "10.2", "1000", "10200", "1.1", "1", "0"]])

        def query_adjust_factor(self, **kw):
            return Result([], fields=["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor",
                                      "adjustFactor"])

    codes = [(f"00000{i}.SZ", "", "stock", "L") for i in range(1, 7)]
    store = ResearchStore(tmp_path / "bars.db")
    session = Session(broken_until=2)       # the first code fails twice, then the new login works
    counts = run_bars_baostock(store, "20240620", "20240620", codes=codes, session=session, report=lambda m: None,
                               sleep=lambda s: None)
    assert counts["ok"] == 6 and counts["failed"] == 0 and session.logins == 3

    store = ResearchStore(tmp_path / "down.db")
    session = Session(broken_until=10 ** 6)  # source down: stop early, don't burn every code
    counts = run_bars_baostock(store, "20240620", "20240620", codes=codes, session=session, report=lambda m: None,
                               sleep=lambda s: None, retries=1, max_consecutive_failures=2)
    assert counts["failed"] == 2 and counts.get("stopped") == 1

    store = ResearchStore(tmp_path / "shard.db")
    run_bars_baostock(store, "20240620", "20240620", codes=codes, session=Session(0), report=lambda m: None,
                      shard=(1, 3))
    assert store.codes(("stock",)) == ["000002.SZ", "000005.SZ"]


def test_universe_is_saved_once_so_resumed_runs_use_the_same_list(tmp_path, monkeypatch):
    from backend.research import backfill

    cache = tmp_path / "universe.csv"
    pd.DataFrame([("000001.SZ", "平安银行", "stock", "L"), ("000003.SZ", "退市股", "stock", "D")],
                 columns=["ts_code", "name", "kind", "listed"]).to_csv(cache, index=False)
    assert backfill.universe(cache=cache) == [("000001.SZ", "平安银行", "stock", "L"),
                                              ("000003.SZ", "退市股", "stock", "D")]
