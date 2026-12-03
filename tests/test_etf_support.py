"""ETFs in the personal tools: names, exchange, three-decimal prices, live quotes."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from backend.personal.etf_list import etf_list, set_fetcher
from backend.personal.instruments import exchange_for, fix_exchange, is_fund, price_digits, round_price


def test_exchange_and_tick_follow_the_code():
    assert exchange_for("588000") == "SH" and exchange_for("510300") == "SH" and exchange_for("600519") == "SH"
    assert exchange_for("159915") == "SZ" and exchange_for("000001") == "SZ" and exchange_for("830799") == "BJ"
    assert fix_exchange("588000.SZ") == "588000.SH" and fix_exchange("159915.SH") == "159915.SZ"
    assert fix_exchange("000001.SZ") == "000001.SZ" and fix_exchange("600519.SH") == "600519.SH"
    assert is_fund("510300.SH") and is_fund("159915.SZ") and not is_fund("600519.SH") and not is_fund("000001.SZ")
    assert price_digits("588000.SH") == 3 and price_digits("600519.SH") == 2 and price_digits(None) == 2
    assert round_price(1.41449, "588000.SH") == 1.414 and round_price(12.345, "000001.SZ") == 12.35


def test_etf_list_is_cached_and_survives_a_failed_refresh(tmp_path):
    calls = []

    def fetch():
        calls.append(1)
        return [{"ts_code": "510300.SH", "name": "沪深300ETF华泰柏瑞"}, {"ts_code": "588000.SH", "name": "科创50ETF"}]

    set_fetcher(fetch)
    first = etf_list(tmp_path)
    assert list(first["ts_code"]) == ["510300.SH", "588000.SH"] and len(calls) == 1
    assert etf_list(tmp_path)["name"].tolist()[1] == "科创50ETF" and len(calls) == 1  # memory cache
    saved = json.loads((tmp_path / "cache" / "etf_list.json").read_text(encoding="utf-8"))
    assert len(saved["items"]) == 2
    # An old cache whose refresh fails keeps the old names instead of losing them.
    saved["saved_at"] = 0
    (tmp_path / "cache" / "etf_list.json").write_text(json.dumps(saved), encoding="utf-8")

    def offline():
        raise OSError("offline")

    set_fetcher(offline)
    assert etf_list(tmp_path)["ts_code"].tolist() == ["510300.SH", "588000.SH"]
    set_fetcher(lambda: [])
    assert etf_list(tmp_path / "empty").empty


def test_search_and_resolve_find_etfs_by_name_or_code(tmp_path):
    from backend.personal.stocks import resolve_stock, search_stocks

    set_fetcher(lambda: [{"ts_code": "510300.SH", "name": "沪深300ETF华泰柏瑞"},
                         {"ts_code": "588000.SH", "name": "科创50ETF"}])
    provider = SimpleNamespace(stock_basic=lambda: pd.DataFrame([{"ts_code": "600519.SH", "name": "贵州茅台"}]))
    runtime = SimpleNamespace(provider=provider, root=tmp_path)
    assert search_stocks(runtime, "科创50") == [{"ts_code": "588000.SH", "name": "科创50ETF"}]
    assert search_stocks(runtime, "茅台") == [{"ts_code": "600519.SH", "name": "贵州茅台"}]
    assert resolve_stock(runtime, "588000") == ("588000.SH", "科创50ETF")
    assert resolve_stock(runtime, "沪深300ETF华泰柏瑞") == ("510300.SH", "沪深300ETF华泰柏瑞")


def test_watchlist_moves_a_fund_saved_on_the_wrong_exchange(tmp_path):
    from backend.personal import WatchlistStore

    path = tmp_path / "personal" / "watchlist.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"items": [{"ts_code": "588000.SZ", "name": "", "note": "", "added_at": "x"}],
                                "closed": []}), encoding="utf-8")
    store = WatchlistStore(tmp_path)
    assert [i["ts_code"] for i in store.list()] == ["588000.SH"]
    store.add("159915.SH")  # typed with the wrong exchange
    assert [i["ts_code"] for i in store.list()] == ["588000.SH", "159915.SZ"]


def test_fund_stops_and_limits_keep_three_decimals():
    from backend.personal.band_rules import evaluate
    from backend.personal.risk_profile import RiskProfile
    from backend.personal.service import _px, limit_rate, next_day_limit

    closes = list(np.linspace(1.2, 1.5, 140))
    dates = pd.bdate_range("2026-05-01", periods=len(closes)).strftime("%Y%m%d")
    bars = pd.DataFrame({"trade_date": dates, "open": closes, "high": closes, "low": closes, "close": closes,
                         "vol": [1e8] * len(closes)})
    stop = evaluate(bars, price_digits=3)["ma"]["suggested_stop"]
    assert stop == round(stop, 3) and stop != round(stop, 2)
    assert next_day_limit(1.446, RiskProfile(), "588000.SH") == round(1.446 * 1.02, 3)
    assert next_day_limit(14.4, RiskProfile(), "000001.SZ") == round(14.4 * 1.02, 2)
    assert _px(1.446, "588000.SH") == "1.446" and _px(1486.85) == "1,486.85"
    assert limit_rate("588000.SH", "科创50ETF") == 0.20 and limit_rate("510300.SH", "沪深300ETF") == 0.10
    assert limit_rate("159915.SZ", "创业板ETF") == 0.20


def test_live_quotes_fetch_codes_missing_from_the_stock_snapshot(monkeypatch):
    import backend.personal.service as service
    from backend.market.quote_service import QuoteMeta

    stock = pd.DataFrame([{"ts_code": "000001.SZ", "price": 12.5, "pct_chg": 1.0, "open": 12.3, "high": 12.6,
                           "low": 12.2, "pre_close": 12.37}])
    meta = QuoteMeta(source="tencent", quote_date="20261130", quote_time="13:44:42", age_seconds=10.0,
                     is_stale=False, status="ok", rows=1)
    monkeypatch.setattr("backend.market.quote_service.get_quote_service",
                        lambda: SimpleNamespace(get=lambda: (stock, meta)))
    asked = []

    def direct(codes):
        asked.append(codes)
        return (pd.DataFrame([{"ts_code": "588000.SH", "price": 1.446, "pct_chg": 2.26, "open": 1.414,
                               "high": 1.45, "low": 1.41, "pre_close": 1.414}]), {"quote_date": "20261130"})

    monkeypatch.setattr(service, "_fetch_direct", direct)
    service._direct_cache.clear()
    quotes, _ = service._live_quotes("20261130", {"000001.SZ", "588000.SH"})
    assert asked == [("588000.SH",)] and quotes["588000.SH"]["price"] == 1.446 and quotes["000001.SZ"]["price"] == 12.5
    service._live_quotes("20261130", {"000001.SZ", "588000.SH"})
    assert len(asked) == 1  # cached for a few seconds
    note = service.live_note({"ts_code": "588000.SH", "order": {"side": "stop", "price": 1.39}}, quotes["588000.SH"])
    assert note["text"].startswith("现价 1.446（+2.3%）")
