"""Build the V1.3 research history: years of daily bars for the whole market.

    python -m backend.research.backfill --start 20231101 --end 20261127
    python -m backend.research.backfill --status --start 20231101 --end 20261127

By default bars come from BaoStock, one code at a time (about 3-4 seconds
each, several hours for the whole market, meant to run in the background):
raw OHLC, volume, amount, turnover, trading status and ST flag in one
request, plus the adjustment factors from which forward-adjusted prices are
computed (checked to match BaoStock's own adjusted series exactly).
BaoStock blacklisted this machine on 2026-11-30; stock bars are now rebuilt
from Tushare (``backend.research.tushare_fill``) and this module keeps the
index bars, the universe and the BaoStock tools. The universe is every
listed stock, the stocks BaoStock lists as delisted (to limit survivorship
bias) and the main indices. Runs resume where they stopped.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from backend.data.config import get_settings
from backend.research.store import ResearchStore, default_path

INDICES = {"000001.SH": "上证指数", "000300.SH": "沪深300", "000905.SH": "中证500", "000852.SH": "中证1000",
           "399001.SZ": "深证成指", "399006.SZ": "创业板指"}


def _iso(day: str) -> str:
    return f"{day[:4]}-{day[4:6]}-{day[6:]}"


def universe(with_delisted: bool = True, cache: Optional[Path] = None) -> list[tuple[str, str, str, str]]:
    """(ts_code, name, kind, listed) for stocks, delisted stocks and indices.

    The full list (with delisted names) is saved to ``cache`` the first time it
    is built, so a resumed or sharded run works on exactly the same list even
    when the listing source is unreachable that day.
    """
    if with_delisted and cache is not None and Path(cache).exists():
        saved = pd.read_csv(cache, dtype=str).fillna("")
        return [tuple(r) for r in saved[["ts_code", "name", "kind", "listed"]].itertuples(index=False, name=None)]
    out: dict[str, tuple[str, str, str, str]] = {}
    complete = True
    basic_path = get_settings().db_path.parent / "stock_basic.csv"
    if basic_path.exists():
        basic = pd.read_csv(basic_path, dtype=str)
        for row in basic.itertuples(index=False):
            out[row.ts_code] = (row.ts_code, str(row.name), "stock", "L")
    if with_delisted or not out:
        try:
            from backend.data.providers.baostock import BaoStockProvider

            listing = BaoStockProvider().stock_basic()
            for row in listing.itertuples(index=False):
                if row.ts_code not in out and (with_delisted or row.list_status == "L"):
                    out[row.ts_code] = (row.ts_code, str(row.name), "stock", row.list_status)
        except Exception as exc:  # noqa: BLE001 - delisted names are a bonus, not a requirement
            complete = False
            print(f"[backfill] 退市股票名单获取失败，只补在市股票：{exc}", file=sys.stderr)
    for code, name in INDICES.items():
        out[code] = (code, name, "index", "L")
    result = sorted(out.values())
    if with_delisted and complete and cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(result, columns=["ts_code", "name", "kind", "listed"]).to_csv(cache, index=False)
    return result


def universe_cache(store: ResearchStore) -> Path:
    return store.path.parent / "universe.csv"


def _bs_code(ts_code: str) -> str:
    symbol, _, exchange = ts_code.partition(".")
    return f"{exchange.lower()}.{symbol}"


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fetch_baostock(session, ts_code: str, start: str, end: str, *, kind: str = "stock"
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bars, status) for one code from BaoStock; suspended days stay out of ``bars``."""
    rs = session.query_history_k_data_plus(_bs_code(ts_code),
                                           "date,open,high,low,close,volume,amount,turn,tradestatus,isST",
                                           start_date=_iso(start), end_date=_iso(end), frequency="d", adjustflag="3")
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    raw = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "amount", "turn",
                                      "tradestatus", "isST"])
    if raw.empty:
        return pd.DataFrame(), pd.DataFrame()
    raw["trade_date"] = raw["date"].str.replace("-", "", regex=False)
    status = pd.DataFrame({"trade_date": raw["trade_date"], "amount": raw["amount"].map(_num),
                           "turn": raw["turn"].map(_num), "trading": (raw["tradestatus"] == "1").astype(int),
                           "is_st": (raw["isST"] == "1").astype(int)})
    traded = raw[(raw["tradestatus"] == "1") | (kind == "index")].copy()
    for column in ("open", "high", "low", "close", "volume"):
        traded[column] = traded[column].map(_num)
    traded = traded.dropna(subset=["open", "high", "low", "close"])
    traded = traded[(traded[["open", "high", "low", "close"]] > 0).all(axis=1)]
    factor = pd.Series(1.0, index=traded.index)
    if kind == "stock":
        rf = session.query_adjust_factor(code=_bs_code(ts_code), start_date="1990-01-01", end_date=_iso(end))
        if rf.error_code != "0":
            raise RuntimeError(rf.error_msg)
        fac = []
        while rf.next():
            fac.append(rf.get_row_data())
        if fac:
            table = pd.DataFrame(fac, columns=rf.fields)
            days = table["dividOperateDate"].str.replace("-", "", regex=False).to_numpy()
            values = table["foreAdjustFactor"].map(_num).to_numpy()
            # forward-adjusted price = raw price x the factor in force on that day
            pos = pd.Index(days).searchsorted(traded["trade_date"].to_numpy(), side="right") - 1
            factor = pd.Series([values[i] if i >= 0 else values[0] for i in pos], index=traded.index)
    bars = pd.DataFrame({"trade_date": traded["trade_date"], "open": traded["open"], "high": traded["high"],
                         "low": traded["low"], "close": traded["close"], "vol": traded["volume"],
                         "qfq_open": traded["open"] * factor, "qfq_high": traded["high"] * factor,
                         "qfq_low": traded["low"] * factor, "qfq_close": traded["close"] * factor})
    return bars.reset_index(drop=True), status.reset_index(drop=True)


def _bs_login(session) -> None:
    login = session.login()
    if getattr(login, "error_code", "0") != "0":
        raise RuntimeError(f"BaoStock 登录失败：{getattr(login, 'error_msg', '')}")


def run_bars_baostock(store: ResearchStore, start: str, end: str, *, codes: Optional[list[tuple]] = None,
                      session=None, report: Callable[[str], None] = print, shard: tuple[int, int] = (0, 1),
                      retries: int = 3, retry_wait: float = 10.0, max_consecutive_failures: int = 30,
                      sleep: Callable[[float], None] = time.sleep, pause: float = 0.0) -> dict[str, int]:
    """Sequential BaoStock backfill of bars and status (resumable).

    A dropped connection (BaoStock closes idle or long sessions) logs in again
    and retries the same code; if the source keeps failing the run stops
    instead of marking every remaining code failed. ``shard=(i, n)`` takes
    every n-th code so a few processes can share the work.
    """
    import baostock as bs

    session = session or bs
    targets = codes if codes is not None else universe(cache=universe_cache(store))
    index, parts = shard
    targets = [t for k, t in enumerate(targets) if k % parts == index]
    done = store.done_codes(end=end)
    todo = [t for t in targets if t[0] not in done]
    report(f"[backfill] 共 {len(targets)} 个代码，已完成 {len(targets) - len(todo)}，本次下载 {len(todo)}（BaoStock）")
    counts = {"ok": 0, "empty": 0, "failed": 0, "rows": 0}
    if not todo:
        return counts
    _bs_login(session)
    started = time.time()
    streak = 0
    try:
        for i, (code, name, kind, listed) in enumerate(todo, 1):
            error = None
            for attempt in range(retries + 1):
                try:
                    bars, status = fetch_baostock(session, code, start, end, kind=kind)
                    error = None
                    break
                except Exception as exc:  # noqa: BLE001 - recorded per code, retried next run
                    error = exc
                    if attempt < retries:
                        sleep(retry_wait * (attempt + 1))
                        try:
                            session.logout()
                        except Exception:  # noqa: BLE001
                            pass
                        try:
                            _bs_login(session)
                        except Exception as login_exc:  # noqa: BLE001
                            error = login_exc
            if error is not None:
                store.record_bars_error(code, f"下载失败：{error}", name=name, kind=kind, listed=listed)
                counts["failed"] += 1
                streak += 1
                if streak >= max_consecutive_failures:
                    report(f"[backfill] 连续 {streak} 个代码下载失败，数据源可能暂时不可用，先停下；稍后重跑会接着补")
                    counts["stopped"] = 1
                    break
            else:
                streak = 0
                if bars.empty:
                    store.record_bars_error(code, "数据源没有这段时间的日线", name=name, kind=kind, listed=listed)
                    counts["empty"] += 1
                else:
                    counts["rows"] += store.replace_bars(code, bars, source="baostock（不复权 + 前复权因子计算）",
                                                         name=name, kind=kind, listed=listed)
                    store.replace_status(code, status, source="baostock")
                    counts["ok"] += 1
            if i % 100 == 0 or i == len(todo):
                left = (time.time() - started) / i * (len(todo) - i)
                report(f"[backfill] {i}/{len(todo)} · 成功 {counts['ok']} · 无数据 {counts['empty']} · "
                       f"失败 {counts['failed']} · 已用 {time.time() - started:.0f} 秒 · 预计还要 {left / 60:.0f} 分钟")
            if pause:
                sleep(pause)   # be gentle: BaoStock blacklists clients that ask too fast
    finally:
        session.logout()
    return counts


def fetch_baostock_status(session, ts_code: str, start: str, end: str) -> pd.DataFrame:
    symbol, _, exchange = ts_code.partition(".")
    rs = session.query_history_k_data_plus(f"{exchange.lower()}.{symbol}", "date,amount,turn,tradestatus,isST",
                                           start_date=_iso(start), end_date=_iso(end), frequency="d",
                                           adjustflag="3")
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())

    def num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    return pd.DataFrame([{"trade_date": r[0].replace("-", ""), "amount": num(r[1]), "turn": num(r[2]),
                          "trading": 1 if r[3] == "1" else 0, "is_st": 1 if r[4] == "1" else 0} for r in rows],
                        columns=["trade_date", "amount", "turn", "trading", "is_st"])


def run_status(store: ResearchStore, start: str, end: str, *, report: Callable[[str], None] = print,
               session=None, limit: Optional[int] = None) -> dict[str, int]:
    import baostock as bs

    session = session or bs
    targets = [c for c in store.codes(("stock",)) if c not in store.done_codes(end=end, kind="status")]
    if limit:
        targets = targets[:limit]
    report(f"[status] 需要补换手率/ST/停牌的股票 {len(targets)} 只（BaoStock，较慢，可随时中断，下次接着补）")
    if not targets:
        return {"ok": 0, "failed": 0}
    login = session.login()
    if getattr(login, "error_code", "0") != "0":
        raise RuntimeError(f"BaoStock 登录失败：{getattr(login, 'error_msg', '')}")
    counts = {"ok": 0, "failed": 0}
    started = time.time()
    try:
        for i, code in enumerate(targets, 1):
            try:
                store.replace_status(code, fetch_baostock_status(session, code, start, end), source="baostock")
                counts["ok"] += 1
            except Exception as exc:  # noqa: BLE001
                store.record_status_error(code, str(exc))
                counts["failed"] += 1
            if i % 100 == 0 or i == len(targets):
                report(f"[status] {i}/{len(targets)} · 成功 {counts['ok']} · 失败 {counts['failed']} · "
                       f"{time.time() - started:.0f} 秒")
    finally:
        session.logout()
    return counts


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="V1.3 研究用长历史日线")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--status", action="store_true", help="补换手率、ST、停牌（BaoStock）")
    parser.add_argument("--codes", help="只补这些代码，逗号分隔")
    parser.add_argument("--no-delisted", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard", default="0/1", help="i/n：只补第 i 份（共 n 份），可开几个进程一起补")
    parser.add_argument("--db")
    args = parser.parse_args(argv)
    shard = tuple(int(x) for x in args.shard.split("/"))
    store = ResearchStore(Path(args.db) if args.db else default_path(get_settings().db_path.parent))
    if args.status:
        run_status(store, args.start, args.end, limit=args.limit)
    else:
        codes = None
        if args.codes:
            names = {c[0]: c for c in universe(with_delisted=False)}
            codes = [names.get(c.strip().upper(), (c.strip().upper(), "", "stock", "L"))
                     for c in args.codes.split(",") if c.strip()]
        elif args.limit or args.no_delisted:
            codes = universe(with_delisted=not args.no_delisted)[: args.limit or None]
        import socket

        socket.setdefaulttimeout(60)  # a hung BaoStock read raises, and the code is retried after a new login
        run_bars_baostock(store, args.start, args.end, codes=codes, shard=shard)
    print("[backfill] 覆盖情况：", store.coverage())


if __name__ == "__main__":
    main()
