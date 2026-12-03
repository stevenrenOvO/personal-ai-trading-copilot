"""Fill the research history from Tushare's whole-market daily bars.

    python -m backend.research.tushare_fill                 # download days, then fill missing codes
    python -m backend.research.tushare_fill --check 30      # compare with BaoStock on 30 codes, no writes

BaoStock (the main source, per stock) blacklisted this machine on 2026-11-30
with about 1,900 Shanghai stocks still missing. Tushare's ``daily`` interface
(120 points) returns every A-share for one trading day in one request, so the
three years need about 750 requests instead of thousands.

* Step 1 keeps each day as it arrives in ``ts_daily`` (same database), so a
  stopped run resumes where it left off.
* Step 2 builds each missing code's bars from those days: raw OHLC from
  Tushare (volume converted from lots to shares, as BaoStock reports it) and
  forward-adjusted prices from ``pre_close``: on an ex-dividend day the
  exchange's previous close differs from the last close, and the ratio of the
  two is that day's adjustment. Anchored at the latest bar, like BaoStock's.
* By default every stock is rebuilt from Tushare, so all stocks share one
  source and one adjustment method (``--only-missing`` fills just the gaps).
  Indexes keep their BaoStock bars (Tushare's index data needs 2000 points).
  The source of every code is recorded in ``sources``.

The 120-point account has no ST flags or turnover, so the ``status`` table is
not filled for these codes.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from backend.data.config import get_settings
from backend.data.sqlite import connect
from backend.research.backfill import universe, universe_cache
from backend.research.store import ResearchStore, default_path

SOURCE = "tushare_daily_qfq_from_pre_close"
_COLUMNS = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol"]


def _ensure_table(store: ResearchStore) -> None:
    with connect(store.path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS ts_daily (
            ts_code TEXT NOT NULL, trade_date TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL,
            pre_close REAL, vol REAL, PRIMARY KEY (ts_code, trade_date))""")
        conn.execute("CREATE TABLE IF NOT EXISTS ts_days (trade_date TEXT PRIMARY KEY, rows INTEGER, fetched_at TEXT)")


def fetched_days(store: ResearchStore) -> set[str]:
    _ensure_table(store)
    with connect(store.path) as conn:
        return {r[0] for r in conn.execute("SELECT trade_date FROM ts_days")}


def trading_days(store: ResearchStore, start: str, end: str) -> list[str]:
    """Sessions in range, from the index bars already stored (a full calendar)."""
    with connect(store.path) as conn:
        rows = conn.execute("SELECT DISTINCT trade_date FROM bars WHERE ts_code = '000001.SH' "
                            "AND trade_date BETWEEN ? AND ? ORDER BY trade_date", (start, end)).fetchall()
    return [r[0] for r in rows]


def _tushare_call(token: str) -> Callable[[str], pd.DataFrame]:
    import requests

    session = requests.Session()

    def call(day: str) -> pd.DataFrame:
        resp = session.post("http://api.tushare.pro", timeout=30, json={
            "api_name": "daily", "token": token, "params": {"trade_date": day}, "fields": ",".join(_COLUMNS)})
        body = resp.json()
        if body.get("code") != 0:
            raise RuntimeError(f"tushare {body.get('code')}: {body.get('msg')}")
        data = body.get("data") or {}
        return pd.DataFrame(data.get("items") or [], columns=data.get("fields") or _COLUMNS)
    return call


def download_days(store: ResearchStore, days: list[str], *, fetch: Callable[[str], pd.DataFrame],
                  pause: float = 1.5, report=print, sleep=time.sleep, max_failures: int = 5) -> dict[str, int]:
    """Fetch every day not yet stored. Stops after ``max_failures`` errors in a row."""
    _ensure_table(store)
    todo = [d for d in days if d not in fetched_days(store)]
    counts = {"days": 0, "rows": 0, "failed": 0, "left": len(todo)}
    failures = 0
    for i, day in enumerate(todo, 1):
        try:
            frame = fetch(day)
        except Exception as exc:  # noqa: BLE001 - rate limits and network errors: back off and retry later
            failures += 1
            counts["failed"] += 1
            report(f"[tushare] {day} 失败：{exc}")
            if failures >= max_failures:
                report(f"[tushare] 连续失败 {failures} 次，先停下，下次接着补")
                break
            sleep(60 * failures)
            continue
        failures = 0
        frame = frame.reindex(columns=_COLUMNS)
        with connect(store.path) as conn:
            conn.executemany(f"INSERT OR REPLACE INTO ts_daily ({','.join(_COLUMNS)}) VALUES ({','.join('?' * len(_COLUMNS))})",
                             [tuple(None if pd.isna(v) else v for v in row) for row in frame.itertuples(index=False, name=None)])
            conn.execute("INSERT OR REPLACE INTO ts_days VALUES (?, ?, datetime('now', 'localtime'))", (day, len(frame)))
        counts["days"] += 1
        counts["rows"] += len(frame)
        counts["left"] -= 1
        if i % 50 == 0:
            report(f"[tushare] 已下载 {i}/{len(todo)} 天")
        sleep(pause)
    return counts


def bars_from_days(rows: pd.DataFrame) -> pd.DataFrame:
    """One code's research bars from its Tushare day rows (ascending dates)."""
    f = rows.sort_values("trade_date").reset_index(drop=True)
    close = f["close"].astype(float)
    pre = f["pre_close"].astype(float)
    # Adjustment on day t: exchange previous close / our previous close (1.0 on normal days).
    step = (pre / close.shift()).fillna(1.0)
    step = step.where((step > 0.2) & (step <= 1.0 + 1e-6), 1.0)   # bonus shares / dividends only lower it
    # Forward adjustment anchored at the latest bar: A_t = prod(step_{t+1..T}).
    factor = step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    out = pd.DataFrame({"trade_date": f["trade_date"].astype(str), "open": f["open"], "high": f["high"],
                        "low": f["low"], "close": close, "vol": f["vol"].astype(float) * 100})
    for col in ("open", "high", "low", "close"):
        out[f"qfq_{col}"] = (out[col].astype(float) * factor).round(4)
    return out


def fill_codes(store: ResearchStore, *, end: str, rebuild_all: bool = False, report=print) -> dict[str, int]:
    """Write bars from the stored days: for codes still missing, or (``rebuild_all``) for every stock.

    ``rebuild_all`` makes Tushare the single source of all stock bars, so every
    code is adjusted the same way. Indexes are not in Tushare's 120-point
    ``daily`` and keep their BaoStock bars.
    """
    _ensure_table(store)
    names = {c: (n, k, l) for c, n, k, l in universe(cache=universe_cache(store))}
    done = set() if rebuild_all else store.done_codes(end=end)
    todo = [c for c, (_, kind, _) in names.items() if kind == "stock" and c not in done]
    counts = {"filled": 0, "no_data": 0, "kept_other_source": 0}
    with connect(store.path) as conn:
        for i, code in enumerate(todo, 1):
            rows = pd.read_sql_query("SELECT * FROM ts_daily WHERE ts_code = ? ORDER BY trade_date", conn, params=[code])
            name, kind, listed = names[code]
            if rows.empty:
                has_other = conn.execute("SELECT 1 FROM bars WHERE ts_code = ? LIMIT 1", (code,)).fetchone()
                counts["kept_other_source" if has_other else "no_data"] += 1
                continue
            store.replace_bars(code, bars_from_days(rows), source=SOURCE, name=name, kind=kind, listed=listed)
            counts["filled"] += 1
            if i % 1000 == 0:
                report(f"[tushare] 写入 {i}/{len(todo)} 只")
    report(f"[tushare] 用 Tushare 写入 {counts['filled']} 只；这段时间 Tushare 没有数据的 {counts['no_data']} 只；"
           f"Tushare 没有、保留原来数据的 {counts['kept_other_source']} 只")
    return counts


def compare(store: ResearchStore, codes: list[str]) -> dict[str, Any]:
    """BaoStock bars vs bars rebuilt from Tushare days, on codes both have. No writes."""
    raw_diff, qfq_diff, vol_diff, n = [], [], [], 0
    with connect(store.path) as conn:
        for code in codes:
            rows = pd.read_sql_query("SELECT * FROM ts_daily WHERE ts_code = ?", conn, params=[code])
            if rows.empty:
                continue
            ts = bars_from_days(rows).set_index("trade_date")
            bs = store.bars(code).set_index("trade_date")
            both = ts.join(bs, how="inner", lsuffix="_ts", rsuffix="_bs")
            if len(both) < 20:
                continue
            n += 1
            raw_diff.append(float((both["close_ts"] / both["close_bs"] - 1).abs().max()))
            vol_diff.append(float((both["vol_ts"] / both["vol_bs"].replace(0, np.nan) - 1).abs().median()))
            # Compare the adjusted series' shape: daily returns, which do not depend on the anchor.
            r_ts = both["qfq_close_ts"].pct_change().dropna()
            r_bs = both["qfq_close_bs"].pct_change().dropna()
            qfq_diff.append(float((r_ts - r_bs).abs().max()))
    return {"codes": n, "raw_close_max": max(raw_diff, default=None),
            "qfq_return_max": max(qfq_diff, default=None),
            "qfq_return_p99": float(np.percentile(qfq_diff, 99)) if qfq_diff else None,
            "vol_median_diff": float(np.median(vol_diff)) if vol_diff else None}


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="用 Tushare 全市场日线补研究库")
    parser.add_argument("--start", default="20231101")
    parser.add_argument("--end", default="20261127")
    parser.add_argument("--pause", type=float, default=1.5)
    parser.add_argument("--check", type=int, default=0, help="只核对：和 BaoStock 已有的 N 只股票比较")
    parser.add_argument("--only-missing", action="store_true",
                        help="只补还缺的股票（默认：所有股票都用 Tushare 重建，保证同一个数据源）")
    parser.add_argument("--db")
    args = parser.parse_args(argv)
    settings = get_settings()
    if not settings.has_tushare_token:
        raise SystemExit("没有 TUSHARE_TOKEN：请在项目根目录的 .env 里设置")
    store = ResearchStore(Path(args.db) if args.db else default_path(settings.db_path.parent))
    days = trading_days(store, args.start, args.end)
    counts = download_days(store, days, fetch=_tushare_call(settings.tushare_token.strip()), pause=args.pause)
    print(f"[tushare] 下载 {counts}")
    if counts["left"]:
        print("[tushare] 还有交易日没下载完，先不写入股票；再运行一次会接着补")
        return
    if args.check:
        sample = [c for c in store.codes(("stock",)) if c.endswith(".SZ")][:: max(1, 2900 // args.check)][: args.check]
        print("[tushare] 核对", compare(store, sample))
        return
    fill_codes(store, end=args.end, rebuild_all=not args.only_missing)
    print("[tushare] 覆盖", store.coverage())


if __name__ == "__main__":
    main()
