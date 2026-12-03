"""Long daily history for V1.3 research (backtests and rule checks).

Kept apart from the live market history so building years of data never
touches the database the daily pages read. Stored at
``<data root>/research/bars.db``:

* ``bars``    raw (unadjusted) OHLC and volume, plus forward-adjusted (qfq)
              OHLC from the same vendor on the same day of download. Raw
              prices answer "could this order fill" (price limits); adjusted
              prices drive indicators so dividends do not fake a crash.
* ``status``  per-day turnover, ST flag and trading status (BaoStock),
              filled separately because that source is slow.
* ``sources`` one row per code: where and when its bars came from, the
              covered range and the last error, so every number is traceable.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from backend.data.sqlite import connect

BAR_COLUMNS = ["ts_code", "trade_date", "open", "high", "low", "close", "vol",
               "qfq_open", "qfq_high", "qfq_low", "qfq_close"]
STATUS_COLUMNS = ["ts_code", "trade_date", "amount", "turn", "is_st", "trading"]


def default_path(root: Path) -> Path:
    return Path(root) / "research" / "bars.db"


class ResearchStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self.path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""CREATE TABLE IF NOT EXISTS bars (
                ts_code TEXT NOT NULL, trade_date TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL, vol REAL,
                qfq_open REAL, qfq_high REAL, qfq_low REAL, qfq_close REAL,
                PRIMARY KEY (ts_code, trade_date))""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_bars_date ON bars(trade_date)")
            conn.execute("""CREATE TABLE IF NOT EXISTS status (
                ts_code TEXT NOT NULL, trade_date TEXT NOT NULL,
                amount REAL, turn REAL, is_st INTEGER, trading INTEGER,
                PRIMARY KEY (ts_code, trade_date))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS sources (
                ts_code TEXT PRIMARY KEY, name TEXT, kind TEXT, listed TEXT,
                bars_source TEXT, bars_fetched_at TEXT, first_date TEXT, last_date TEXT, rows INTEGER,
                bars_error TEXT, status_source TEXT, status_fetched_at TEXT, status_rows INTEGER,
                status_error TEXT)""")

    # -- bars -------------------------------------------------------------
    def replace_bars(self, ts_code: str, frame: pd.DataFrame, *, source: str, name: str = "",
                     kind: str = "stock", listed: str = "L") -> int:
        """Replace all bars of one code (forward adjustment rescales history)."""
        now = datetime.now().isoformat(timespec="seconds")
        rows = []
        if frame is not None and not frame.empty:
            data = frame.copy()
            data["ts_code"] = ts_code
            for column in BAR_COLUMNS:
                if column not in data:
                    data[column] = None
            data = data[BAR_COLUMNS].sort_values("trade_date")
            rows = [tuple(None if pd.isna(v) else v for v in row)
                    for row in data.itertuples(index=False, name=None)]
        with connect(self.path) as conn:
            conn.execute("DELETE FROM bars WHERE ts_code = ?", (ts_code,))
            conn.executemany(f"INSERT INTO bars ({','.join(BAR_COLUMNS)}) VALUES ({','.join('?' * len(BAR_COLUMNS))})",
                             rows)
            conn.execute("""INSERT INTO sources (ts_code, name, kind, listed, bars_source, bars_fetched_at,
                                first_date, last_date, rows, bars_error)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                            ON CONFLICT(ts_code) DO UPDATE SET name=excluded.name, kind=excluded.kind,
                                listed=excluded.listed, bars_source=excluded.bars_source,
                                bars_fetched_at=excluded.bars_fetched_at, first_date=excluded.first_date,
                                last_date=excluded.last_date, rows=excluded.rows, bars_error=NULL""",
                         (ts_code, name, kind, listed, source, now,
                          rows[0][1] if rows else None, rows[-1][1] if rows else None, len(rows)))
        return len(rows)

    def record_bars_error(self, ts_code: str, error: str, *, name: str = "", kind: str = "stock",
                          listed: str = "L") -> None:
        with connect(self.path) as conn:
            conn.execute("""INSERT INTO sources (ts_code, name, kind, listed, bars_error) VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(ts_code) DO UPDATE SET bars_error=excluded.bars_error""",
                         (ts_code, name, kind, listed, str(error)[:300]))

    def bars(self, ts_code: str, start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
        sql, args = "SELECT * FROM bars WHERE ts_code = ?", [ts_code]
        if start:
            sql, args = sql + " AND trade_date >= ?", args + [start]
        if end:
            sql, args = sql + " AND trade_date <= ?", args + [end]
        with connect(self.path) as conn:
            return pd.read_sql_query(sql + " ORDER BY trade_date", conn, params=args)

    # -- status -----------------------------------------------------------
    def replace_status(self, ts_code: str, frame: pd.DataFrame, *, source: str) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        rows = []
        if frame is not None and not frame.empty:
            data = frame.copy()
            data["ts_code"] = ts_code
            data = data[STATUS_COLUMNS]
            rows = [tuple(None if pd.isna(v) else v for v in row) for row in data.itertuples(index=False, name=None)]
        with connect(self.path) as conn:
            conn.execute("DELETE FROM status WHERE ts_code = ?", (ts_code,))
            conn.executemany(f"INSERT INTO status ({','.join(STATUS_COLUMNS)}) VALUES (?, ?, ?, ?, ?, ?)", rows)
            conn.execute("""INSERT INTO sources (ts_code, status_source, status_fetched_at, status_rows, status_error)
                            VALUES (?, ?, ?, ?, NULL)
                            ON CONFLICT(ts_code) DO UPDATE SET status_source=excluded.status_source,
                                status_fetched_at=excluded.status_fetched_at, status_rows=excluded.status_rows,
                                status_error=NULL""", (ts_code, source, now, len(rows)))
        return len(rows)

    def record_status_error(self, ts_code: str, error: str) -> None:
        with connect(self.path) as conn:
            conn.execute("""INSERT INTO sources (ts_code, status_error) VALUES (?, ?)
                            ON CONFLICT(ts_code) DO UPDATE SET status_error=excluded.status_error""",
                         (ts_code, str(error)[:300]))

    # -- bookkeeping ------------------------------------------------------
    def sources(self) -> pd.DataFrame:
        with connect(self.path) as conn:
            return pd.read_sql_query("SELECT * FROM sources ORDER BY ts_code", conn)

    def done_codes(self, *, end: str, kind: str = "bars") -> set[str]:
        """Codes whose bars (or status) already reach ``end`` -- skipped on resume."""
        column = "last_date" if kind == "bars" else "status_fetched_at"
        with connect(self.path) as conn:
            if kind == "bars":
                # Delisted codes end before ``end`` for good; a delisted code the vendor
                # has no bars for will not get any by asking again.
                rows = conn.execute("""SELECT ts_code FROM sources
                                       WHERE (bars_error IS NULL AND rows > 0 AND (last_date >= ? OR listed = 'D'))
                                          OR (listed = 'D' AND bars_error LIKE '数据源没有%')""", (end,)).fetchall()
            else:
                rows = conn.execute(f"SELECT ts_code FROM sources WHERE {column} IS NOT NULL").fetchall()
        return {r[0] for r in rows}

    def coverage(self) -> dict[str, Any]:
        with connect(self.path) as conn:
            first, last, rows, codes = conn.execute(
                "SELECT MIN(trade_date), MAX(trade_date), COUNT(*), COUNT(DISTINCT ts_code) FROM bars").fetchone()
            errors = conn.execute("SELECT COUNT(*) FROM sources WHERE bars_error IS NOT NULL").fetchone()[0]
            status_codes = conn.execute("SELECT COUNT(DISTINCT ts_code) FROM status").fetchone()[0]
        return {"first_date": first, "last_date": last, "rows": rows, "codes": codes, "errors": errors,
                "status_codes": status_codes}

    def codes(self, kinds: Iterable[str] = ("stock",)) -> list[str]:
        kinds = list(kinds)
        with connect(self.path) as conn:
            rows = conn.execute(f"SELECT ts_code FROM sources WHERE rows > 0 AND kind IN ({','.join('?' * len(kinds))})"
                                " ORDER BY ts_code", kinds).fetchall()
        return [r[0] for r in rows]
