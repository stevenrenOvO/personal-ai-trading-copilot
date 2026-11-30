"""Names of exchange-traded funds, so an ETF can be found by name.

The local stock list holds stocks only. The ETF list comes from Sina's free
market-centre endpoint, is cached under ``<data root>/cache/etf_list.json``
and refreshed at most once a week; when the network fails the last cached
list is used, and with no cache the search simply finds no ETFs.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

_URL = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeDataSimple"
_MAX_AGE = 7 * 24 * 3600
_RETRY_AFTER = 30 * 60
_PAGE = 100
_MAX_PAGES = 40

_lock = threading.Lock()
_memory: dict[str, Any] = {"path": None, "frame": None, "loaded_at": 0.0, "failed_at": 0.0}


def _fetch_sina() -> list[dict[str, str]]:
    import requests

    rows: list[dict[str, str]] = []
    for page in range(1, _MAX_PAGES + 1):
        resp = requests.get(_URL, params={"page": page, "num": _PAGE, "sort": "symbol", "asc": 1,
                                          "node": "etf_hq_fund"},
                            headers={"Referer": "https://finance.sina.com.cn"}, timeout=8)
        batch = resp.json() or []
        for item in batch:
            symbol, name = str(item.get("symbol") or ""), str(item.get("name") or "").strip()
            if len(symbol) == 8 and symbol[:2] in ("sh", "sz") and name:
                rows.append({"ts_code": f"{symbol[2:]}.{symbol[:2].upper()}", "name": name})
        if len(batch) < _PAGE:
            break
    return rows


_fetcher: Callable[[], list[dict[str, str]]] = _fetch_sina


def set_fetcher(fetcher: Optional[Callable[[], list[dict[str, str]]]]) -> None:
    """Replace the network fetcher (tests); ``None`` restores the default."""
    global _fetcher
    _fetcher = fetcher or _fetch_sina
    _memory.update(path=None, frame=None, loaded_at=0.0, failed_at=0.0)


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["ts_code", "name"])


def etf_list(root: Any) -> pd.DataFrame:
    """ts_code/name of listed ETFs; never raises."""
    path = Path(root) / "cache" / "etf_list.json"
    now = time.time()
    with _lock:
        if _memory["path"] != path:
            _memory.update(path=path, frame=None, loaded_at=0.0, failed_at=0.0)
        frame, saved_at = _memory["frame"], _memory["loaded_at"]
        if frame is None:
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                frame, saved_at = pd.DataFrame(cached.get("items") or [], columns=["ts_code", "name"]), float(cached.get("saved_at") or 0)
            except (OSError, ValueError):
                frame, saved_at = None, 0.0
        fresh = frame is not None and not frame.empty and now - saved_at < _MAX_AGE
        if not fresh and now - _memory["failed_at"] > _RETRY_AFTER:
            try:
                rows = _fetcher()
            except Exception:  # noqa: BLE001 - offline: keep what we have
                rows = []
            if rows:
                frame, saved_at = pd.DataFrame(rows, columns=["ts_code", "name"]).drop_duplicates("ts_code"), now
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"saved_at": now, "items": frame.to_dict("records")},
                                               ensure_ascii=False), encoding="utf-8")
                except OSError:
                    pass
            else:
                _memory["failed_at"] = now
        _memory.update(frame=frame, loaded_at=saved_at)
        return frame.copy() if frame is not None else _empty()
