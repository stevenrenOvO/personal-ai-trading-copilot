"""What kind of security a code is: exchange, fund (ETF/LOF) or stock, price tick.

Exchange-traded funds trade in 0.001 yuan steps while stocks trade in 0.01,
so limit and stop prices for a fund keep three decimals.
"""

from __future__ import annotations

from typing import Any, Optional

_SH_FUND = ("5",)                 # 50/51/52/56/58: Shanghai funds and ETFs
_SZ_FUND = ("15", "16", "18")     # Shenzhen ETFs, LOFs and closed-end funds


def exchange_for(symbol: str) -> str:
    """Exchange suffix for a six-digit symbol."""
    if symbol.startswith(("60", "68", "90") + _SH_FUND):
        return "SH"
    if symbol.startswith(("43", "83", "87", "88", "92")):
        return "BJ"
    return "SZ"


def fix_exchange(ts_code: str) -> str:
    """Correct a fund code saved with the wrong exchange (e.g. 588000.SZ -> 588000.SH)."""
    symbol, _, exchange = str(ts_code).partition(".")
    if exchange == "SZ" and symbol.startswith(_SH_FUND):
        return f"{symbol}.SH"
    if exchange == "SH" and symbol.startswith(_SZ_FUND):
        return f"{symbol}.SZ"
    return ts_code


def is_fund(ts_code: Optional[str]) -> bool:
    symbol, _, exchange = str(ts_code or "").partition(".")
    return (exchange == "SH" and symbol.startswith(_SH_FUND)) or (exchange == "SZ" and symbol.startswith(_SZ_FUND))


def price_digits(ts_code: Optional[str]) -> int:
    return 3 if is_fund(ts_code) else 2


def round_price(value: Any, ts_code: Optional[str]) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, price_digits(ts_code))
