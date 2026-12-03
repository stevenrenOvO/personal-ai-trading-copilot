"""Backtest of the user's band (波段) rules on the research history.

The daily status the user sees comes from ``backend.personal.band_rules.
evaluate`` on one stock's bars up to a day. Calling it for every stock and
every day of three years would take hours, so ``daily_signals`` computes the
same quantities for all days at once. ``tests/test_band_backtest.py`` checks
on real-shaped data that, day by day, ``daily_signals`` gives exactly the
verdict ``evaluate`` gives on the bars up to that day -- the backtest and the
daily page use one rule, not two lookalikes.

Trades follow what the tool tells the user to do:
  * a 买点 at close t -> limit buy for t+1 at close x (1 + chase limit); if the
    open is above the limit (or the stock opens limit-up) the buy is skipped;
  * while holding, a conditional stop order sits at the stop line computed
    at the previous close (MA21 - 1%, or 10% under the highest close once the
    gain has reached 15%): it fills at the stop, or at the open on a gap down;
  * an exit verdict at close d (effective MA21 break or trailing hit) sells
    at the next open; a limit-down open with no trading postpones the sale;
  * T+1: nothing bought on a day is sold that day.
All prices are forward-adjusted so dividends do not look like losses; raw
prices are used only to tell whether a price-limit order could fill.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from backend.personal.band_rules import (BELOW_MA, BUY, CROSS_NO_VOLUME, NO_DATA, WAIT_CROSS, WAIT_DAILY,
                                         WEEKLY_FAIL, BandParams, _weeks)


# ----------------------------------------------------------------------------- signals

def daily_signals(frame: pd.DataFrame, params: BandParams = BandParams(), price_digits: int = 2,
                  week_complete: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Entry verdict and its inputs for every day of one stock.

    ``frame``: ascending trade_date, close (adjusted), vol. ``week_complete``
    says per row whether that bar closes its week; by default a bar closes its
    week when the next bar is in a new week (the last bar: when it is a Friday).
    """
    p = params
    f = frame.reset_index(drop=True)
    n = len(f)
    close = f["close"].astype(float).to_numpy()
    vol = f["vol"].astype(float).to_numpy()
    s_close = pd.Series(close)

    week = _weeks(f["trade_date"]).to_numpy()
    if week_complete is None:
        complete = np.zeros(n, dtype=bool)
        if n:
            complete[:-1] = week[1:] != week[:-1]
            complete[-1] = pd.Timestamp(str(f["trade_date"].iloc[-1])).weekday() == 4
    else:
        complete = np.asarray(week_complete, dtype=bool)
    weekly = pd.DataFrame({"week": week, "close": close}).groupby("week", sort=True)["close"].last()
    w_close = weekly.to_numpy()
    w_ma = weekly.rolling(p.weekly_ma).mean().to_numpy()
    w_pos = pd.Index(weekly.index).get_indexer(week)
    done = np.where(complete, w_pos, w_pos - 1)            # index of the last completed week
    valid_w = (done >= p.weekly_ma) & (done >= 1)
    d_safe = np.clip(done, 1, None)
    ma_d, ma_prev = w_ma[d_safe], w_ma[d_safe - 1]
    valid_w &= ~np.isnan(ma_prev)
    weekly_ok = valid_w & (w_close[d_safe] > ma_d) & (ma_d > ma_prev)

    ema_fast = s_close.ewm(span=p.macd_fast, adjust=False).mean()
    ema_slow = s_close.ewm(span=p.macd_slow, adjust=False).mean()
    dif = (ema_fast - ema_slow).to_numpy()
    dea = pd.Series(dif).ewm(span=p.macd_signal, adjust=False).mean().to_numpy()
    hist = 2 * (dif - dea)
    near_zero = np.abs(dif) <= p.zero_axis_band * close
    prev_hist = np.r_[np.nan, hist[:-1]]
    shrinking = (hist < 0) & (hist > prev_hist)

    cross = np.zeros(n, dtype=bool)
    cross[1:] = (dif[:-1] <= dea[:-1]) & (dif[1:] > dea[1:])
    prior = pd.Series(vol).shift(1).rolling(p.volume_window, min_periods=1).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(prior > 0, vol / prior, np.nan)
    vol_ok = ratio >= p.volume_ratio
    # The newest golden cross among the last ``cross_lookback`` bars (as evaluate scans them).
    found = np.zeros(n, dtype=bool)
    c_vol_ok = np.zeros(n, dtype=bool)
    c_near = np.zeros(n, dtype=bool)
    c_ratio = np.full(n, np.nan)
    for lag in range(p.cross_lookback - 1, -1, -1):     # older first, newer overwrite
        i = np.arange(n) - lag
        ok = (i >= 1) & (i > np.arange(n) - p.cross_lookback)
        i_safe = np.clip(i, 0, None)
        hit = ok & cross[i_safe]
        found = np.where(hit, True, found)
        c_vol_ok = np.where(hit, vol_ok[i_safe], c_vol_ok)
        c_near = np.where(hit, near_zero[i_safe], c_near)
        c_ratio = np.where(hit, ratio[i_safe], c_ratio)

    ma21 = s_close.rolling(p.exit_ma).mean().to_numpy()
    below = (~np.isnan(ma21)) & (close < ma21)
    streak = np.zeros(n, dtype=int)
    run = 0
    for k in range(n):
        run = run + 1 if below[k] else 0
        streak[k] = run
    with np.errstate(invalid="ignore"):
        broken = (close < ma21 * (1 - p.break_buffer)) | (streak >= p.break_days)
    stop = np.round(ma21 * (1 - p.break_buffer), price_digits)

    enough = np.arange(1, n + 1) >= p.min_daily_bars
    entry = np.full(n, WAIT_DAILY, dtype=object)
    entry[shrinking & near_zero] = WAIT_CROSS
    entry[found & c_near] = CROSS_NO_VOLUME
    entry[found & c_near & c_vol_ok] = BUY
    entry[broken] = BELOW_MA
    entry[~weekly_ok] = WEEKLY_FAIL
    entry[~valid_w | ~enough] = NO_DATA

    return pd.DataFrame({
        "trade_date": f["trade_date"].astype(str).to_numpy(), "close": close, "entry": entry,
        "weekly_ok": np.where(valid_w, weekly_ok, None), "near_zero": near_zero, "shrinking": shrinking,
        "cross": found, "cross_volume_ok": c_vol_ok, "cross_near_zero": c_near, "volume_ratio": c_ratio,
        "ma21": ma21, "below_streak": streak, "broken": broken, "stop": stop, "dif": dif, "hist": hist,
        "week_complete": complete,
    })


# ----------------------------------------------------------------------------- trades

@dataclass(frozen=True)
class Costs:
    """Trading costs. ``position_value`` sets how much the 5-yuan minimum
    commission weighs: a 12,000-yuan account buys about 1,500-2,400 per stock."""

    commission_rate: float = 0.00025
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.0005
    slippage: float = 0.001
    position_value: Optional[float] = 2000.0   # None: proportional costs only

    def side(self, value: float = 1.0) -> float:
        """Commission as a fraction of the traded value."""
        if self.position_value:
            return max(self.min_commission, self.position_value * self.commission_rate) / self.position_value
        return self.commission_rate

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _limit_rate(ts_code: str) -> float:
    symbol = ts_code.split(".")[0]
    if ts_code.endswith(".BJ"):
        return 0.30
    if symbol.startswith(("30", "688")):
        return 0.20
    return 0.10


def simulate_trades(ts_code: str, bars: pd.DataFrame, sig: pd.DataFrame, *, params: BandParams = BandParams(),
                    chase_limit: float = 0.02, costs: Costs = Costs(), start: Optional[str] = None,
                    end: Optional[str] = None, with_path: bool = False) -> list[dict[str, Any]]:
    """Trades for one stock. ``bars`` has raw open/high/low/close and qfq_* columns aligned with ``sig``.

    ``with_path`` adds ``path``: (date, value of 1 yuan put in at the entry
    open) for each held day's close, ending with the net value after the exit
    -- what the account simulation marks to market.
    """
    p = params
    n = len(sig)
    qo, qh, ql, qc = (bars[c].astype(float).to_numpy() for c in ("qfq_open", "qfq_high", "qfq_low", "qfq_close"))
    ro, rh, rl, rc = (bars[c].astype(float).to_numpy() for c in ("open", "high", "low", "close"))
    dates = sig["trade_date"].to_numpy()
    entry, stop_ma, broken = sig["entry"].to_numpy(), sig["stop"].to_numpy(), sig["broken"].to_numpy()
    rate = _limit_rate(ts_code)
    side = costs.side()
    trades: list[dict[str, Any]] = []
    t = 0
    while t < n - 1:
        if entry[t] != BUY or (start and dates[t] < start) or (end and dates[t] > end):
            t += 1
            continue
        b = t + 1
        limit = qc[t] * (1 + chase_limit)
        limit_up_open = ro[b] >= round(rc[t] * (1 + rate), 2) - 1e-9
        if qo[b] > limit + 1e-9 or limit_up_open or np.isnan(qo[b]):
            trades.append({"ts_code": ts_code, "signal_date": dates[t], "status": "skipped",
                           "reason": "开盘涨停买不到" if limit_up_open else "开盘高于限价，按规则不买"})
            t += 1
            continue
        cost = qo[b] * (1 + costs.slippage)
        high_close = qc[b]
        stop = stop_ma[t]
        exit_i, exit_price, reason = None, None, None
        pending_close_exit = False
        d = b + 1
        while d < n:
            # stop line and exit verdict from the close of d-1
            trailing = high_close / cost - 1 >= p.profit_switch
            trail_stop = high_close * (1 - p.trailing_drawdown)
            line = trail_stop if trailing else stop_ma[d - 1]
            pending_close_exit = (qc[d - 1] <= trail_stop) if trailing else bool(broken[d - 1])
            locked_down = (rh[d] == rl[d]) and ro[d] <= round(rc[d - 1] * (1 - rate), 2) + 1e-9
            if not locked_down:
                if not np.isnan(line) and ql[d] <= line:
                    exit_i, exit_price = d, min(qo[d], line)
                    reason = "触及回撤止损" if trailing else "触及21日线止损"
                    break
                if pending_close_exit:
                    exit_i, exit_price = d, qo[d]
                    reason = "收盘自最高回撤10%，次日开盘卖出" if trailing else "收盘有效跌破21日线，次日开盘卖出"
                    break
            high_close = max(high_close, qc[d])
            d += 1
        if exit_i is None:
            last = n - 1
            gross = qc[last] / cost - 1
            net = gross - side * 2 - costs.stamp_tax_rate - costs.slippage
            trades.append({"ts_code": ts_code, "signal_date": dates[t], "entry_date": dates[b], "status": "open",
                           "entry_price": round(cost, 4), "exit_date": dates[last], "exit_price": round(qc[last], 4),
                           "reason": "回测结束时仍持有（按最后收盘估值）", "days": int(last - b),
                           "return": net, "max_gain": high_close / cost - 1})
            if with_path:
                trades[-1]["path"] = _path(dates, qc, b, last, cost, net)
            break
        sell = exit_price * (1 - costs.slippage)
        gross = sell / cost - 1
        trades.append({"ts_code": ts_code, "signal_date": dates[t], "entry_date": dates[b], "status": "closed",
                       "entry_price": round(cost, 4), "exit_date": dates[exit_i], "exit_price": round(sell, 4),
                       "reason": reason, "days": int(exit_i - b),
                       "return": gross - side * 2 - costs.stamp_tax_rate,
                       "max_gain": high_close / cost - 1})
        if with_path:
            trades[-1]["path"] = _path(dates, qc, b, exit_i, cost, trades[-1]["return"])
        t = exit_i  # a new signal can start from the exit day's close
    return trades


def _path(dates, qc, b: int, last: int, cost: float, net: float) -> list[tuple[str, float]]:
    """Closing value of 1 yuan bought at ``b``'s open; the last day carries the net exit value
    (costs are all charged on the exit day)."""
    out = [(str(dates[d]), float(qc[d] / cost)) for d in range(b, last)]
    out.append((str(dates[last]), float(1 + net)))
    return out


# ----------------------------------------------------------------------------- statistics

def trade_stats(trades: Iterable[dict[str, Any]]) -> dict[str, Any]:
    closed = [t for t in trades if t.get("status") == "closed"]
    skipped = [t for t in trades if t.get("status") == "skipped"]
    out: dict[str, Any] = {"closed": len(closed), "skipped": len(skipped),
                           "open": sum(1 for t in trades if t.get("status") == "open")}
    if not closed:
        return {**out, "note": "没有平仓交易"}
    closed = sorted(closed, key=lambda t: (t.get("exit_date") or "", t.get("ts_code") or ""))  # streaks in time order
    r = np.array([t["return"] for t in closed])
    wins, losses = r[r > 0], r[r <= 0]
    streak = worst = 0
    for value in r:
        streak = streak + 1 if value <= 0 else 0
        worst = max(worst, streak)
    out.update(
        win_rate=float(len(wins) / len(r)), mean=float(r.mean()), median=float(np.median(r)),
        avg_win=float(wins.mean()) if len(wins) else None, avg_loss=float(losses.mean()) if len(losses) else None,
        payoff=float(wins.mean() / -losses.mean()) if len(wins) and len(losses) and losses.mean() < 0 else None,
        expectancy=float(r.mean()), best=float(r.max()), worst=float(r.min()),
        avg_days=float(np.mean([t["days"] for t in closed])), max_losing_streak=int(worst),
        sample_note="样本不足 30 笔，结论不可靠" if len(r) < 30 else None,
    )
    return out


# ----------------------------------------------------------------------------- account

def portfolio(trades: Iterable[dict[str, Any]], *, capital: float = 12000.0, slots: int = 6,
              seeds: Iterable[int] = range(20)) -> dict[str, Any]:
    """Run the trades through one small account.

    The account holds at most ``slots`` stocks; each buy takes an equal share
    of the free cash (cash / free slots). When more stocks signal on a day than
    there are free slots, which ones get bought is a coin toss -- so the run
    is repeated with several random seeds and the spread is reported, instead
    of one lucky or unlucky ordering. Trades need ``path`` (see
    ``simulate_trades(with_path=True)``).
    """
    cands = [t for t in trades if t.get("status") in ("closed", "open") and t.get("path")]
    if not cands:
        return {"note": "没有可用的交易"}
    by_entry: dict[str, list[int]] = {}
    for i, t in enumerate(cands):
        by_entry.setdefault(t["entry_date"], []).append(i)
    values = [dict(t["path"]) for t in cands]
    calendar = sorted({d for t in cands for d, _ in t["path"]})
    runs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        cash, held = capital, {}          # trade index -> money put in
        holding_codes: set[str] = set()
        curve, taken, exposure, last_value = [], 0, [], {}
        for day in calendar:
            for i in [i for i in held if cands[i]["path"][-1][0] == day]:
                cash += held.pop(i) * cands[i]["path"][-1][1]
                holding_codes.discard(cands[i]["ts_code"])
            todays = by_entry.get(day, [])
            for i in rng.permutation(todays) if todays else []:
                if len(held) >= slots or cands[i]["ts_code"] in holding_codes:
                    continue
                money = cash / (slots - len(held))
                cash -= money
                held[i] = money
                holding_codes.add(cands[i]["ts_code"])
                taken += 1
            for i in held:                 # a suspended stock keeps its last close
                last_value[i] = values[i].get(day, last_value.get(i, 1.0))
            invested = sum(m * last_value[i] for i, m in held.items())
            curve.append(cash + invested)
            exposure.append(invested / (cash + invested) if cash + invested > 0 else 0.0)
        eq = np.array(curve)
        peak = np.maximum.accumulate(eq)
        years = max(len(calendar) / 244, 1e-9)
        runs.append({"seed": int(seed), "final": float(eq[-1]), "return": float(eq[-1] / capital - 1),
                     "annual": float((eq[-1] / capital) ** (1 / years) - 1),
                     "max_drawdown": float((eq / peak - 1).min()), "trades": taken,
                     "avg_exposure": float(np.mean(exposure))})
    ret = np.array([r["return"] for r in runs])
    dd = np.array([r["max_drawdown"] for r in runs])
    return {"capital": capital, "slots": slots, "start": calendar[0], "end": calendar[-1], "runs": len(runs),
            "return_median": float(np.median(ret)), "return_min": float(ret.min()), "return_max": float(ret.max()),
            "annual_median": float(np.median([r["annual"] for r in runs])),
            "max_drawdown_median": float(np.median(dd)), "max_drawdown_worst": float(dd.min()),
            "trades_median": float(np.median([r["trades"] for r in runs])),
            "exposure_median": float(np.median([r["avg_exposure"] for r in runs])), "detail": runs}
