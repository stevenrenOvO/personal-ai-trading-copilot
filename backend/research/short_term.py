"""V1.3 step 5: how do the opportunity page's A/B/C picks do after you buy them?

    python -m backend.research.short_term --start 20260701 --end 20261127

The picks come from the same engines the 机会 page uses
(``OpportunitySetupEngine`` + ``OpportunityRankingEngine``) run day by day on
the full-market daily history the daily tool keeps
(``data/history/market_history.db``), using data up to the signal day only.
Picking is the slow part (about 10 s a day), so the picks are cached in
``<data root>/research/opportunity_picks.json`` and a rerun only adds new days.

Trading, as a person following the page would do it with daily bars only:

* buy at the next day's open (T+1) -- unless it opens at the up limit, which
  counts as **not bought** (never as a fill at the limit);
* sell at the open k trading days later (k = 1, 3, 5; k = 1 is the earliest
  T+1 allows); a stock locked at the down limit that day cannot be sold and
  the sale moves to the next open;
* costs as in the band backtest (commission with the 5-yuan minimum on a
  2,000-yuan position, stamp tax on the sale, slippage both ways);
* dividends are taken out using ``pre_close`` so an ex-dividend gap is not
  counted as a loss.

Each pick is compared with **every other stock bought the same way on the
same day** (the control group): a tier that cannot beat that is not picking
anything useful.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from backend.data.config import get_settings
from backend.research.band_backtest import Costs

HORIZONS = (1, 3, 5)


# ----------------------------------------------------------------------------- picks

def collect_picks(provider, days: list[str], cache: Path, *, report: Callable[[str], None] = print,
                  build: Optional[Callable[[str], list[dict[str, Any]]]] = None) -> dict[str, list[dict[str, Any]]]:
    """{day: [pick, ...]} for every day, computing only days not in ``cache`` yet."""
    cache = Path(cache)
    saved: dict[str, list[dict[str, Any]]] = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if build is None:
        from backend.opportunity.ranking import OpportunityRankingEngine
        from backend.opportunity.setups import OpportunitySetupEngine

        setups_engine, ranking_engine = OpportunitySetupEngine(provider), OpportunityRankingEngine(provider)

        def build(day: str) -> list[dict[str, Any]]:
            setups = setups_engine.build(day)
            if not setups.available:
                return []
            plan = ranking_engine.build(day, setups=setups)
            return [{"ts_code": p.ts_code, "name": p.name, "tier": p.tier, "type": p.opportunity_type,
                     "score": round(float(p.score), 2), "rank": p.rank, "stage": plan.stage, "sector": p.sector,
                     "height": p.board_height} for p in plan.plans]

    todo = [d for d in days if d not in saved]
    for i, day in enumerate(todo, 1):
        saved[day] = build(day)
        if i % 5 == 0 or i == len(todo):
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
            report(f"[short] {i}/{len(todo)} 天 · {day} · {len(saved[day])} 只")
    return {d: saved[d] for d in days if d in saved}


# ----------------------------------------------------------------------------- prices

def price_panel(bars: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Date x code tables of open, adjusted open and the ex-dividend factor."""
    bars = bars.sort_values(["ts_code", "trade_date"])
    prev_close = bars.groupby("ts_code")["close"].shift(1)
    step = (prev_close / bars["pre_close"]).where(bars["pre_close"] > 0).fillna(1.0)
    step = step.where((step > 0.5) & (step < 2.0), 1.0)        # guard against bad rows
    bars = bars.assign(factor=step.groupby(bars["ts_code"]).cumprod())
    table = {c: bars.pivot(index="trade_date", columns="ts_code", values=c)
             for c in ("open", "high", "low", "close", "pre_close", "factor")}
    table["adj_open"] = table["open"] * table["factor"]
    return table


def _limit_rate(code: str, name: str = "") -> float:
    symbol = code.split(".")[0]
    if "ST" in name.upper():
        return 0.05
    if code.endswith(".BJ"):
        return 0.30
    if symbol.startswith(("30", "68")):
        return 0.20
    return 0.10


def _limit(pre_close: float, rate: float, up: bool) -> float:
    return round(pre_close * (1 + rate if up else 1 - rate) + 1e-9, 2)


def evaluate(picks: dict[str, list[dict[str, Any]]], table: dict[str, pd.DataFrame], *,
             costs: Costs = Costs(), horizons: tuple[int, ...] = HORIZONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(trades, control): one row per pick, and the same-day average of all other stocks."""
    dates = list(table["open"].index)
    pos = {d: i for i, d in enumerate(dates)}
    o, h, lo, pc, adj = (table[c] for c in ("open", "high", "low", "pre_close", "adj_open"))
    round_trip = 2 * costs.side() + costs.stamp_tax_rate + 2 * costs.slippage
    rows = []
    for day, items in picks.items():
        if day not in pos or pos[day] + 1 >= len(dates):
            continue
        b = pos[day] + 1
        for p in items:
            code = p["ts_code"]
            row = {**p, "date": day, "entry_date": dates[b], "filled": False}
            if code not in o.columns or np.isnan(o.at[dates[b], code]):
                row["reason"] = "次日停牌"
                rows.append(row)
                continue
            rate = _limit_rate(code, p.get("name", ""))
            if o.at[dates[b], code] >= _limit(pc.at[dates[b], code], rate, up=True) - 1e-9:
                row["reason"] = "次日开盘涨停，买不到"
                rows.append(row)
                continue
            row["filled"] = True
            row["reason"] = ""
            for k in horizons:
                s = b + k
                while s < len(dates):                   # locked limit-down or suspended: sell at the next open
                    op = o.at[dates[s], code]
                    locked = (not np.isnan(op) and h.at[dates[s], code] == lo.at[dates[s], code]
                              and op <= _limit(pc.at[dates[s], code], rate, up=False) + 1e-9)
                    if not np.isnan(op) and not locked:
                        break
                    s += 1
                if s >= len(dates):
                    row[f"r{k}"] = np.nan
                    continue
                gross = adj.at[dates[s], code] / adj.at[dates[b], code] - 1
                row[f"r{k}"] = gross - round_trip
                row[f"days{k}"] = s - b
            rows.append(row)
    trades = pd.DataFrame(rows)

    # Control: every stock bought at the same open (not limit-up), sold k opens later, same costs.
    up_open = o >= (pc * 1.0).apply(lambda col: np.round(col * (1 + _limit_rate(col.name)) + 1e-9, 2)) - 1e-9
    control = {}
    for k in horizons:
        fwd = adj.shift(-k) / adj - 1 - round_trip              # bought at day's open, sold k opens later
        fwd = fwd.where(~up_open)
        control[f"c{k}"] = fwd.mean(axis=1)
        control[f"cw{k}"] = (fwd > 0).sum(axis=1) / fwd.notna().sum(axis=1)
    control = pd.DataFrame(control)
    control.index.name = "entry_date"
    return trades, control.reset_index()


# ----------------------------------------------------------------------------- statistics

def summarise(trades: pd.DataFrame, control: pd.DataFrame, horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    if trades.empty:
        return {"signals": 0}
    filled = trades[trades["filled"]].merge(control, on="entry_date", how="left")
    out: dict[str, Any] = {"signals": int(len(trades)), "filled": int(len(filled)),
                           "not_filled": int((~trades["filled"]).sum()),
                           "days": int(trades["date"].nunique())}
    for k in horizons:
        r = filled[f"r{k}"].dropna()
        x = (filled[f"r{k}"] - filled[f"c{k}"]).dropna()
        out[f"mean{k}"] = float(r.mean()) if len(r) else None
        out[f"median{k}"] = float(r.median()) if len(r) else None
        out[f"win{k}"] = float((r > 0).mean()) if len(r) else None
        out[f"excess{k}"] = float(x.mean()) if len(x) else None
        out[f"control{k}"] = float(filled[f"c{k}"].mean()) if len(r) else None
        if len(r) >= 20:   # drop the best 5% so a few lucky names cannot carry it
            out[f"mean{k}_trim"] = float(r[r <= r.quantile(0.95)].mean())
    return out


def analyse(trades: pd.DataFrame, control: pd.DataFrame, *, split: str) -> dict[str, Any]:
    trades = trades.copy()
    trades["period"] = np.where(trades["date"] >= split, "后半段", "前半段")
    trades["month"] = trades["date"].str[:6]
    result: dict[str, Any] = {"all": summarise(trades, control), "by_tier": {}, "by_tier_period": {},
                              "by_type": {}, "by_stage": {}, "by_month": {}}
    for key, group in trades.groupby("tier"):
        result["by_tier"][key] = summarise(group, control)
        for period, sub in group.groupby("period"):
            result["by_tier_period"][f"{key} · {period}"] = summarise(sub, control)
    for name in ("type", "stage", "month"):
        if name not in trades:
            continue
        for key, group in trades.groupby(name):
            result[f"by_{name}"][str(key)] = summarise(group, control)
    reasons = trades.loc[~trades["filled"], "reason"].value_counts().to_dict()
    result["not_filled_reasons"] = {str(k): int(v) for k, v in reasons.items()}
    return result


def _pct(x: Any) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.2f}%"


HEAD = ("| | 信号 | 买到 | 次日卖 | 3 日 | 5 日 | 次日卖胜率 | 次日卖超额 | 3 日超额 | 5 日超额 | 去掉最好 5% 后次日卖 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|")


def _row(name: str, s: dict[str, Any]) -> str:
    if not s.get("filled"):
        return f"| {name} | {s.get('signals', 0)} | 0 | — | — | — | — | — | — | — | — |"
    win = "—" if s.get("win1") is None else f"{s['win1'] * 100:.1f}%"
    note = "（样本少）" if s["filled"] < 30 else ""
    return (f"| {name}{note} | {s['signals']} | {s['filled']} | {_pct(s['mean1'])} | {_pct(s['mean3'])} | "
            f"{_pct(s['mean5'])} | {win} | {_pct(s['excess1'])} | {_pct(s['excess3'])} | {_pct(s['excess5'])} | "
            f"{_pct(s.get('mean1_trim'))} |")


def markdown(result: dict[str, Any], *, period: dict[str, str]) -> str:
    c = result["costs"]
    lines = [f"# 机会页短线模型验证（信号日 {period['start']}–{period['end']}）", "",
             f"生成时间 {result['generated_at']}。次日开盘买入（开盘涨停算买不到），k 个交易日后开盘卖出；"
             f"扣费用（佣金最低 {c['min_commission']:.0f} 元按每笔 {c['position_value'] or 0:.0f} 元计、印花税、双边滑点 "
             f"{c['slippage']:.1%}）。超额 = 减去同一天所有股票按同样方法买卖的平均值。"
             f"前后半段以 {period['split']} 分界。", "",
             "## 分级", "", HEAD, _row("全部", result["all"])]
    lines += [_row(f"{k} 级", v) for k, v in sorted(result["by_tier"].items())]
    lines += [_row(f"{k}", v) for k, v in sorted(result["by_tier_period"].items())]
    lines += ["", "## 机会类型", "", HEAD] + [_row(k, v) for k, v in result["by_type"].items()]
    lines += ["", "## 市场阶段", "", HEAD] + [_row(k, v) for k, v in result["by_stage"].items()]
    lines += ["", "## 按月", "", HEAD] + [_row(k, v) for k, v in sorted(result["by_month"].items())]
    lines += ["", "没买到的原因：" + ("；".join(f"{k} {v}" for k, v in result["not_filled_reasons"].items()) or "无")]
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="机会页短线模型验证")
    parser.add_argument("--start", default="20260701")
    parser.add_argument("--end", default="20261127")
    parser.add_argument("--split", default="20260915", help="前后半段分界（信号日）")
    parser.add_argument("--position-value", type=float, default=2000.0)
    args = parser.parse_args(argv)

    from backend.data.providers.history import HistoryProvider

    root = get_settings().db_path.parent
    provider = HistoryProvider()
    bars = provider.history.load(start_date="20260101", end_date="20991231")
    days = sorted(d for d in bars["trade_date"].astype(str).unique() if args.start <= d <= args.end)
    picks = collect_picks(provider, days, root / "research" / "opportunity_picks.json")
    costs = Costs(position_value=args.position_value or None)
    trades, control = evaluate(picks, price_panel(bars), costs=costs)
    result = analyse(trades, control, split=args.split)
    result.update(generated_at=datetime.now().isoformat(timespec="seconds"), costs=costs.to_dict())
    period = {"start": args.start, "end": args.end, "split": args.split}
    out = root / "research" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    text = markdown(result, period=period)
    (out / f"short-{stamp}.md").write_text(text, encoding="utf-8")
    (out / f"short-{stamp}.json").write_text(json.dumps({**result, "period": period}, ensure_ascii=False,
                                                        default=float), encoding="utf-8")
    trades.to_csv(out / f"short-{stamp}-trades.csv", index=False, encoding="utf-8-sig")
    print(text)
    print(f"[short] 报告：{out / f'short-{stamp}.md'}")


if __name__ == "__main__":
    main()
