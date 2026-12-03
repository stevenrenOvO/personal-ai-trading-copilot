"""V1.3 step 3: does each condition of the band rule actually help?

    python -m backend.research.conditions

A 买点 needs all of these on the same day (see ``band_backtest.daily_signals``,
which matches ``band_rules.evaluate`` day by day):

* ``weekly_ok``        weekly close above a rising 13-week MA
* ``above_ma21``       not an effective break of the 21-day MA
* ``cross``            a MACD golden cross within the last 3 days
* ``cross_near_zero``  that cross happened with DIF near the zero axis
* ``cross_volume_ok``  volume on the cross day >= 1.2 x the prior 5 days

For every stock and day the forward return is measured as the tool would
trade it: buy at the next open, value at the close ``h`` days later
(h = 5, 10, 20), forward-adjusted prices. Two views:

1. **Each condition alone** -- days where it holds vs days where it does not.
2. **Leave one out** -- days where every *other* condition holds, split by
   this one. This is the condition's own contribution to the 买点.

Returns are also shown as **excess** over the average of all stocks that
same day, so a condition that merely happens to fire in rising markets does
not look clever. Days overlap (a 20-day window starting each day), so the
counts overstate how independent the samples are; differences of a few
tenths of a percent are noise.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.data.config import get_settings
from backend.personal.band_rules import BandParams
from backend.personal.instruments import price_digits
from backend.research.band_backtest import daily_signals
from backend.research.store import ResearchStore, default_path

HORIZONS = (5, 10, 20)
CONDITIONS = {
    "weekly_ok": "周线在上升的 13 周线之上",
    "above_ma21": "没有有效跌破 21 日线",
    "cross": "3 天内出现 MACD 金叉",
    "cross_near_zero": "金叉发生在零轴附近",
    "cross_volume_ok": "金叉当天放量（≥前 5 日均量 1.2 倍）",
}
EXTRA = {"shrinking": "绿柱在缩短（等待金叉）", "near_zero": "DIF 在零轴附近（当天）"}


def stock_panel(bars: pd.DataFrame, code: str, params: BandParams = BandParams()) -> pd.DataFrame:
    """One row per day: the rule's conditions and forward returns from the next open."""
    bars = bars.dropna(subset=["qfq_open", "qfq_close"]).reset_index(drop=True)
    if len(bars) < params.min_daily_bars + 2:
        return pd.DataFrame()
    frame = pd.DataFrame({"trade_date": bars["trade_date"], "close": bars["qfq_close"], "vol": bars["vol"]})
    sig = daily_signals(frame, params, price_digits=price_digits(code))
    enough = np.arange(1, len(sig) + 1) >= params.min_daily_bars
    valid = enough & sig["weekly_ok"].notna().to_numpy()
    qo = bars["qfq_open"].astype(float).to_numpy()
    qc = bars["qfq_close"].astype(float).to_numpy()
    n = len(bars)
    out = pd.DataFrame({
        "ts_code": code, "trade_date": sig["trade_date"],
        "weekly_ok": sig["weekly_ok"].fillna(False).astype(bool).to_numpy(),
        "above_ma21": ~sig["broken"].astype(bool).to_numpy(),
        "cross": sig["cross"].astype(bool).to_numpy(),
        "cross_near_zero": (sig["cross"] & sig["cross_near_zero"]).astype(bool).to_numpy(),
        "cross_volume_ok": (sig["cross"] & sig["cross_volume_ok"]).astype(bool).to_numpy(),
        "shrinking": sig["shrinking"].astype(bool).to_numpy(),
        "near_zero": sig["near_zero"].astype(bool).to_numpy(),
    })
    entry = np.r_[qo[1:], np.nan]                     # buy at the next open
    for h in HORIZONS:
        exit_ = np.full(n, np.nan)
        exit_[: max(n - h, 0)] = qc[h:]               # close h days later (day t+h)
        out[f"r{h}"] = exit_ / entry - 1
    return out[valid].reset_index(drop=True)


def build_panel(store: ResearchStore, *, start: str, end: str, codes: Optional[list[str]] = None,
                report=print) -> pd.DataFrame:
    codes = codes or store.codes(("stock",))
    parts = []
    for i, code in enumerate(codes, 1):
        panel = stock_panel(store.bars(code), code)
        if not panel.empty:
            parts.append(panel[(panel["trade_date"] >= start) & (panel["trade_date"] <= end)])
        if i % 500 == 0:
            report(f"[conditions] {i}/{len(codes)} 只")
    panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if panel.empty:
        return panel
    for h in HORIZONS:  # excess over the same day's average of all stocks
        panel[f"x{h}"] = panel[f"r{h}"] - panel.groupby("trade_date")[f"r{h}"].transform("mean")
    return panel


def _summary(rows: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"n": int(len(rows))}
    for h in HORIZONS:
        r = rows[f"r{h}"].dropna()
        x = rows[f"x{h}"].dropna()
        out[f"mean{h}"] = float(r.mean()) if len(r) else None
        out[f"median{h}"] = float(r.median()) if len(r) else None
        out[f"win{h}"] = float((r > 0).mean()) if len(r) else None
        out[f"excess{h}"] = float(x.mean()) if len(x) else None
    return out


def _split(panel: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
    return {"true": _summary(panel[mask]), "false": _summary(panel[~mask])}


def analyse(panel: pd.DataFrame, *, oos_start: str) -> dict[str, Any]:
    result: dict[str, Any] = {"days": int(len(panel)), "stocks": int(panel["ts_code"].nunique()),
                              "baseline": _summary(panel), "alone": {}, "leave_one_out": {}, "by_year": {}}
    for key in list(CONDITIONS) + list(EXTRA):
        result["alone"][key] = _split(panel, panel[key])
    years = panel["trade_date"].str[:4]
    period = np.where(panel["trade_date"] >= oos_start, "样本外", "样本内")
    for key in CONDITIONS:
        others = np.ones(len(panel), dtype=bool)
        for other in CONDITIONS:
            if other != key:
                others &= panel[other].to_numpy()
        sub = panel[others]
        result["leave_one_out"][key] = _split(sub, sub[key])
        rows = {}
        for label, group in list(sub.groupby(years[others])) + list(sub.groupby(period[others])):
            rows[str(label)] = _split(group, group[key])
        result["by_year"][key] = rows
    allc = np.ones(len(panel), dtype=bool)
    for key in CONDITIONS:
        allc &= panel[key].to_numpy()
    result["buy_point"] = _summary(panel[allc])
    result["buy_point_by_period"] = {str(k): _summary(g) for k, g in panel[allc].groupby(period[allc])}
    return result


def _pct(x: Any) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.2f}%"


def _row(name: str, s: dict[str, Any]) -> str:
    win = "—" if s["win10"] is None else f"{s['win10'] * 100:.1f}%"
    return (f"| {name} | {s['n']:,} | {_pct(s['mean5'])} | {_pct(s['mean10'])} | {_pct(s['mean20'])} | "
            f"{_pct(s['excess10'])} | {_pct(s['excess20'])} | {win} |")


HEAD = ("| | 天数 | 5 日 | 10 日 | 20 日 | 10 日超额 | 20 日超额 | 10 日上涨比例 |\n"
        "|---|---|---|---|---|---|---|---|")


def markdown(result: dict[str, Any], *, period: dict[str, str]) -> str:
    lines = [f"# 波段规则逐条检验（{period['start']}–{period['end']}，样本外自 {period['oos_start']}）", "",
             f"生成时间 {result.get('generated_at', '')}；股票 {result['stocks']:,} 只，股票-交易日 {result['days']:,} 个。"
             "收益按次日开盘买入、持有 h 天后收盘计（前复权，未扣费用）；超额 = 减去同一天全部股票的平均值。", "",
             "## 1. 买点本身", "", HEAD, _row("所有股票-交易日", result["baseline"]),
             _row("满足全部条件（买点）", result["buy_point"])]
    lines += [_row(f"买点 · {k}", v) for k, v in result["buy_point_by_period"].items()]
    lines += ["", "## 2. 每个条件单独看（满足 vs 不满足）", "", HEAD]
    for key, label in {**CONDITIONS, **EXTRA}.items():
        s = result["alone"][key]
        lines += [_row(f"{label} ✓", s["true"]), _row(f"{label} ✗", s["false"])]
    lines += ["", "## 3. 去掉一个条件（其他条件都满足时，这一条满足 vs 不满足）", "",
              "这张表回答「这一条值不值得留」：✓ 行就是买点，✗ 行是「只差这一条」的日子。✓ 不比 ✗ 好，这条就没有帮上忙。", "", HEAD]
    for key, label in CONDITIONS.items():
        if key == "cross":
            continue  # implied by the two cross conditions below; it cannot be left out on its own
        s = result["leave_one_out"][key]
        lines += [_row(f"{label} ✓", s["true"]), _row(f"{label} ✗", s["false"])]
    lines += ["", "「3 天内出现金叉」包含在后两条里（零轴附近的金叉、放量的金叉），不能单独去掉，所以不列。"]
    lines += ["", "## 4. 分年份和样本内外（去掉一个条件，10 日超额：✓ / ✗）", "",
              "| 条件 | " + " | ".join(next(iter(result["by_year"].values())).keys()) + " |",
              "|---|" + "---|" * len(next(iter(result["by_year"].values())))]
    for key, label in CONDITIONS.items():
        if key == "cross":
            continue
        cells = []
        for s in result["by_year"][key].values():
            t, f = s["true"], s["false"]
            note = "（样本少）" if t["n"] < 300 or f["n"] < 300 else ""
            cells.append(f"{_pct(t['excess10'])} / {_pct(f['excess10'])}{note}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="波段规则逐条检验")
    parser.add_argument("--start", default="20240401")
    parser.add_argument("--end", default="20261127")
    parser.add_argument("--oos-start", default="20250701")
    parser.add_argument("--db")
    args = parser.parse_args(argv)
    root = get_settings().db_path.parent
    store = ResearchStore(Path(args.db) if args.db else default_path(root))
    panel = build_panel(store, start=args.start, end=args.end)
    result = analyse(panel, oos_start=args.oos_start)
    result["generated_at"] = datetime.now().isoformat(timespec="seconds")
    period = {"start": args.start, "end": args.end, "oos_start": args.oos_start}
    out = root / "research" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"conditions-{stamp}.json").write_text(json.dumps({**result, "period": period}, ensure_ascii=False),
                                                  encoding="utf-8")
    text = markdown(result, period=period)
    (out / f"conditions-{stamp}.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[conditions] 报告：{out / f'conditions-{stamp}.md'}")


if __name__ == "__main__":
    main()
