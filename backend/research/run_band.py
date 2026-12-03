"""Run the band-rule backtest over the whole research history and write a report.

    python -m backend.research.run_band --oos-start 20250701

Signals use forward-adjusted closes; trades follow the tool's instructions
(see ``band_backtest``). The period before ``--oos-start`` is in-sample,
the rest out-of-sample; no parameter is tuned on either, but the split is
kept so later tuning can be judged honestly. Results go to
``<data root>/research/reports/``.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.data.config import get_settings
from backend.personal.band_rules import BUY, BandParams
from backend.personal.instruments import price_digits
from backend.research.band_backtest import Costs, daily_signals, portfolio, simulate_trades, trade_stats
from backend.research.store import ResearchStore, default_path


def _benchmark(store: ResearchStore, code: str, start: str, end: str) -> dict[str, Any]:
    bars = store.bars(code, start, end)
    if bars.empty:
        return {"code": code, "note": "没有指数数据"}
    close = bars["close"].astype(float)
    peak = close.cummax()
    return {"code": code, "start": bars["trade_date"].iloc[0], "end": bars["trade_date"].iloc[-1],
            "return": float(close.iloc[-1] / close.iloc[0] - 1), "max_drawdown": float((close / peak - 1).min())}


def backtest(store: ResearchStore, *, start: str, end: str, oos_start: str, params: BandParams = BandParams(),
             costs: Costs = Costs(), codes: Optional[list[str]] = None, capital: float = 12000.0, slots: int = 6,
             report=print) -> dict[str, Any]:
    codes = codes or store.codes(("stock",))
    trades: list[dict[str, Any]] = []
    buy_signals = 0
    started = time.time()
    for i, code in enumerate(codes, 1):
        bars = store.bars(code)
        bars = bars.dropna(subset=["qfq_close", "qfq_open", "qfq_low", "qfq_high"]).reset_index(drop=True)
        if len(bars) < params.min_daily_bars + 2:
            continue
        frame = pd.DataFrame({"trade_date": bars["trade_date"], "close": bars["qfq_close"], "vol": bars["vol"]})
        sig = daily_signals(frame, params, price_digits=price_digits(code))
        buy_signals += int(((sig["entry"] == BUY) & (sig["trade_date"] >= start) & (sig["trade_date"] <= end)).sum())
        trades += simulate_trades(code, bars, sig, params=params, costs=costs, start=start, end=end, with_path=True)
        if i % 500 == 0:
            report(f"[band] {i}/{len(codes)} 只 · {len(trades)} 笔 · {time.time() - started:.0f} 秒")
    closed = [t for t in trades if t["status"] == "closed"]
    ins = [t for t in trades if t["signal_date"] < oos_start]
    oos = [t for t in trades if t["signal_date"] >= oos_start]
    by_year: dict[str, Any] = {}
    for t in closed:
        by_year.setdefault(t["signal_date"][:4], []).append(t)
    account = {"all": portfolio(trades, capital=capital, slots=slots),
               "out_of_sample": portfolio(oos, capital=capital, slots=slots)}
    for t in trades:
        t.pop("path", None)
    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.get("reason", "")] = reasons.get(t.get("reason", ""), 0) + 1
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "period": {"start": start, "end": end, "oos_start": oos_start}, "stocks": len(codes),
        "params": params.to_dict(), "costs": costs.to_dict(), "buy_signals": buy_signals,
        "all": trade_stats(trades), "in_sample": trade_stats(ins), "out_of_sample": trade_stats(oos),
        "by_year": {y: trade_stats(v) for y, v in sorted(by_year.items())}, "reasons": reasons,
        "account": account,
        "benchmark": {"in_sample": _benchmark(store, "000300.SH", start, oos_start),
                      "out_of_sample": _benchmark(store, "000300.SH", oos_start, end),
                      "all": _benchmark(store, "000300.SH", start, end)},
        "trades": trades,
    }


def _pct(x: Any) -> str:
    return "—" if x is None else f"{x * 100:.2f}%"


def markdown(result: dict[str, Any]) -> str:
    def block(name: str, s: dict[str, Any]) -> str:
        if not s.get("closed"):
            return f"| {name} | 0 | — | — | — | — | — | — |"
        return (f"| {name} | {s['closed']} | {_pct(s['win_rate'])} | {_pct(s['mean'])} | {_pct(s['median'])} | "
                f"{s['payoff']:.2f} | {s['avg_days']:.1f} | {s['max_losing_streak']} |"
                if s.get("payoff") is not None else
                f"| {name} | {s['closed']} | {_pct(s['win_rate'])} | {_pct(s['mean'])} | {_pct(s['median'])} | — | "
                f"{s['avg_days']:.1f} | {s['max_losing_streak']} |")

    p = result["period"]
    c = result["costs"]
    fee = (f"佣金 {c['commission_rate']:.3%}（最低 {c['min_commission']:.0f} 元，按每笔 {c['position_value']:.0f} 元计）"
           if c.get("position_value") else f"佣金 {c['commission_rate']:.3%}（按比例，不计最低 5 元）")
    lines = [f"# 波段规则回测（{p['start']}–{p['end']}，样本外自 {p['oos_start']}）", "",
             f"生成时间 {result['generated_at']}；股票 {result['stocks']} 只；买点信号 {result['buy_signals']} 个。",
             f"费用：{fee}、印花税 {c['stamp_tax_rate']:.2%}、单边滑点 {c['slippage']:.1%}。", "",
             "## 每笔交易（每个买点都买，互不影响）", "",
             "| 区间 | 平仓笔数 | 胜率 | 平均每笔 | 中位数 | 盈亏比 | 平均持有天数 | 最长连亏 |",
             "|---|---|---|---|---|---|---|---|",
             block("全部", result["all"]), block("样本内", result["in_sample"]), block("样本外", result["out_of_sample"])]
    lines += [block(f"{y} 年信号", s) for y, s in result["by_year"].items()]
    b = result["benchmark"]
    lines += ["", "## 放进一个账户", ""]
    for key, label in (("all", "全部区间"), ("out_of_sample", "样本外")):
        a = result.get("account", {}).get(key, {})
        if "return_median" not in a:
            lines.append(f"- {label}：没有可用交易")
            continue
        bench = b.get(key if key == "all" else "out_of_sample", {})
        lines.append(f"- {label}（{a['start']}–{a['end']}，本金 {a['capital']:.0f} 元，最多同时 {a['slots']} 只，"
                     f"同一天信号太多时随机挑、重复 {a['runs']} 次）：总收益中位数 {_pct(a['return_median'])}"
                     f"（{_pct(a['return_min'])} 到 {_pct(a['return_max'])}），年化 {_pct(a['annual_median'])}，"
                     f"最大回撤中位数 {_pct(a['max_drawdown_median'])}（最差 {_pct(a['max_drawdown_worst'])}），"
                     f"成交 {a['trades_median']:.0f} 笔，平均仓位 {_pct(a['exposure_median'])}；"
                     f"沪深 300 同期 {_pct(bench.get('return'))}（最大回撤 {_pct(bench.get('max_drawdown'))}）")
    lines += ["", "沪深 300 同期：样本内 " + _pct(b["in_sample"].get("return")) + "（最大回撤 "
              + _pct(b["in_sample"].get("max_drawdown")) + "），样本外 " + _pct(b["out_of_sample"].get("return"))
              + "（最大回撤 " + _pct(b["out_of_sample"].get("max_drawdown")) + "）。", "",
              "离场与放弃原因：" + "；".join(f"{k} {v}" for k, v in sorted(result["reasons"].items(), key=lambda kv: -kv[1]))]
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="波段规则全市场回测")
    parser.add_argument("--start", default="20240401")
    parser.add_argument("--end", default="20261127")
    parser.add_argument("--oos-start", default="20250701")
    parser.add_argument("--position-value", type=float, default=2000.0)
    parser.add_argument("--db")
    args = parser.parse_args(argv)
    root = get_settings().db_path.parent
    store = ResearchStore(Path(args.db) if args.db else default_path(root))
    result = backtest(store, start=args.start, end=args.end, oos_start=args.oos_start,
                      costs=Costs(position_value=args.position_value or None))
    out = root / "research" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"band-{stamp}.json").write_text(json.dumps(result, ensure_ascii=False, default=float), encoding="utf-8")
    (out / f"band-{stamp}.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
    print(f"[band] 报告：{out / f'band-{stamp}.md'}")


if __name__ == "__main__":
    main()
