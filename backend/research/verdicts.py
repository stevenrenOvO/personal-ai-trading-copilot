"""V1.3 step 7: a verdict for every method, from the latest step 2-5 reports.

    python -m backend.research.verdicts

The rules are the ones written in the plan before the results were known, applied
the same way to every method (nothing is judged by hand):

* **expected return**: out of sample, after costs, the average result is above 0;
* **beats its control**: better than what you would get without the method --
  the same day's other stocks for a stock pick, the same average position held
  all the time for a timing rule, the CSI 300 for the account;
* **drawdown**: the worst fall is not deeper than the control's;
* **enough cases**: at least 30 closed trades out of sample (for a timing rule:
  30 position changes); fewer is "不确定" whatever the numbers say;
* **stable**: where a rule has a parameter, at least 2/3 of the neighbouring
  settings must also beat the control out of sample, or the good result may be luck.

A method that fails "expected return" or "beats its control" is "无效"; one that
passes both but fails the drawdown, the stability check or a second index is
"不确定"; "有效" needs everything.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from backend.data.config import get_settings

MIN_CASES = 30
STABLE_SHARE = 2 / 3
EFFECTIVE, INEFFECTIVE, UNCERTAIN = "有效", "无效", "不确定"
TIMING_RULES = {
    "tool_exposure": ("工具的市场参考仓位（每日打分）", None),
    "tool_cap": ("工具的账户仓位上限", None),
    "ma20": ("指数在 20 日线上满仓", "ma"),
    "ma60": ("指数在 60 日线上满仓", "ma"),
    "breadth10": ("10 日平均上涨比例 > 50% 满仓", "breadth"),
    "combo": ("三条规则平均（20 日线、60 日线、上涨比例）", "none"),
}
INDEX_NAMES = {"000300.SH": "沪深300", "000852.SH": "中证1000"}


def latest(folder: Path, prefix: str, want=lambda r: True) -> Optional[tuple[Path, dict[str, Any]]]:
    for path in sorted(folder.glob(f"{prefix}-*.json"), reverse=True):
        if path.stem.count("-") != 2:          # skip side files such as short-...-trades
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if want(report):
            return path, report
    return None


def decide(checks: dict[str, Optional[bool]], *, cases: Optional[int]) -> str:
    """One verdict from named checks (None = does not apply)."""
    if cases is not None and cases < MIN_CASES:
        return UNCERTAIN
    if checks.get("expected") is False or checks.get("control") is False:
        return INEFFECTIVE
    if all(v is not False for v in checks.values()):
        return EFFECTIVE
    return UNCERTAIN


def combine(verdicts: list[str]) -> str:
    """A method checked on several indexes: effective only if effective on all."""
    if all(v == EFFECTIVE for v in verdicts):
        return EFFECTIVE
    if all(v == INEFFECTIVE for v in verdicts):
        return INEFFECTIVE
    return UNCERTAIN


def _row(method: str, step: int, verdict: str, checks: dict[str, Optional[bool]], evidence: str,
         cases: Optional[int], note: str = "") -> dict[str, Any]:
    return {"method": method, "step": step, "verdict": verdict, "checks": checks, "cases": cases,
            "evidence": evidence, "note": note}


def _pct(x: Optional[float], digits: int = 2) -> str:
    return "—" if x is None else f"{x * 100:+.{digits}f}%"


def band_verdicts(band: dict[str, Any], band_prop: Optional[dict[str, Any]], cond: dict[str, Any]) -> list[dict[str, Any]]:
    oos = band["out_of_sample"]
    pick = cond["buy_point_by_period"]["样本外"]
    checks = {"expected": oos["mean"] > 0, "control": pick["excess10"] > 0, "drawdown": None, "stable": None}
    prop = f"（按比例计费 {_pct(band_prop['out_of_sample']['mean'])}）" if band_prop else ""
    rows = [_row("波段买点（每个买点都按规则买卖）", 2, decide(checks, cases=oos["closed"]), checks,
                 f"样本外 {oos['closed']:,} 笔，平均每笔 {_pct(oos['mean'])}{prop}；买点 10 日超额 {_pct(pick['excess10'])}",
                 oos["closed"])]
    acc, bench = band["account"]["out_of_sample"], band["benchmark"]["out_of_sample"]
    checks = {"expected": acc["return_median"] > 0, "control": acc["return_median"] > bench["return"],
              "drawdown": acc["max_drawdown_median"] >= bench["max_drawdown"], "stable": None}
    rows.append(_row("波段规则放进小账户（最多 6 只）", 2, decide(checks, cases=int(acc["trades_median"])), checks,
                     f"样本外总收益中位数 {_pct(acc['return_median'], 1)}、回撤 {_pct(acc['max_drawdown_median'], 1)}；"
                     f"沪深 300 {_pct(bench['return'], 1)}、回撤 {_pct(bench['max_drawdown'], 1)}",
                     int(acc["trades_median"])))
    return rows


def _neighbours_beat(rows: list[dict[str, Any]]) -> Optional[float]:
    scored = [r for r in rows if r.get("return_样本外") is not None]
    if not scored:
        return None
    return sum(r["return_样本外"] > r["flat_return_样本外"] for r in scored) / len(scored)


def timing_verdicts(timing: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for rule, (label, family) in TIMING_RULES.items():
        per_index, evidence, cases, all_checks = [], [], [], {}
        for code, periods in timing["indexes"].items():
            s = periods["样本外"][rule]
            if family == "ma":
                share = _neighbours_beat(timing.get("ma_robustness", {}).get(code, []))
            elif family == "breadth":
                share = _neighbours_beat(timing.get("robustness", {}).get(code, []))
            elif family == "none":
                share = 0.0               # never checked: cannot be called stable
            else:
                share = None              # the tool's own rule: no parameter to vary
            checks = {"expected": s["return"] > 0, "control": s["return"] > s["flat_return"],
                      "drawdown": s["max_drawdown"] >= s["flat_max_drawdown"],
                      "stable": None if share is None else share >= STABLE_SHARE}
            per_index.append(decide(checks, cases=s["switches"]))
            cases.append(s["switches"])
            all_checks[code] = checks
            stab = "" if share is None else f"，相邻参数 {share:.0%} 胜出"
            evidence.append(f"{INDEX_NAMES.get(code, code)} {_pct(s['return'], 1)} / 回撤 {_pct(s['max_drawdown'], 1)}"
                            f"（固定持有 {_pct(s['flat_return'], 1)} / {_pct(s['flat_max_drawdown'], 1)}），"
                            f"调仓 {s['switches']} 次{stab}")
        rows.append(_row(f"择时：{label}", 4, combine(per_index), all_checks, "；".join(evidence), min(cases),
                         "两个指数：" + "、".join(per_index)))
    return rows


def short_verdicts(short: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for tier in ("A", "B", "C"):
        s = short["by_tier"][tier]
        checks = {"expected": s["mean1"] > 0, "control": s["excess1"] > 0, "drawdown": None, "stable": None}
        rows.append(_row(f"机会页 {tier} 级（次日开盘买，再下一个开盘卖）", 5, decide(checks, cases=s["filled"]), checks,
                         f"买到 {s['filled']:,} 笔，扣费后平均 {_pct(s['mean1'])}，比同日其他股票 {_pct(s['excess1'])}；"
                         f"持有 3 天 {_pct(s['mean3'])}、5 天 {_pct(s['mean5'])}",
                         s["filled"], "5 个月数据，和模型设计时间有重叠，不是严格的样本外"))
    return rows


def build(folder: Path) -> dict[str, Any]:
    band = latest(folder, "band", lambda r: r["costs"].get("position_value"))
    band_prop = latest(folder, "band", lambda r: not r["costs"].get("position_value"))
    cond, timing, short = latest(folder, "conditions"), latest(folder, "timing"), latest(folder, "short")
    missing = [n for n, r in (("band", band), ("conditions", cond), ("timing", timing), ("short", short)) if r is None]
    if missing:
        raise SystemExit(f"缺少报告：{', '.join(missing)}；请先运行第 2–5 步")
    rows = (band_verdicts(band[1], band_prop[1] if band_prop else None, cond[1]) + timing_verdicts(timing[1])
            + short_verdicts(short[1]))
    return {"generated_at": datetime.now().isoformat(timespec="seconds"),
            "rules": {"min_cases": MIN_CASES, "stable_share": STABLE_SHARE},
            "reports": {n: r[0].name for n, r in (("band", band), ("band_proportional", band_prop),
                                                  ("conditions", cond), ("timing", timing), ("short", short)) if r},
            "methods": rows}


def markdown(result: dict[str, Any]) -> str:
    mark = {True: "✓", False: "✗", None: "—"}
    lines = ["# V1.3 第 7 步：每套方法的结论", "",
             f"生成时间 {result['generated_at']}。依据：" + "、".join(result["reports"].values()) + "。", "",
             "| 方法 | 结论 | 期望为正 | 胜过对照 | 回撤 | 换参数稳定 | 依据（样本外） |", "|---|---|---|---|---|---|---|"]
    for m in result["methods"]:
        checks = m["checks"]
        if all(isinstance(v, dict) for v in checks.values()):      # per index: show "沪深300/中证1000"
            cell = lambda k: "/".join(mark[c[k]] for c in checks.values())  # noqa: E731
        else:
            cell = lambda k: mark[checks[k]]  # noqa: E731
        note = f"（{m['note']}）" if m["note"] else ""
        lines.append(f"| {m['method']} | **{m['verdict']}** | {cell('expected')} | {cell('control')} | {cell('drawdown')} | "
                     f"{cell('stable')} | {m['evidence']}{note} |")
    lines += ["", f"样本外不足 {result['rules']['min_cases']} 笔（择时：调仓不足 {result['rules']['min_cases']} 次）的一律判「不确定」。"]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="V1.3 每套方法的结论")
    parser.add_argument("--reports")
    args = parser.parse_args(argv)
    folder = Path(args.reports) if args.reports else get_settings().db_path.parent / "research" / "reports"
    result = build(folder)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (folder / f"verdicts-{stamp}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    text = markdown(result)
    (folder / f"verdicts-{stamp}.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[verdicts] 报告：{folder / f'verdicts-{stamp}.md'}")


if __name__ == "__main__":
    main()
