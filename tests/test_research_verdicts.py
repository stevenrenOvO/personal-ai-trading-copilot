"""V1.3 step 7: verdicts follow the plan's rules, the same way for every method."""

from __future__ import annotations

import json

from backend.research import verdicts as v


def test_decide_rules():
    ok = {"expected": True, "control": True, "drawdown": True, "stable": True}
    assert v.decide(ok, cases=100) == v.EFFECTIVE
    assert v.decide(ok, cases=29) == v.UNCERTAIN                       # too few cases, however good
    assert v.decide({**ok, "control": False}, cases=100) == v.INEFFECTIVE
    assert v.decide({**ok, "expected": False}, cases=100) == v.INEFFECTIVE
    assert v.decide({**ok, "drawdown": False}, cases=100) == v.UNCERTAIN
    assert v.decide({**ok, "stable": False}, cases=100) == v.UNCERTAIN
    assert v.decide({**ok, "drawdown": None, "stable": None}, cases=100) == v.EFFECTIVE
    assert v.combine([v.EFFECTIVE, v.EFFECTIVE]) == v.EFFECTIVE
    assert v.combine([v.EFFECTIVE, v.INEFFECTIVE]) == v.UNCERTAIN
    assert v.combine([v.INEFFECTIVE, v.INEFFECTIVE]) == v.INEFFECTIVE


def _timing_side(ret, flat, dd=-0.1, flat_dd=-0.2, switches=40):
    return {"return": ret, "flat_return": flat, "max_drawdown": dd, "flat_max_drawdown": flat_dd, "switches": switches}


def _write(folder, name, report):
    (folder / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


def test_build_reads_the_latest_reports(tmp_path):
    side = {"closed": 500, "mean": -0.003}
    account = {"return_median": -0.2, "max_drawdown_median": -0.4, "trades_median": 280}
    band = {"costs": {"position_value": 2000.0}, "out_of_sample": side,
            "account": {"out_of_sample": account},
            "benchmark": {"out_of_sample": {"return": 0.03, "max_drawdown": -0.23}}}
    _write(tmp_path, "band-20260101-000000", {**band, "out_of_sample": {"closed": 500, "mean": 0.5}})  # older: ignored
    _write(tmp_path, "band-20260102-000000", band)
    _write(tmp_path, "conditions-20260102-000000", {"buy_point_by_period": {"样本外": {"excess10": -0.001}}})
    good = {r: _timing_side(0.1, 0.02) for r in v.TIMING_RULES}
    good["tool_exposure"] = _timing_side(-0.1, 0.02, switches=280)
    good["ma60"] = _timing_side(0.1, 0.02, switches=20)                 # good, but too few changes
    neighbours = [{"return_样本外": 0.1, "flat_return_样本外": 0.0}] * 3
    _write(tmp_path, "timing-20260102-000000", {
        "indexes": {"000300.SH": {"样本外": good}, "000852.SH": {"样本外": good}},
        "ma_robustness": {"000300.SH": neighbours, "000852.SH": neighbours},
        "robustness": {"000300.SH": neighbours, "000852.SH": neighbours[:1] + [{"return_样本外": -0.1, "flat_return_样本外": 0.0}] * 2}})
    tier = {"filled": 100, "mean1": -0.01, "excess1": -0.005, "mean3": -0.02, "mean5": -0.03}
    _write(tmp_path, "short-20260102-000000", {"by_tier": {"A": {**tier, "mean1": 0.01, "excess1": 0.004}, "B": tier, "C": tier}})
    _write(tmp_path, "short-20260102-000000-trades", {})                # a side file, not a report

    result = v.build(tmp_path)
    got = {m["method"]: m["verdict"] for m in result["methods"]}
    assert result["reports"]["band"] == "band-20260102-000000.json"
    assert got["波段买点（每个买点都按规则买卖）"] == v.INEFFECTIVE
    assert got["波段规则放进小账户（最多 6 只）"] == v.INEFFECTIVE
    assert got["择时：工具的市场参考仓位（每日打分）"] == v.INEFFECTIVE
    assert got["择时：指数在 60 日线上满仓"] == v.UNCERTAIN                # 20 changes < 30
    assert got["择时：指数在 20 日线上满仓"] == v.EFFECTIVE
    assert got["择时：10 日平均上涨比例 > 50% 满仓"] == v.UNCERTAIN       # unstable on one index
    assert got["择时：三条规则平均（20 日线、60 日线、上涨比例）"] == v.UNCERTAIN  # never checked for stability
    assert got["择时：工具的账户仓位上限"] == v.EFFECTIVE                   # no parameter: stability n/a
    assert got["机会页 A 级（次日开盘买，再下一个开盘卖）"] == v.EFFECTIVE
    assert got["机会页 B 级（次日开盘买，再下一个开盘卖）"] == v.INEFFECTIVE
    text = v.markdown(result)
    assert "| 择时：指数在 60 日线上满仓 | **不确定** | ✓/✓ |" in text
