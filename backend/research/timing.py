"""V1.3 step 4: does deciding the total position from the market (择时) help?

    python -m backend.research.timing

Rules tested (all fixed in advance, nothing is tuned on the results):

* ``tool_exposure``  the tool's own 市场参考仓位: the daily market score of
                     ``backend.market.engine`` (breadth, limit-up/down, broken
                     boards, success rate, yesterday's limit-ups, board height,
                     index move) mapped by ``classify_market`` to 0-100%.
* ``tool_cap``       the account's cap from that state (``RiskProfile``
                     defaults: strong / range 50%, weak 20%).
* ``ma20`` / ``ma60`` 100% when the traded index closes above its 20 / 60-day
                     moving average, else 0.
* ``breadth10``      100% when the 10-day average share of rising stocks is
                     above 50%, else 0.
* ``combo``          the average of the three rules above (0, 1/3, 2/3, 1).

Each is compared with holding 100% and 50% all the time and, most
importantly, with **holding its own average position all the time**: a rule
that sits at 40% on average only helps if it beats a flat 40%.

Execution is what the user can actually do: the position is decided after a
close and changed at the next open; the night in between is held at the old
position. Every change costs 0.1% of the amount traded (ETF commission plus
slippage, no stamp tax). Cash earns nothing.

Market features come from the research history (all A-shares stored). ``proxy_check`` measures how far a
Shenzhen-only market score is from the full-market one on the months where
the live full-market history exists.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.data.config import get_settings
from backend.market.engine import MarketEngine, classify_market
from backend.personal.risk_profile import DEFAULT_REGIME_BY_STATE, RiskProfile
from backend.research.store import default_path

SCORE_INDEXES = ("000300.SH", "000905.SH", "399006.SZ")   # MarketEngine's default index_codes
TRADED = {"000300.SH": "沪深300", "000852.SH": "中证1000"}
COST = 0.001
RULES = {
    "full": "一直满仓",
    "half": "一直半仓",
    "tool_exposure": "工具的市场参考仓位（每日打分）",
    "tool_cap": "工具的账户仓位上限（强/震荡 50%，弱 20%）",
    "ma20": "指数在 20 日线上满仓，否则空仓",
    "ma60": "指数在 60 日线上满仓，否则空仓",
    "breadth10": "10 日平均上涨比例 > 50% 满仓，否则空仓",
    "combo": "上面三条的平均",
}


# ----------------------------------------------------------------------------- features

def _limit_rate(code: str, is_st: Any) -> float:
    symbol = code.split(".")[0]
    if code.endswith(".BJ"):
        return 0.30
    if symbol.startswith(("30", "68")):
        return 0.20
    return 0.05 if bool(is_st) else 0.10


def _round_price(x: pd.Series) -> pd.Series:
    return np.floor(x * 100 + 0.5 + 1e-9) / 100


def market_features(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per day from stock bars (ts_code, trade_date, close, high, pre_close, is_st).

    Same quantities as ``MarketEngine.calculate``: limit prices are derived
    from the previous close by board (ST 5%, ChiNext/STAR 20%, BJ 30%, else
    10%); a day that moved further than its limit (new listings) is not
    counted as a limit day.
    """
    f = bars.dropna(subset=["close", "pre_close"]).copy()
    f = f[f["pre_close"] > 0].sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    rate = np.array([_limit_rate(c, s) for c, s in zip(f["ts_code"], f["is_st"])])
    pct = f["close"] / f["pre_close"] - 1
    normal = pct.abs() <= rate + 0.005
    up = _round_price(f["pre_close"] * (1 + rate))
    down = _round_price(f["pre_close"] * (1 - rate))
    f["pct"] = pct * 100
    f["lu"] = normal & (f["close"] >= up - 1e-6)
    f["ld"] = normal & (f["close"] <= down + 1e-6)
    f["broken"] = normal & (f["high"] >= up - 1e-6) & ~f["lu"]
    # Consecutive limit-up streak per stock (rows are consecutive trading days of that stock).
    new_run = (~f["lu"]) | (f["ts_code"] != f["ts_code"].shift())
    run_id = new_run.cumsum()
    f["streak"] = np.where(f["lu"], f.groupby(run_id)["lu"].cumsum(), 0)
    f["prev_lu"] = f.groupby("ts_code")["lu"].shift(fill_value=False).astype(bool)

    g = f.groupby("trade_date")
    out = pd.DataFrame({
        "total": g.size(), "advance": g["pct"].apply(lambda s: int((s > 0).sum())),
        "decline": g["pct"].apply(lambda s: int((s < 0).sum())),
        "limit_up": g["lu"].sum().astype(int), "limit_down": g["ld"].sum().astype(int),
        "broken": g["broken"].sum().astype(int), "max_consecutive": g["streak"].max().astype(int),
    })
    out["breadth"] = out["advance"] / out["total"]
    attempted = out["limit_up"] + out["broken"]
    out["success_rate"] = (out["limit_up"] / attempted).where(attempted > 0)
    out["yesterday_perf"] = f[f["prev_lu"]].groupby("trade_date")["pct"].mean()
    out.index.name = "trade_date"
    return out


def index_frame(conn: sqlite3.Connection, codes, start: Optional[str] = None) -> dict[str, pd.DataFrame]:
    sql = (f"SELECT ts_code, trade_date, open, close FROM bars WHERE ts_code IN ({','.join('?' * len(codes))})"
           + (" AND trade_date >= ?" if start else "") + " ORDER BY trade_date")
    rows = pd.read_sql_query(sql, conn, params=list(codes) + ([start] if start else []))
    return {c: g.set_index("trade_date")[["open", "close"]] for c, g in rows.groupby("ts_code")}


def tool_states(features: pd.DataFrame, index_pct: pd.Series) -> pd.DataFrame:
    """The live engine's score, state and exposures for each day of ``features``."""
    engine = MarketEngine.__new__(MarketEngine)   # _score only reads its arguments
    caps = RiskProfile().exposure_caps
    rows = []
    for day, r in features.iterrows():
        ip = index_pct.get(day)
        score, _ = engine._score(
            breadth=r["breadth"], limit_up=int(r["limit_up"]), limit_down=int(r["limit_down"]),
            broken=int(r["broken"]), success_rate=None if pd.isna(r["success_rate"]) else float(r["success_rate"]),
            yesterday_perf=None if pd.isna(r["yesterday_perf"]) else float(r["yesterday_perf"]),
            max_consecutive=int(r["max_consecutive"]) or None,
            index_pct=None if ip is None or pd.isna(ip) else float(ip), total=int(r["total"]))
        state, _, exposure = classify_market(score)
        rows.append({"trade_date": day, "score": score, "state": state, "tool_exposure": exposure,
                     "tool_cap": caps[DEFAULT_REGIME_BY_STATE[state]]})
    return pd.DataFrame(rows).set_index("trade_date")


def index_pct(indexes: dict[str, pd.DataFrame]) -> pd.Series:
    pcts = [indexes[c]["close"].pct_change() * 100 for c in SCORE_INDEXES if c in indexes]
    return pd.concat(pcts, axis=1).mean(axis=1) if pcts else pd.Series(dtype=float)


# ----------------------------------------------------------------------------- rules and simulation

def exposures(traded: pd.DataFrame, features: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    """Position decided at each close, per rule (0..1)."""
    close = traded["close"]
    days = traded.index
    out = pd.DataFrame(index=days)
    out["full"], out["half"] = 1.0, 0.5
    out["tool_exposure"] = states["tool_exposure"].reindex(days)
    out["tool_cap"] = states["tool_cap"].reindex(days)
    for n in (20, 60):
        ma = close.rolling(n).mean()
        out[f"ma{n}"] = np.where(ma.isna(), np.nan, (close > ma).astype(float))
    out["breadth10"] = breadth_rule(features, days, 10, 0.5)
    out["combo"] = out[["ma20", "ma60", "breadth10"]].mean(axis=1, skipna=False)
    return out


def breadth_rule(features: pd.DataFrame, days: pd.Index, window: int, threshold: float) -> pd.Series:
    avg = features["breadth"].reindex(days).rolling(window).mean()
    return pd.Series(np.where(avg.isna(), np.nan, (avg > threshold).astype(float)), index=days)


def robustness(traded: pd.DataFrame, features: pd.DataFrame, *, start: str, split: str, end: str,
               windows=(5, 10, 20), thresholds=(0.45, 0.5, 0.55)) -> list[dict[str, Any]]:
    """The breadth rule's neighbours: does the result depend on the exact 10 days / 50%?"""
    rows = []
    for w in windows:
        for th in thresholds:
            rule = pd.DataFrame({"r": breadth_rule(features, traded.index, w, th)})
            res = evaluate(traded, rule, start=start, split=split, end=end)
            rows.append({"window": w, "threshold": th,
                         **{f"{k}_{p}": res[p]["r"][k] for p in ("全部", "样本外") if p in res
                            for k in ("return", "max_drawdown", "avg_exposure", "flat_return", "flat_max_drawdown")}})
    return rows


def ma_robustness(traded: pd.DataFrame, *, start: str, split: str, end: str,
                  windows=(20, 30, 40, 50, 60, 80, 100, 120)) -> list[dict[str, Any]]:
    """The moving-average rule's neighbours: is 60 days special, or does any nearby length work?"""
    close = traded["close"]
    rows = []
    for n in windows:
        ma = close.rolling(n).mean()
        rule = pd.DataFrame({"r": np.where(ma.isna(), np.nan, (close > ma).astype(float))}, index=traded.index)
        res = evaluate(traded, rule, start=start, split=split, end=end)
        rows.append({"window": n, **{f"{k}_{p}": res[p]["r"][k] for p in ("全部", "样本外") if p in res
                                     for k in ("return", "max_drawdown", "avg_exposure", "flat_return",
                                               "flat_max_drawdown", "switches")}})
    return rows


def simulate(traded: pd.DataFrame, exposure: pd.Series, *, cost: float = COST) -> pd.Series:
    """Account value (start 1) when ``exposure`` decided at close t is traded at open t+1."""
    o, c = traded["open"].to_numpy(float), traded["close"].to_numpy(float)
    e = exposure.reindex(traded.index).to_numpy(float)
    value = np.ones(len(c))
    held = e[0] if not np.isnan(e[0]) else 0.0         # position held through day 1
    for t in range(1, len(c)):
        v = value[t - 1] * (1 + held * (o[t] / c[t - 1] - 1))      # overnight at the old position
        target = e[t - 1] if not np.isnan(e[t - 1]) else held
        v *= 1 - cost * abs(target - held)
        held = target
        value[t] = v * (1 + held * (c[t] / o[t] - 1))
    return pd.Series(value, index=traded.index)


def _stats(path: pd.Series, exposure: pd.Series) -> dict[str, Any]:
    total = float(path.iloc[-1] / path.iloc[0] - 1)
    years = max(len(path) - 1, 1) / 252
    peak = path.cummax()
    daily = path.pct_change().dropna()
    e = exposure.reindex(path.index)
    return {"return": total, "annual": float((1 + total) ** (1 / years) - 1),
            "max_drawdown": float((path / peak - 1).min()),
            "vol": float(daily.std() * np.sqrt(252)) if len(daily) > 1 else None,
            "avg_exposure": float(e.mean()), "switches": int((e.diff().fillna(0) != 0).sum())}


def evaluate(traded: pd.DataFrame, rules: pd.DataFrame, *, start: str, split: str, end: Optional[str] = None,
             cost: float = COST) -> dict[str, Any]:
    """Stats per rule and period, each with the same-average flat position next to it."""
    end = end or traded.index[-1]
    periods = {"全部": (start, end), "样本内": (start, min(split, end)), "样本外": (split, end)}
    out: dict[str, Any] = {}
    for label, (a, b) in periods.items():
        window = traded[(traded.index >= a) & (traded.index <= b)]
        if len(window) < 20:
            continue
        # Decisions made at the close before the window starts carry in.
        prev = traded.index[traded.index < a]
        block: dict[str, Any] = {"start": str(window.index[0]), "end": str(window.index[-1]), "days": len(window)}
        for rule in rules.columns:
            e = rules[rule]
            span = traded.loc[(prev[-1] if len(prev) else window.index[0]):b]
            path = simulate(span, e, cost=cost).loc[window.index[0]:]
            path = path / path.iloc[0]
            s = _stats(path, e.shift(1))          # the position actually held each day
            free = simulate(span, e, cost=0.0).loc[window.index[0]:]
            s["return_no_cost"] = float(free.iloc[-1] / free.iloc[0] - 1)
            flat = simulate(span, pd.Series(s["avg_exposure"], index=span.index), cost=cost).loc[window.index[0]:]
            flat = flat / flat.iloc[0]
            s["flat_return"] = float(flat.iloc[-1] - 1)
            s["flat_max_drawdown"] = float((flat / flat.cummax() - 1).min())
            block[rule] = s
        out[label] = block
    return out


# ----------------------------------------------------------------------------- data loading

def research_bars(conn: sqlite3.Connection, *, suffix: str = "") -> pd.DataFrame:
    """Stock bars with a previous close that respects ex-dividend days (from the qfq ratio)."""
    rows = pd.read_sql_query(
        "SELECT b.ts_code, b.trade_date, b.close, b.high, b.qfq_close, s.is_st FROM bars b "
        "JOIN sources src ON src.ts_code = b.ts_code AND src.kind = 'stock' "
        "LEFT JOIN status s ON s.ts_code = b.ts_code AND s.trade_date = b.trade_date "
        "WHERE b.ts_code LIKE ? ORDER BY b.ts_code, b.trade_date", conn, params=[f"%{suffix}"])
    step = rows["qfq_close"] / rows.groupby("ts_code")["qfq_close"].shift()
    rows["pre_close"] = rows["close"] / step
    # Codes filled from Tushare have no ST flags: fall back to the current name.
    names = dict(conn.execute("SELECT ts_code, name FROM sources").fetchall())
    by_name = rows["ts_code"].map(lambda c: "ST" in (names.get(c) or "").upper())
    rows["is_st"] = rows["is_st"].astype(object).where(rows["is_st"].notna(), by_name).astype(bool)
    return rows[_is_stock(rows["ts_code"])]


def live_bars(path: Path, names: dict[str, str]) -> pd.DataFrame:
    with sqlite3.connect(path) as conn:
        rows = pd.read_sql_query("SELECT ts_code, trade_date, close, high, pre_close FROM daily", conn)
    rows["is_st"] = rows["ts_code"].map(lambda c: "ST" in names.get(c, "").upper())
    return rows[_is_stock(rows["ts_code"])]


def _is_stock(codes: pd.Series) -> pd.Series:
    """A-share stocks only: SH 6xxxxx, SZ 0/3xxxxx except the 399 indexes, and BJ."""
    return (codes.str.match(r"^6\d{5}\.SH$") | (codes.str.match(r"^[03]\d{5}\.SZ$") & ~codes.str.startswith("399"))
            | codes.str.endswith(".BJ"))


def proxy_check(live: pd.DataFrame, ipct: pd.Series) -> dict[str, Any]:
    """Shenzhen-only score vs the full-market score on the same days."""
    full = tool_states(market_features(live), ipct)
    sz = tool_states(market_features(live[live["ts_code"].str.endswith(".SZ")]), ipct)
    both = full.join(sz, lsuffix="_full", rsuffix="_sz", how="inner")
    return {"days": int(len(both)), "start": str(both.index.min()), "end": str(both.index.max()),
            "state_agree": float((both["state_full"] == both["state_sz"]).mean()),
            "exposure_agree": float((both["tool_exposure_full"] == both["tool_exposure_sz"]).mean()),
            "cap_agree": float((both["tool_cap_full"] == both["tool_cap_sz"]).mean()),
            "score_corr": float(both["score_full"].corr(both["score_sz"])),
            "score_mean_diff": float((both["score_sz"] - both["score_full"]).mean())}


# ----------------------------------------------------------------------------- report

def _p(x: Any, digits: int = 1) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.{digits}f}%"


def markdown(result: dict[str, Any]) -> str:
    lines = [f"# 择时检验（{result['period']['start']}–{result['period']['end']}，样本外自 {result['period']['split']}）", "",
             f"生成时间 {result['generated_at']}。收盘后决定仓位、下一个开盘调整，每次调仓按成交额收 {COST:.1%}，空仓部分不计利息。"
             f"市场打分用 {result['stocks']:,} 只股票计算（{result['universe']}）。", "",
             "「同仓位固定持有」= 一直持有这条规则自己的平均仓位。择时只有在**收益更高或回撤更小**时才算有用。", ""]
    for code, name in TRADED.items():
        if code not in result["indexes"]:
            continue
        lines += [f"## 交易 {name}", ""]
        for period, block in result["indexes"][code].items():
            lines += [f"### {period}（{block['start']}–{block['end']}，{block['days']} 天）", "",
                      "| 规则 | 收益 | 不计费用 | 年化 | 最大回撤 | 平均仓位 | 调仓天数 | 同仓位固定持有：收益 / 回撤 |",
                      "|---|---|---|---|---|---|---|---|"]
            for rule, label in RULES.items():
                s = block[rule]
                lines.append(f"| {label} | {_p(s['return'])} | {_p(s['return_no_cost'])} | {_p(s['annual'])} | {_p(s['max_drawdown'])} | "
                             f"{s['avg_exposure'] * 100:.0f}% | {s['switches']} | "
                             f"{_p(s['flat_return'])} / {_p(s['flat_max_drawdown'])} |")
            lines.append("")
    for code, rows in (result.get("robustness") or {}).items():
        lines += [f"## 上涨比例规则换参数（交易 {TRADED[code]}）", "",
                  "不是挑参数，而是看结论会不会因为换成相邻的天数或门槛就消失。每格：规则收益 / 最大回撤，括号里是同仓位固定持有的收益 / 回撤。", "",
                  "| 天数 | 门槛 | 全部 | 样本外 |", "|---|---|---|---|"]
        for r in rows:
            cells = [f"{_p(r.get(f'return_{p}'))} / {_p(r.get(f'max_drawdown_{p}'))}"
                     f"（{_p(r.get(f'flat_return_{p}'))} / {_p(r.get(f'flat_max_drawdown_{p}'))}）" for p in ("全部", "样本外")]
            lines.append(f"| {r['window']} | {r['threshold']:.0%} | " + " | ".join(cells) + " |")
        lines.append("")
    for code, rows in (result.get("ma_robustness") or {}).items():
        lines += [f"## 均线规则换天数（交易 {TRADED[code]}）", "",
                  "指数收盘在 N 日线上满仓、否则空仓。每格：规则收益 / 最大回撤，括号里是同仓位固定持有的收益 / 回撤。", "",
                  "| 天数 | 全部 | 样本外 | 样本外调仓天数 |", "|---|---|---|---|"]
        for r in rows:
            cells = [f"{_p(r.get(f'return_{p}'))} / {_p(r.get(f'max_drawdown_{p}'))}"
                     f"（{_p(r.get(f'flat_return_{p}'))} / {_p(r.get(f'flat_max_drawdown_{p}'))}）" for p in ("全部", "样本外")]
            lines.append(f"| {r['window']} | " + " | ".join(cells) + f" | {r.get('switches_样本外', '—')} |")
        lines.append("")
    pc = result.get("proxy_check")
    if pc:
        lines += ["## 只用深市打分和全市场打分差多少", "",
                  f"用日常工具的全市场日线（{pc['start']}–{pc['end']}，{pc['days']} 天）分别算两次：市场状态一致 {pc['state_agree']:.0%}，"
                  f"参考仓位一致 {pc['exposure_agree']:.0%}，账户仓位上限一致 {pc['cap_agree']:.0%}；"
                  f"打分相关系数 {pc['score_corr']:.2f}，深市打分平均高 {pc['score_mean_diff']:+.1f} 分。", ""]
    dist = result.get("state_days")
    if dist:
        lines += ["## 工具打分的市场状态分布", "",
                  "、".join(f"{k} {v} 天" for k, v in dist.items()), ""]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="择时检验")
    parser.add_argument("--start", default="20240201")
    parser.add_argument("--split", default="20250701")
    parser.add_argument("--end", default="20261127")
    parser.add_argument("--db")
    args = parser.parse_args(argv)
    root = get_settings().db_path.parent
    db = Path(args.db) if args.db else default_path(root)
    with sqlite3.connect(db) as conn:
        bars = research_bars(conn)
        indexes = index_frame(conn, list(dict.fromkeys(SCORE_INDEXES + tuple(TRADED))))
        names = dict(conn.execute("SELECT ts_code, name FROM sources").fetchall())
    print(f"[timing] 股票 {bars['ts_code'].nunique():,} 只，{len(bars):,} 行")
    features = market_features(bars)
    ipct = index_pct(indexes)
    states = tool_states(features, ipct)
    result: dict[str, Any] = {"generated_at": datetime.now().isoformat(timespec="seconds"),
                              "period": {"start": args.start, "end": args.end, "split": args.split},
                              "stocks": int(bars["ts_code"].nunique()), "indexes": {},
                              "universe": "沪深全部" if (bars["ts_code"].str.endswith(".SH").sum() > len(bars) / 4) else "主要是深市"}
    in_range = states[(states.index >= args.start) & (states.index <= args.end)]
    result["state_days"] = {k: int(v) for k, v in in_range["state"].value_counts().items()}
    for code in TRADED:
        if code not in indexes:
            continue
        traded = indexes[code][indexes[code].index <= args.end]
        rules = exposures(traded, features, states)
        result["indexes"][code] = evaluate(traded, rules, start=args.start, split=args.split, end=args.end)
        result.setdefault("robustness", {})[code] = robustness(traded, features, start=args.start,
                                                               split=args.split, end=args.end)
        result.setdefault("ma_robustness", {})[code] = ma_robustness(traded, start=args.start,
                                                                     split=args.split, end=args.end)
    live = root / "history" / "market_history.db"
    if live.exists():
        result["proxy_check"] = proxy_check(live_bars(live, names), ipct)
    out = root / "research" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"timing-{stamp}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    states.to_csv(out / f"timing-{stamp}-states.csv")
    text = markdown(result)
    (out / f"timing-{stamp}.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[timing] 报告：{out / f'timing-{stamp}.md'}")


if __name__ == "__main__":
    main()
