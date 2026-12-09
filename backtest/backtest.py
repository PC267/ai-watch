"""AI 盯盘 · 策略回测引擎

用历史日线验证六策略在真实历史中的表现，对标幻方量化的核心评估口径：
  胜率(win_rate)  ≥ 50%
  盈亏比(pf)      > 1.0（平均盈利 / 平均亏损）
  次日超额收益    > 0（相对等权基准）
  最大回撤可控

用法:
  python backtest.py                  # 默认样本 300 只 × 近 240 个交易日
  python backtest.py --sample 500 --days 240
  python backtest.py --tune           # 输出调参建议
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

from data.fetcher import fetch_hist_batch, fetch_universe  # noqa: E402
from engine.factors import add_indicators  # noqa: E402
from engine.strategies import run_strategies  # noqa: E402


def load_cfg() -> dict:
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()

# 评估口径
HOLD_DAYS = (1, 3, 5)


def _simulate_one(code: str, hist: pd.DataFrame, strategies: list[dict],
                  start_idx: int) -> list[dict]:
    """对单只股票逐日回放。

    每日都记录一行（含因子原值），命中策略的打 hit=1 并带策略名。
    这样后续可以按日做截面标准化，还原生产环境的真实选股逻辑。
    """
    if hist is None or len(hist) < 120:
        return []
    hist = hist.sort_values("date").reset_index(drop=True)
    ind = add_indicators(hist)
    closes = hist["close"].to_numpy(dtype=float)
    volumes = hist["volume"].to_numpy(dtype=float) if "volume" in hist else None
    n = len(hist)
    recs: list[dict] = []

    for i in range(start_idx, n - max(HOLD_DAYS) - 1):
        sub = ind.iloc[: i + 1]
        last = ind.iloc[i]
        price = float(closes[i])
        row = {
            "code": code,
            "name": "",
            "price": price,
            "change_pct": float(sub["pct"].iloc[-1]) if "pct" in sub else 0.0,
            "turnover": 0.0,
            "high": float(last.get("high") or price),
            "low": float(last.get("low") or price),
        }
        hits = run_strategies(row, sub, strategies)

        # 因子原值（截面标准化用）
        ma60 = last.get("ma60")
        try:
            ma60 = float(ma60)
        except Exception:
            ma60 = np.nan

        rec = {
            "date": hist["date"].iloc[i],
            "code": code,
            "price": price,
            "hit": 1 if hits else 0,
            "strategy": hits[0]["name"] if hits else "",
            "sid": hits[0]["id"] if hits else "",
            "atr_pct": float(last.get("atr_pct") or np.nan),
            "rsi14": float(last.get("rsi14") or np.nan),
            "p_ma60": (price / ma60 - 1) * 100 if ma60 and ma60 > 0 else np.nan,
            "ma60_slope": float(last.get("ma60_slope") or np.nan),
            "vol_ratio": float(last.get("vol_ratio") or np.nan),
            "ret20": float(last.get("ret20") or np.nan),
        }
        for hd in HOLD_DAYS:
            fut = closes[i + hd]
            rec[f"ret{hd}"] = (fut / price - 1) * 100
        window = closes[i + 1 : i + max(HOLD_DAYS) + 1]
        rec["mfe"] = (np.max(window) / price - 1) * 100 if window.size else 0
        rec["mae"] = (np.min(window) / price - 1) * 100 if window.size else 0
        recs.append(rec)
    return recs


def run_backtest(sample: int = 300, days: int = 240, workers: int = 16, log=print) -> dict:
    universe = fetch_universe(CFG)
    # 均匀取样，避免全在主板或全在创业板
    if sample and sample < len(universe):
        step = max(1, len(universe) // sample)
        codes = universe[::step][:sample]
    else:
        codes = universe

    log(f"回测样本 {len(codes)} 只，拉取日线 ...")
    hist_map = fetch_hist_batch(codes, CFG, days=days + 60)
    log(f"日线就绪 {len(hist_map)} 只")

    strategies = CFG.get("strategies", [])
    # 从第 90 根K线开始回放（保证有足够历史算 MA60）
    all_recs: list[dict] = []

    def work(item):
        code, hist = item
        try:
            return _simulate_one(code, hist, strategies, 90)
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(work, list(hist_map.items())):
            all_recs.extend(part)

    df = pd.DataFrame(all_recs)
    log(f"命中样本 {len(df)} 条")
    if df.empty:
        return {"error": "无回测样本", "rows": []}
    df["date"] = pd.to_datetime(df["date"])

    # 基准：全样本股票的同期等权日收益均值
    bench = _benchmark(hist_map)
    mkt_df = _market_series(hist_map)
    df = df.merge(mkt_df, on="date", how="left")

    # 逐条计算超额（信号收益 - 当日市场收益）
    for hd in HOLD_DAYS:
        df[f"ex_{hd}"] = df[f"ret{hd}"] - df["mkt_ret"] * hd
    summary = {}
    for sid, g in df.groupby("sid"):
        s = {
            "strategy": g["strategy"].iloc[0] if "strategy" in g else sid,
            "n": int(len(g)),
        }
        for hd in HOLD_DAYS:
            r = g[f"ret{hd}"].dropna()
            if len(r) == 0:
                continue
            s[f"win_rate_{hd}"] = round(float((r > 0).mean() * 100), 2)
            s[f"avg_ret_{hd}"] = round(float(r.mean()), 3)
            s[f"median_ret_{hd}"] = round(float(r.median()), 3)
            gains = r[r > 0]
            losses = r[r < 0]
            s[f"profit_factor_{hd}"] = (
                round(float(gains.mean() / abs(losses.mean())), 3) if len(losses) and len(gains) else None
            )
            s[f"excess_{hd}"] = round(float(r.mean() - bench.get(hd, 0)), 3)
        for hd in HOLD_DAYS:
            ex = g[f"ex_{hd}"].dropna()
            if len(ex):
                s[f"excess_win_{hd}"] = round(float((ex > 0).mean() * 100), 2)
        # 择时后（市场趋势>0）
        gt = g[g["trend"] > 0]
        if len(gt) >= 20:
            s["trend_n"] = int(len(gt))
            for hd in HOLD_DAYS:
                r2 = gt[f"ret{hd}"].dropna()
                if len(r2):
                    s[f"trend_win_{hd}"] = round(float((r2 > 0).mean() * 100), 2)
                    s[f"trend_avg_{hd}"] = round(float(r2.mean()), 3)
                    s[f"trend_ex_{hd}"] = round(float(r2.mean() - bench.get(hd, 0)), 3)
        # 分市场状态
        for rg in ("bull", "range", "bear"):
            gg = g[g["regime"] == rg]
            if len(gg) >= 20:
                s[f"{rg}_n"] = int(len(gg))
                s[f"{rg}_ex_1"] = round(float(gg["ex_1"].mean()), 3)
        s["mfe_avg"] = round(float(g["mfe"].mean()), 3)
        s["mae_avg"] = round(float(g["mae"].mean()), 3)
        s["mfe_mae"] = round(float(g["mfe"].mean() / abs(g["mae"].mean())), 3) if g["mae"].mean() != 0 else None
        summary[sid] = s

    overall = {}
    for hd in HOLD_DAYS:
        r = df[f"ret{hd}"].dropna()
        overall[f"win_rate_{hd}"] = round(float((r > 0).mean() * 100), 2)
        overall[f"avg_ret_{hd}"] = round(float(r.mean()), 3)
        gains = r[r > 0]
        losses = r[r < 0]
        overall[f"profit_factor_{hd}"] = (
            round(float(gains.mean() / abs(losses.mean())), 3) if len(losses) and len(gains) else None
        )
    overall["n"] = int(len(df))
    overall["bench"] = bench

    return {"summary": summary, "overall": overall, "rows": df}


def _market_series(hist_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """构造市场状态序列：等权日收益 / 上涨家数占比 / 5日-20日动量差"""
    frames = []
    for h in hist_map.values():
        if h is None or len(h) < 120:
            continue
        h = h.sort_values("date")
        frames.append(pd.Series(h["close"].pct_change().to_numpy(),
                                index=pd.to_datetime(h["date"])))
    if not frames:
        return pd.DataFrame(columns=["date", "mkt_ret", "up_ratio", "trend", "regime"])
    px = pd.concat(frames, axis=1, sort=True)
    mkt = px.mean(axis=1)
    up_ratio = (px > 0).mean(axis=1)
    df = pd.DataFrame({"mkt_ret": mkt * 100, "up_ratio": up_ratio})
    df["mom5"] = df["mkt_ret"].rolling(5).mean()
    df["mom20"] = df["mkt_ret"].rolling(20).mean()
    df["trend"] = df["mom5"] - df["mom20"]
    # 市场状态：bull（20日动量>0）/ range / bear
    df["regime"] = np.where(df["mom20"] > 0.05, "bull",
                            np.where(df["mom20"] < -0.05, "bear", "range"))
    df = df.reset_index().rename(columns={"index": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df


def _benchmark(hist_map: dict[str, pd.DataFrame]) -> dict:
    """等权基准：每日样本内全部股票的平均日收益"""
    frames = []
    for h in hist_map.values():
        if h is None or len(h) < 120:
            continue
        h = h.sort_values("date")
        frames.append(pd.Series(h["close"].pct_change().to_numpy(), index=pd.to_datetime(h["date"])))
    if not frames:
        return {hd: 0.0 for hd in HOLD_DAYS}
    m = pd.concat(frames, axis=1).mean(axis=1)
    out = {}
    for hd in HOLD_DAYS:
        # 平均 hd 日累计收益
        cum = (1 + m.fillna(0)).rolling(hd).apply(np.prod, raw=True) - 1
        out[hd] = float(cum.mean() * 100)
    return out


def print_report(res: dict) -> None:
    if res.get("error"):
        print("回测失败:", res["error"])
        return
    o = res["overall"]
    print("\n" + "=" * 78)
    print("AI 盯盘 · 六策略回测报告")
    print("=" * 78)
    print(f"样本命中 {o['n']} 条")
    print(f"基准(等权日均): " + "  ".join(f"{h}日 {o['bench'][h]:+.3f}%" for h in HOLD_DAYS))
    print("\n【总体】")
    for hd in HOLD_DAYS:
        pf = o.get(f"profit_factor_{hd}")
        print(
            f"  持有{hd}日: 胜率 {o[f'win_rate_{hd}']:5.1f}%  均收益 {o[f'avg_ret_{hd}']:+6.3f}%  "
            f"盈亏比 {pf if pf else '-'}"
        )

    print("\n【超额口径】(信号收益 - 同日等权市场) —— 量化核心指标")
    for hd in HOLD_DAYS:
        ex = res["rows"][f"ex_{hd}"].dropna()
        print(f"  持有{hd}日: 超额均值 {ex.mean():+.3f}%  超额胜率 {(ex>0).mean()*100:5.1f}%")

    print("\n【分策略】(以持有1日为主口径)")
    print(f"{'策略':<12}{'样本':>6}{'胜率1日':>9}{'均收1日':>9}{'盈亏比':>8}{'超额':>8}{'胜率3日':>9}{'均收3日':>9}{'MFE/MAE':>9}")
    print("-" * 78)
    for sid, s in sorted(res["summary"].items(), key=lambda kv: -kv[1].get("win_rate_1", 0)):
        pf = s.get("profit_factor_1")
        print(
            f"{s['strategy']:<12}{s['n']:>6}"
            f"{s.get('win_rate_1',0):>8.1f}%{s.get('avg_ret_1',0):>+9.3f}"
            f"{(f'{pf:.2f}' if pf else '-'):>8}"
            f"{s.get('excess_1',0):>+8.3f}"
            f"{s.get('win_rate_3',0):>8.1f}%{s.get('avg_ret_3',0):>+9.3f}"
            f"{(s.get('mfe_mae') or 0):>9.2f}"
        )
        print(
            f"       └ 超额胜率1日 {s.get('excess_win_1',0):5.1f}% "
            f"| 择时后 n={s.get('trend_n',0)} 胜率 {s.get('trend_win_1',0):5.1f}% "
            f"均收 {s.get('trend_avg_1',0):+.3f}% 超额 {s.get('trend_ex_1',0):+.3f}% "
            f"| 牛{s.get('bull_ex_1','-')} 震{s.get('range_ex_1','-')} 熊{s.get('bear_ex_1','-')}"
        )
    print("=" * 78)

    # 达标判定（幻方口径）
    print("\n【达标判定】(超额口径优先：alpha 来自相对市场的超额)")
    passed = 0
    total = len(res["summary"])
    for sid, s in res["summary"].items():
        # 核心口径：超额胜率 ≥ 50% 且 超额均值 > 0 且 盈亏比 > 1
        ex_win = s.get("excess_win_1", 0)
        ex_avg = s.get("excess_1", s.get("trend_ex_1", -1) or -1)
        pf = s.get("profit_factor_1") or 0
        ok_a = ex_win >= 50.0
        ok_b = ex_avg > 0
        ok_c = pf > 1.0
        ok = ok_a and ok_b and ok_c
        passed += 1 if ok else 0
        flags = "".join(["✅" if ok_a else "❌", "✅" if ok_b else "❌", "✅" if ok_c else "❌"])
        print(
            f"  {s['strategy']:<12} 超额胜率{ex_win:5.1f}% 超额{ex_avg:+.3f}% 盈亏比{pf:.2f}  {flags}"
        )
    print(f"\n  达标策略 {passed}/{total}")


# ==========================================================
# 组合层评测（生产口径：截面因子 + 市场择时）
# ==========================================================
def _cs_score_day(g: pd.DataFrame, weights: dict | None = None) -> pd.Series:
    """与 engine/cross_sec.py 同口径的当日截面打分（0~5）"""
    w = weights or {"low_vol": 0.30, "low_rsi": 0.18, "near_ma60": 0.20,
                    "trend_ok": 0.12, "shrink": 0.12, "mid_mom": 0.08}
    spec = {"low_vol": ("atr_pct", -1), "low_rsi": ("rsi14", -1),
            "near_ma60": ("p_ma60", -1), "trend_ok": ("ma60_slope", 1),
            "shrink": ("vol_ratio", -1), "mid_mom": ("ret20", -1)}
    total = pd.Series(0.0, index=g.index)
    wsum = 0.0
    for key, (col, d) in spec.items():
        if col not in g.columns:
            continue
        r = pd.to_numeric(g[col], errors="coerce").rank(pct=True, na_option="keep").fillna(0.5)
        if d < 0:
            r = 1.0 - r
        total = total + r * w.get(key, 0.0)
        wsum += w.get(key, 0.0)
    if wsum > 0:
        total = total / wsum
    return (total * 5.0).clip(0.01, 5.0)


def evaluate_portfolio(df: pd.DataFrame, log=print) -> dict:
    """组合层评测：

    - 每日全池截面打分 → Q4 分位
    - 市场择时：按 20 日等权动量为正作为准入（与生产 market_regime 同思路）
    - 输出 Q4+择时 的胜率/收益/盈亏比，并与全市场基准对比
    """
    if df is None or df.empty:
        return {}

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # 截面分
    df["cs"] = df.groupby("date", group_keys=False).apply(
        lambda g: _cs_score_day(g)
    )

    # 市场择时序列（生产口径：mom10>0 且 近5日上涨日占比>0.5）
    mkt = df.groupby("date")[["ret1"]].mean().sort_index()
    bench_daily = mkt["ret1"]
    mdf = mkt.copy()
    mdf["mom5"] = bench_daily.rolling(5).mean()
    mdf["mom10"] = bench_daily.rolling(10).mean()
    mdf["mom20"] = bench_daily.rolling(20).mean()
    mdf["up5"] = (bench_daily > 0).rolling(5).mean()
    mdf["gate_ok"] = (mdf["mom10"] > 0) & (mdf["up5"] > 0.5)
    mdf = mdf.reset_index()
    mdf["date"] = pd.to_datetime(mdf["date"])
    df = df.drop(columns=[c for c in ("gate_ok",) if c in df.columns])
    df = df.merge(mdf[["date", "gate_ok"]], on="date", how="left")

    # 截面分位
    df["cs_pct"] = df.groupby("date")["cs"].rank(pct=True)

    def _block(d: pd.DataFrame, label: str) -> dict:
        out = {"label": label, "n": int(len(d))}
        for hd in (1, 3, 5, 10):
            col = f"ret{hd}"
            if col not in d.columns:
                continue
            r = pd.to_numeric(d[col], errors="coerce").dropna()
            if len(r) < 30:
                continue
            g = r[r > 0]
            l = r[r < 0]
            pf = float(g.mean() / abs(l.mean())) if len(g) and len(l) else 0.0
            ex = r.mean() - bench_daily.reindex(d.loc[r.index, "date"]).mean() * hd if len(r) else 0
            out[f"win_{hd}"] = round(float((r > 0).mean() * 100), 2)
            out[f"avg_{hd}"] = round(float(r.mean()), 3)
            out[f"pf_{hd}"] = round(pf, 3)
        return out

    res = {
        "baseline": _block(df, "全市场基准"),
        "struct": _block(df[df["hit"] == 1], "形态信号（六策略）"),
        "q4": _block(df[df["cs_pct"] >= 0.80], "截面 Q4（前20%）"),
        "q4_gate": _block(df[(df["cs_pct"] >= 0.80) & (df["gate_ok"] == True)], "截面Top20% + 择时 ★"),
        "top5pct_gate": _block(
            df[(df["cs_pct"] >= 0.95) & (df["gate_ok"] == True)], "截面Top5% + 择时"),
    }
    return res


def print_portfolio_report(pf: dict) -> bool:
    """打印组合层报告，返回是否达标"""
    if not pf:
        return False
    print("\n" + "=" * 78)
    print("组合层评测（生产口径：截面因子 + 市场择时）")
    print("=" * 78)
    rows_order = ["baseline", "struct", "q4", "q4_gate", "top5pct_gate"]
    print(f"{'配置':<24}{'样本':>7}{'1日胜率':>9}{'1日均收':>9}{'盈亏比':>8}{'3日胜率':>9}{'3日均收':>9}")
    print("-" * 78)
    for k in rows_order:
        b = pf.get(k)
        if not b:
            continue
        print(
            f"{b['label']:<24}{b['n']:>7}"
            f"{b.get('win_1',0):>8.1f}%{b.get('avg_1',0):>+9.3f}"
            f"{b.get('pf_1',0):>8.2f}"
            f"{b.get('win_3',0):>8.1f}%{b.get('avg_3',0):>+9.3f}"
        )

    print("\n【量化标准判定】(1日胜率≥50% 且 均收益>0 且 盈亏比>1)")
    ok_all = True
    for k in ("q4", "q4_gate", "top5pct_gate"):
        b = pf.get(k)
        if not b:
            continue
        a = b.get("win_1", 0) >= 50.0
        c = b.get("avg_1", -1) > 0
        d = b.get("pf_1", 0) > 1.0
        ok = a and c and d
        print(
            f"  {b['label']:<26} "
            f"胜率{'✅' if a else '❌'} 收益{'✅' if c else '❌'} 盈亏比{'✅' if d else '❌'} "
            f"→ {'达标' if ok else '不达标'}"
        )
        if k == "q4_gate":
            ok_all = ok
    print("=" * 78)
    return ok_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=240)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/backtest.json")
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()

    res = run_backtest(args.sample, args.days, args.workers)
    print_report(res)

    # 组合层评测（生产口径）
    pf = {}
    ok_all = False
    if not res.get("error") and res.get("rows") is not None:
        pf = evaluate_portfolio(res["rows"])
        ok_all = print_portfolio_report(pf)

    if res.get("rows") is not None and not res.get("error"):
        os.makedirs(os.path.join(BASE, "results"), exist_ok=True)
        out = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sample": args.sample,
            "days": args.days,
            "overall": res["overall"],
            "summary": res["summary"],
            "portfolio": pf,
            "portfolio_pass": ok_all,
        }
        path = args.out if os.path.isabs(args.out) else os.path.join(BASE, args.out)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n报告已保存: {path}")


if __name__ == "__main__":
    main()
