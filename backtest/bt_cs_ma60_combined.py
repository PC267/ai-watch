#!/usr/bin/env python3
"""截面優選 · MA60 区间剔除验证 + 全样本对齐IC（800只，11年）

两个任务（用户要求 1 和 2 都做）：
  A. 剔除 [-2,+2] 区间：比较「截面優選池」与「剔除中间带后的池」的收益/胜率
  B. 对齐口径 IC：生产声称截面優選 IC=+0.0495（在**全候选宇宙**上算 Rank IC，
     而非只在 top20% 池内）。这里在全宇宙(所有股票-日)上算 cs_score 与
     T+1/T+5 收益的截面 spearman 相关，并叠加 p_ma60 阈值看 IC 变化。

数据：跑一次 800 只全历史回放，缓存到 pickle，两个分析共用。
用法：python backtest/bt_cs_ma60_combined.py --workers 8 --max-stocks 800 [--cache PATH]
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

import yaml  # noqa: E402

from data.tdx_local import all_codes, read_code  # noqa: E402
from engine.factors import add_indicators  # noqa: E402
from engine.strategies import run_strategies  # noqa: E402

START_IDX = 120
CS_TOP_PCT = 0.80
REPLAY_CACHE = os.path.join(BASE, "results", "csma60_replay_800.pkl")


def _load_strategies() -> list[dict]:
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("strategies", [])


_STRATEGIES = _load_strategies()


def sim_one(code: str):
    try:
        h = read_code(code, "day")
    except Exception:
        return []
    if h is None or len(h) < START_IDX + 50:
        return []
    h = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    try:
        ind = add_indicators(h)
    except Exception:
        return []
    if ind is None or len(ind) < START_IDX + 2:
        return []
    closes = h["close"].to_numpy(dtype=float)
    dates = h["date"].to_numpy()
    n = len(h)
    recs = []
    for i in range(START_IDX, n - 1):
        last = ind.iloc[i]
        pc = float(closes[i])
        ma60 = last.get("ma60")
        try:
            ma60 = float(ma60)
        except Exception:
            ma60 = np.nan
        recs.append({
            "date": dates[i], "code": code,
            "atr_pct": last.get("atr_pct"),
            "rsi14": last.get("rsi14"),
            "p_ma60": (pc / ma60 - 1) * 100 if ma60 and ma60 > 0 else np.nan,
            "ma60_slope": last.get("ma60_slope"),
            "vol_ratio": last.get("vol_ratio"),
            "ret20": last.get("ret20"),
            "ret1": (closes[i + 1] / pc - 1) * 100 if i + 1 < n else np.nan,
            "ret5": (closes[min(i + 5, n - 1)] / pc - 1) * 100 if i + 5 < n else np.nan,
        })
    return recs


def build_replay(max_stocks: int, workers: int, cache: str) -> pd.DataFrame:
    if os.path.exists(cache):
        print(f"复用缓存 {cache}")
        return pd.read_pickle(cache)
    codes = [c for c in all_codes("day", stocks_only=True) if c[:2] in ("60", "00", "30")]
    if max_stocks:
        codes = codes[:max_stocks]
    print(f"股票池 {len(codes)} 只，并发 {workers}，区间 全历史")
    t0 = time.time()
    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        done = 0
        for part in ex.map(sim_one, codes):
            recs.extend(part)
            done += 1
            if done % 20 == 0:
                print(f"  回放 {done}/{len(codes)} 只 · {len(recs)} 条 · {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(recs)
    df["date"] = pd.to_datetime(df["date"])
    df.to_pickle(cache)
    print(f"回放完成：{len(df)} 条 · {len(df['date'].unique())} 日 · {time.time()-t0:.0f}s → 缓存 {cache}")
    return df


def cross_section_score_vec(df: pd.DataFrame) -> pd.DataFrame:
    """逐日截面：六因子加权 rank → cs_score(0~5)，与 cross_section_score 同口径"""
    FACTOR_WEIGHT = {
        "atr_pct": 0.30, "rsi14": 0.18, "p_ma60": 0.20,
        "ma60_slope": 0.12, "vol_ratio": 0.12, "ret20": 0.08,
    }
    NEG = ("atr_pct", "rsi14", "p_ma60", "vol_ratio", "ret20")
    out = df.copy()
    total = pd.Series(0.0, index=df.index)
    for col, w in FACTOR_WEIGHT.items():
        v = pd.to_numeric(df[col], errors="coerce")
        r = v.groupby(df["date"]).rank(pct=True, na_option="keep").fillna(0.5)
        if col in NEG:
            r = 1.0 - r
        total = total + r * w
    out["cs_score"] = total * 5.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-stocks", type=int, default=800)
    ap.add_argument("--cache", type=str, default=REPLAY_CACHE)
    args = ap.parse_args()

    df = build_replay(args.max_stocks, args.workers, args.cache)
    print("截面打分（全宇宙）...")
    df = cross_section_score_vec(df)

    # ============ 分析A：剔除 [-2,+2] 区间 ============
    df["cs_cut"] = df.groupby("date")["cs_score"].transform(
        lambda s: np.nanquantile(s, CS_TOP_PCT))
    pool = df[(df["cs_score"] >= df["cs_cut"])].copy()   # top20% 池（不区分 hit）
    print(f"\n============ 分析A：MA60 区间剔除（top20% 池 {len(pool)} 条）============")

    mid = pool[(pool["p_ma60"] > -2) & (pool["p_ma60"] < 2)]
    rest = pool[~((pool["p_ma60"] > -2) & (pool["p_ma60"] < 2))]
    print(f"{'分组':<16}{'信号数':>9}{'占池比':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
    print("-" * 60)
    for label, sub in (("全部 top20%", pool), ("剔除[-2,+2]", rest), ("剔除段[-2,+2]", mid)):
        r1 = sub["ret1"].mean(); r5 = sub["ret5"].mean(); w5 = (sub["ret5"] > 0).mean() * 100
        print(f"{label:<16}{len(sub):>9}{len(sub)/len(pool)*100:>7.1f}%{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

    # 分段
    print("\np_ma60 分段（top20% 池）:")
    for lo, hi in [(-999, -5), (-5, -2), (-2, 2), (2, 5), (5, 10), (10, 999)]:
        sub = pool[(pool["p_ma60"] > lo) & (pool["p_ma60"] <= hi)]
        if len(sub) < 50:
            continue
        r1 = sub["ret1"].mean(); r5 = sub["ret5"].mean(); w5 = (sub["ret5"] > 0).mean() * 100
        print(f"  {f'{lo} ~ {hi}':<14}{len(sub):>9}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

    # ============ 分析B：对齐口径全宇宙 IC ============
    print(f"\n============ 分析B：全宇宙 Rank IC（对齐生产口径）============")
    print("在全宇宙（所有股票-日）上，cs_score 与 T+1/T+5 收益的截面 spearman 相关")

    def ic(sub, col):
        s = sub[["cs_score", col]].dropna()
        if len(s) < 30:
            return float("nan")
        return s["cs_score"].corr(s[col], method="spearman")

    # 全宇宙
    ic1_all = ic(df, "ret1"); ic5_all = ic(df, "ret5")
    print(f"\n全宇宙 {len(df):,} 条:  IC_1d = {ic1_all:+.4f}  IC_5d = {ic5_all:+.4f}")
    print(f"  (生产声明全宇宙 cs IC = +0.0495，可对比)")

    # 按 p_ma60 阈值过滤后全宇宙 IC
    print(f"\np_ma60 过滤后全宇宙 IC：")
    print(f"{'p_ma60 上限':<14}{'信号数':>10}{'IC_1d':>9}{'IC_5d':>9}{'T+5均收%':>9}")
    print("-" * 52)
    for upper in [-3, 0, 2, 4, 6, 8, 10, 15, 100]:
        sub = df[df["p_ma60"] <= upper]
        if len(sub) < 1000:
            continue
        i1 = ic(sub, "ret1"); i5 = ic(sub, "ret5"); r5 = sub["ret5"].mean()
        label = "全部" if upper == 100 else f"≤{upper:g}"
        print(f"{label:<14}{len(sub):>10}{i1:>9.4f}{i5:>9.4f}{r5:>9.3f}")

    # 剔除中间带
    sub = df[~((df["p_ma60"] > -2) & (df["p_ma60"] < 2))]
    i1 = ic(sub, "ret1"); i5 = ic(sub, "ret5"); r5 = sub["ret5"].mean()
    print(f"{'剔[-2,+2]':<14}{len(sub):>10}{i1:>9.4f}{i5:>9.4f}{r5:>9.3f}")


if __name__ == "__main__":
    main()
