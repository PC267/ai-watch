#!/usr/bin/env python3
"""截面優選 · MA5/MA10 过滤边界精细扫描（800只 11 年）

目的：在落地生产前，精确确定 MA 距离过滤的最优边界，避免过拟合。

对每个均线 (MA5/MA10) 扫描：
  A. 剔除中间带宽度：[-k, +k]，k ∈ {1, 2, 3}
  B. 剔除暴涨上限：p_maN > hi 剔除，hi ∈ {8, 10, 12, 15}
  C. 组合（剔除 [-k,+k] 且 剔除 >hi）

评估（两口径）：
  1. top20% 池内 T+5 均收益 / 胜率
  2. 全宇宙 Rank IC_5d（对齐生产口径）

数据：复用 results/csma60_replay_800.pkl + results/csma_ma5_10.pkl（已缓存）
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

CS_TOP_PCT = 0.80
REPLAY_CACHE = os.path.join(BASE, "results", "csma60_replay_800.pkl")
MA_CACHE = os.path.join(BASE, "results", "csma_ma5_10.pkl")


def ic(sub, col):
    s = sub[["cs_score", col]].dropna()
    if len(s) < 30:
        return float("nan")
    return s["cs_score"].corr(s[col], method="spearman")


def main():
    print("读取缓存 ...")
    replay = pd.read_pickle(REPLAY_CACHE)
    replay["date"] = pd.to_datetime(replay["date"])
    replay["code"] = replay["code"].astype(str)
    ma = pd.read_pickle(MA_CACHE)
    ma["date"] = pd.to_datetime(ma["date"])
    ma["code"] = ma["code"].astype(str)

    df = replay.merge(ma[["date", "code", "p_ma5", "p_ma10"]], on=["date", "code"], how="left")
    print(f"合并 {len(df)} 行")

    # cs_score（全宇宙，同口径）
    FACTOR_WEIGHT = {
        "atr_pct": 0.30, "rsi14": 0.18, "p_ma60": 0.20,
        "ma60_slope": 0.12, "vol_ratio": 0.12, "ret20": 0.08,
    }
    NEG = ("atr_pct", "rsi14", "p_ma60", "vol_ratio", "ret20")
    total = pd.Series(0.0, index=df.index)
    for col, w in FACTOR_WEIGHT.items():
        v = pd.to_numeric(df[col], errors="coerce")
        r = v.groupby(df["date"]).rank(pct=True, na_option="keep").fillna(0.5)
        if col in NEG:
            r = 1.0 - r
        total = total + r * w
    df["cs_score"] = total * 5.0

    df["cs_cut"] = df.groupby("date")["cs_score"].transform(
        lambda s: np.nanquantile(s, CS_TOP_PCT))
    pool = df[df["cs_score"] >= df["cs_cut"]].copy()

    for ma_col, ma_label in (("p_ma5", "MA5"), ("p_ma10", "MA10")):
        print(f"\n{'='*96}")
        print(f"===== {ma_label} 过滤边界扫描 =====")
        print(f"{'='*96}")

        v = pool[ma_col]; vall = df[ma_col]

        print(f"\n--- 剔除中间带 [-k,+k]（top20% 池内）---")
        print(f"{'k':<5}{'保留信号':>10}{'占池比':>8}{'T+5均收%':>9}{'T+5胜率%':>9}"
              f"{'IC_5d(全宇宙)':>13}")
        print("-" * 54)
        for k in (1, 2, 3):
            sub = pool[~((v > -k) & (v < k))]
            sub_all = df[~((vall > -k) & (vall < k))]
            r5 = sub["ret5"].mean(); w5 = (sub["ret5"] > 0).mean() * 100
            i5 = ic(sub_all, "ret5")
            print(f"{k:<5}{len(sub):>10}{len(sub)/len(pool)*100:>7.1f}%{r5:>9.3f}{w5:>8.1f}%{i5:>13.4f}")

        print(f"\n--- 剔除暴涨上限 p_maN > hi（top20% 池内）---")
        print(f"{'hi':<5}{'保留信号':>10}{'占池比':>8}{'T+5均收%':>9}{'T+5胜率%':>9}"
              f"{'IC_5d(全宇宙)':>13}")
        print("-" * 54)
        for hi in (8, 10, 12, 15):
            sub = pool[v <= hi]
            sub_all = df[vall <= hi]
            r5 = sub["ret5"].mean(); w5 = (sub["ret5"] > 0).mean() * 100
            i5 = ic(sub_all, "ret5")
            print(f"{hi:<5}{len(sub):>10}{len(sub)/len(pool)*100:>7.1f}%{r5:>9.3f}{w5:>8.1f}%{i5:>13.4f}")

        print(f"\n--- 组合（剔除 [-k,+k] 且 p_maN > hi）---")
        print(f"{'k':<4}{'hi':<6}{'保留信号':>10}{'占池比':>8}{'T+5均收%':>9}{'T+5胜率%':>9}"
              f"{'IC_5d':>10}{'T+5均收全':>10}")
        print("-" * 68)
        for k in (1, 2):
            for hi in (8, 10, 12):
                sub = pool[~((v > -k) & (v < k)) & (v <= hi)]
                sub_all = df[~((vall > -k) & (vall < k)) & (vall <= hi)]
                if len(sub) < 500:
                    continue
                r5 = sub["ret5"].mean(); w5 = (sub["ret5"] > 0).mean() * 100
                i5 = ic(sub_all, "ret5"); r5all = sub_all["ret5"].mean()
                print(f"{k:<4}{hi:<6}{len(sub):>10}{len(sub)/len(pool)*100:>7.1f}%{r5:>9.3f}{w5:>8.1f}%"
                      f"{i5:>10.4f}{r5all:>10.3f}")


if __name__ == "__main__":
    main()
