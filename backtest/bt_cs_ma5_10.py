#!/usr/bin/env python3
"""截面優選 · MA5 / MA10 均线距离阈值扫描（复用 csma60_replay_800.pkl 缓存）

问题：上一轮测了 MA60，这里分别测 5 日线和 10 日线距离，看哪个均线距离过滤
对截面優選最有效。

分析（每个 MA 各跑一遍）：
  A. top20% 池内「剔除 [-2,+2] 中间带」对比
  B. 全宇宙 Rank IC（对齐生产口径），叠加 p_maN 阈值与剔中间带

数据：直接读 results/csma60_replay_800.pkl（800只 11 年，已缓存）
     —— 但缓存里只有 p_ma60，没有 ma5/ma10 距离。需要重算或补算。
     方案：p_ma60 已在缓存；ma5/ma10 距离需从原始日线重算。
     为省时间，这里对缓存里出现的 (code, date) 补算 p_ma5/p_ma10。

用法：python backtest/bt_cs_ma5_10.py
"""
from __future__ import annotations

import os
import sys
import pickle
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

from data.tdx_local import read_code  # noqa: E402

CS_TOP_PCT = 0.80
REPLAY_CACHE = os.path.join(BASE, "results", "csma60_replay_800.pkl")
MA_CACHE = os.path.join(BASE, "results", "csma_ma5_10.pkl")


def compute_ma_distances(replay: pd.DataFrame) -> pd.DataFrame:
    """对回放里的每个 (code) 重算 ma5/ma10 距离序列，合并进回放"""
    # 收集涉及的 code
    codes = sorted(replay["code"].unique())
    print(f"补算 MA5/MA10 距离，涉及 {len(codes)} 只股票 ...")
    ma_frames = []
    t0 = time.time()
    for i, code in enumerate(codes):
        try:
            h = read_code(code, "day")
        except Exception:
            continue
        if h is None or len(h) < 20:
            continue
        h = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
        h["code"] = code
        close = h["close"]
        # 简单移动平均：SMA(N) = close.rolling(N).mean()
        for n, name in ((5, "p_ma5"), (10, "p_ma10"), (20, "p_ma20"), (60, "p_ma60x")):
            ma = close.rolling(n).mean()
            p = (close / ma - 1) * 100
            h[name] = p.to_numpy()
        ma_frames.append(h[["date", "code", "p_ma5", "p_ma10", "p_ma20", "p_ma60x"]])
        if (i + 1) % 100 == 0:
            print(f"  补算 {i+1}/{len(codes)} 只 · {time.time()-t0:.0f}s", flush=True)
    ma_all = pd.concat(ma_frames, ignore_index=True)
    ma_all["date"] = pd.to_datetime(ma_all["date"])
    ma_all["code"] = ma_all["code"].astype(str)
    print(f"补算完成 {len(ma_all)} 行 · {time.time()-t0:.0f}s")
    return ma_all


def main():
    print(f"读取回放缓存 {REPLAY_CACHE} ...")
    replay = pd.read_pickle(REPLAY_CACHE)
    replay["date"] = pd.to_datetime(replay["date"])
    replay["code"] = replay["code"].astype(str)
    print(f"回放 {len(replay)} 条 · {len(replay['date'].unique())} 日")

    # 补算 MA 距离
    if os.path.exists(MA_CACHE):
        ma_all = pd.read_pickle(MA_CACHE)
        print(f"复用 MA 缓存 {len(ma_all)} 行")
    else:
        ma_all = compute_ma_distances(replay)
        ma_all.to_pickle(MA_CACHE)

    # 合并
    df = replay.merge(ma_all[["date", "code", "p_ma5", "p_ma10"]],
                      on=["date", "code"], how="left")
    print(f"合并后 {len(df)} 行")

    # 重新算 cs_score（全宇宙，与 combined 同口径）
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

    # ===== 对 MA5 和 MA10 各做一套分析 =====
    for ma_col, ma_label in (("p_ma5", "MA5"), ("p_ma10", "MA10")):
        print(f"\n{'='*70}")
        print(f"============ 均线距离：{ma_label} ============")
        print(f"{'='*70}")

        # top20% 池
        df["cs_cut"] = df.groupby("date")["cs_score"].transform(
            lambda s: np.nanquantile(s, CS_TOP_PCT))
        pool = df[df["cs_score"] >= df["cs_cut"]].copy()

        # A. 剔除 [-2,+2]
        v = pool[ma_col]
        mid = pool[(v > -2) & (v < 2)]
        rest = pool[~((v > -2) & (v < 2))]
        print(f"\n--- A. top20% 池（{len(pool):,} 条）剔除 [-2,+2] ---")
        print(f"{'分组':<16}{'信号数':>9}{'占池比':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
        print("-" * 60)
        for label, sub in (("全部 top20%", pool), ("剔除[-2,+2]", rest), ("剔除段[-2,+2]", mid)):
            r1 = sub["ret1"].mean(); r5 = sub["ret5"].mean(); w5 = (sub["ret5"] > 0).mean() * 100
            print(f"{label:<16}{len(sub):>9}{len(sub)/len(pool)*100:>7.1f}%{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

        # 分段
        print(f"\n{ma_label} 分段（top20% 池）:")
        print(f"{'区间':<14}{'信号数':>9}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
        for lo, hi in [(-999, -5), (-5, -2), (-2, 2), (2, 5), (5, 10), (10, 999)]:
            sub = pool[(v > lo) & (v <= hi)]
            if len(sub) < 50:
                continue
            r1 = sub["ret1"].mean(); r5 = sub["ret5"].mean(); w5 = (sub["ret5"] > 0).mean() * 100
            print(f"  {f'{lo} ~ {hi}':<12}{len(sub):>9}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

        # B. 全宇宙 IC
        print(f"\n--- B. 全宇宙 Rank IC（对齐生产口径）---")
        def ic(sub, col):
            s = sub[["cs_score", col]].dropna()
            if len(s) < 30:
                return float("nan")
            return s["cs_score"].corr(s[col], method="spearman")

        print(f"{ma_label} 过滤后全宇宙 IC:")
        print(f"{'上限':<14}{'信号数':>10}{'IC_1d':>9}{'IC_5d':>9}{'T+5均收%':>9}")
        print("-" * 52)
        v_all = df[ma_col]
        for upper in [-3, 0, 2, 4, 6, 8, 10, 15, 100]:
            sub = df[v_all <= upper]
            if len(sub) < 1000:
                continue
            i1 = ic(sub, "ret1"); i5 = ic(sub, "ret5"); r5 = sub["ret5"].mean()
            label = "全部" if upper == 100 else f"≤{upper:g}"
            print(f"{label:<14}{len(sub):>10}{i1:>9.4f}{i5:>9.4f}{r5:>9.3f}")
        sub = df[~((v_all > -2) & (v_all < 2))]
        i1 = ic(sub, "ret1"); i5 = ic(sub, "ret5"); r5 = sub["ret5"].mean()
        print(f"{'剔[-2,+2]':<14}{len(sub):>10}{i1:>9.4f}{i5:>9.4f}{r5:>9.3f}")


if __name__ == "__main__":
    main()
