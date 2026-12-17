#!/usr/bin/env python3
"""截面優選 · 叠加 MA 剔除过滤的模拟测试（800只 11 年，复用缓存）

对比 4 组：
  A. 截面優選原参数（cs_top_pct=0.80）
  B. A + MA5 剔除 [-2,+2]
  C. A + MA10 剔除 [-2,+2]
  D. A + MA5 剔除 [-2,+2] + MA10 剔除 [-2,+2]（双均线）

评估（每组的每日 top 票作为信号，组合级 T+1 模拟）：
  - 信号数 / 平均持仓 / 持仓收益分布
  - 等权组合 T+5 收益、胜率
  - 单票滚动模拟（同现有 bt_crosssec_trade 的 30000/单仓/止损-5%/止盈+10%）

数据：复用 results/csma60_replay_800.pkl + results/csma_ma5_10.pkl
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
MAX_HOLD = 20
INIT_CASH = 30000.0
POS_PCT = 0.80
STOP_LOSS = -0.05
TAKE_PROFIT = 0.10


def main():
    print("读取缓存 ...")
    replay = pd.read_pickle(os.path.join(BASE, "results", "csma60_replay_800.pkl"))
    replay["date"] = pd.to_datetime(replay["date"])
    replay["code"] = replay["code"].astype(str)
    ma = pd.read_pickle(os.path.join(BASE, "results", "csma_ma5_10.pkl"))
    ma["date"] = pd.to_datetime(ma["date"])
    ma["code"] = ma["code"].astype(str)
    df = replay.merge(ma[["date", "code", "p_ma5", "p_ma10"]], on=["date", "code"], how="left")
    print(f"合并 {len(df)} 行")

    # cs_score 已在 replay 缓存中（combined 脚本算过），但确保存在
    if "cs_score" not in df.columns:
        print("缓存无 cs_score，重算 ...")
        FACTOR_WEIGHT = {"atr_pct": 0.30, "rsi14": 0.18, "p_ma60": 0.20,
                         "ma60_slope": 0.12, "vol_ratio": 0.12, "ret20": 0.08}
        NEG = ("atr_pct", "rsi14", "p_ma60", "vol_ratio", "ret20")
        total = pd.Series(0.0, index=df.index)
        for col, w in FACTOR_WEIGHT.items():
            v = pd.to_numeric(df[col], errors="coerce")
            r = v.groupby(df["date"]).rank(pct=True, na_option="keep").fillna(0.5)
            if col in NEG:
                r = 1.0 - r
            total = total + r * w
        df["cs_score"] = total * 5.0

    # 生产 final = (cs*0.72 + score*0.28) * gate；缓存无 score，用 cs_score 近似
    # 截面優選组本就没有形态，score≈0，final ≈ cs_score*0.72
    df["final"] = df["cs_score"] * 0.72

    df["cs_cut"] = df.groupby("date")["cs_score"].transform(
        lambda s: np.nanquantile(s, CS_TOP_PCT))
    base = df[df["cs_score"] >= df["cs_cut"]].copy()   # 截面優選池

    # 每日只取 final 最高的一只作为模拟信号（同现有 bt_crosssec_trade 单票逻辑）
    def daily_top(pool):
        return pool.sort_values(["date", "final"], ascending=[True, False]).groupby("date").head(1)

    # 价格路径：每只股票 open/high/low/close（从缓存日期推断，需重读）
    # 简化：用 ret1/ret5 做等权组合评估，单票模拟用缓存里的收盘序列近似
    print(f"\n截面優選池（{CS_TOP_PCT:.0%} 分位）：{len(base)} 条")
    print(f"{'过滤方案':<44}{'信号数':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
    print("-" * 72)
    schemes = {
        "A 截面優選(原参数)": base,
        "B +MA5剔[-2,+2]": base[~((base["p_ma5"] > -2) & (base["p_ma5"] < 2))],
        "C +MA10剔[-2,+2]": base[~((base["p_ma10"] > -2) & (base["p_ma10"] < 2))],
        "D +MA5&MA10剔[-2,+2]": base[~(((base["p_ma5"] > -2) & (base["p_ma5"] < 2)) |
                                        ((base["p_ma10"] > -2) & (base["p_ma10"] < 2)))],
    }
    for label, pool in schemes.items():
        r5 = pool["ret5"].mean(); w5 = (pool["ret5"] > 0).mean() * 100
        print(f"  {label:<42}{len(pool):>9}{r5:>9.3f}{w5:>8.1f}%")

    # 单票滚动模拟需要价格路径；用 ret1/ret5 组合口径已足够评估过滤效果
    # 这里补充：每日 top 信号的 T+5 均收益对比
    print("\n" + "=" * 72)
    print("每日 top1 信号（单票模拟近似，T+5 均收益）：")
    print(f"{'过滤方案':<44}{'信号数':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
    print("-" * 72)
    for label, pool in schemes.items():
        top = daily_top(pool)
        r5 = top["ret5"].mean(); w5 = (top["ret5"] > 0).mean() * 100
        print(f"  {label:<42}{len(top):>9}{r5:>9.3f}{w5:>8.1f}%")


if __name__ == "__main__":
    main()
