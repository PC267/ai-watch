#!/usr/bin/env python3
"""模拟：放宽 hit=0 票的 min_total 门槛（当前 ×1.35）对截面優選的影响

问题：生产 `_analyze_one` 里
    if not hits and fac["total"] < min_total * 1.35: return None
  → hit=0 的票因子总分必须 ≥ 2.4*1.35 = 3.24 才能进 rows（否则被丢弃）。
  在弱市/熊市里这个门槛把截面優選几乎全挡死（实测连续多日截面優選=0）。

本脚本：逐日重算 fac["total"]（六维因子加权），模拟不同 min_total 倍数下
  截面優選池的规模 & T+5 收益/胜率。

用法：python backtest/bt_cs_min_total.py
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from data.tdx_local import read_code  # noqa: E402
from engine.factors import (  # noqa: E402
    FACTOR_KEYS, add_indicators, compute_factors,
)

# 六维因子权重（与 config.yaml factors.weights 一致）
WEIGHTS = {
    "capital": 0.25, "daily": 0.20, "cycle": 0.15,
    "theme": 0.10, "pattern": 0.15, "ma": 0.15,
}
MAX_SCORE = 5.0
CS_TOP_PCT = 0.80
MIN_TOTAL = 2.4          # config.yaml factors.min_total

OUT_CACHE = os.path.join(BASE, "results", "cs_fac_total_800.pkl")


def sim_one(code: str):
    """逐日算 fac total + 收益；返回 list[dict]"""
    try:
        h = read_code(code, "day")
    except Exception:
        return []
    if h is None or len(h) < 40:
        return []
    h = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    try:
        ind = add_indicators(h)
    except Exception:
        return []
    if ind is None or len(ind) < 30:
        return []
    closes = h["close"].to_numpy(dtype=float)
    n = len(h)
    recs = []
    for i in range(30, n - 1):
        last = ind.iloc[i]
        pc = float(closes[i])
        row = {"code": code, "price": pc, "change_pct": 0.0,
               "turnover": 0.0, "amount": 0.0, "float_mv": 0.0,
               "high": float(last.get("high") or pc),
               "low": float(last.get("low") or pc)}
        try:
            fac = compute_factors(row, ind.iloc[: i + 1], {}, WEIGHTS, MAX_SCORE)
            total = float(fac["total"])
        except Exception:
            total = np.nan
        recs.append({
            "date": h["date"].iloc[i], "code": code,
            "fac_total": total,
            "ret1": (closes[i + 1] / pc - 1) * 100,
            "ret5": (closes[min(i + 5, n - 1)] / pc - 1) * 100,
        })
    return recs


def main():
    if os.path.exists(OUT_CACHE):
        df = pd.read_pickle(OUT_CACHE)
        print(f"复用缓存 {len(df)} 行")
    else:
        replay = pd.read_pickle(os.path.join(BASE, "results", "csma60_replay_800.pkl"))
        codes = sorted(replay["code"].unique())
        print(f"重算 fac_total，{len(codes)} 只股票 ...")
        t0 = time.time()
        recs = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, part in enumerate(ex.map(sim_one, codes), 1):
                recs.extend(part)
                if i % 20 == 0:
                    print(f"  {i}/{len(codes)} · {time.time()-t0:.0f}s", flush=True)
        df = pd.DataFrame(recs)
        df["date"] = pd.to_datetime(df["date"])
        df.to_pickle(OUT_CACHE)
        print(f"完成 {len(df)} 行 · {time.time()-t0:.0f}s")

    df["date"] = pd.to_datetime(df["date"])
    # 载入 cs_score / p_ma5 / p_ma10 / pred_vol
    base = pd.read_pickle(os.path.join(BASE, "results", "csma60_replay_800.pkl"))
    base["date"] = pd.to_datetime(base["date"]); base["code"] = base["code"].astype(str)
    ma = pd.read_pickle(os.path.join(BASE, "results", "csma_ma5_10.pkl"))
    ma["date"] = pd.to_datetime(ma["date"]); ma["code"] = ma["code"].astype(str)
    pv = pd.read_pickle(os.path.join(BASE, "results", "csma_predvol_800.pkl"))
    pv["date"] = pd.to_datetime(pv["date"]); pv["code"] = pv["code"].astype(str)
    base = base.merge(ma[["date", "code", "p_ma5", "p_ma10"]], on=["date", "code"], how="left")
    base = base.merge(pv, on=["date", "code"], how="left")
    df["code"] = df["code"].astype(str)

    # cs_score 从 base 重算（与之前同口径）
    FW = {"atr_pct": 0.30, "rsi14": 0.18, "p_ma60": 0.20,
          "ma60_slope": 0.12, "vol_ratio": 0.12, "ret20": 0.08}
    NEG = ("atr_pct", "rsi14", "p_ma60", "vol_ratio", "ret20")
    tot = pd.Series(0.0, index=base.index)
    for c, w in FW.items():
        v = pd.to_numeric(base[c], errors="coerce")
        r = v.groupby(base["date"]).rank(pct=True, na_option="keep").fillna(0.5)
        if c in NEG:
            r = 1.0 - r
        tot = tot + r * w
    base["cs_score"] = tot * 5.0
    base["cs_cut"] = base.groupby("date")["cs_score"].transform(
        lambda s: np.nanquantile(s, CS_TOP_PCT))
    base["month"] = base["date"].dt.month

    # 在 base 上叠加 fac_total
    base = base.merge(df[["date", "code", "fac_total"]], on=["date", "code"], how="left")
    print(f"fac_total 覆盖：{base['fac_total'].notna().sum()}/{len(base)}")

    pool = base[base["cs_score"] >= base["cs_cut"]].copy()
    STRONG = {2, 4, 10}
    print(f"\n截面優選池（未加 min_total 门槛）：{len(pool)} 条")
    print(f"{'min_total 倍数':<16}{'池内信号':>9}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
    print("-" * 60)
    for mult in (1.0, 1.35, 1.5, 2.0):
        cut = MIN_TOTAL * mult
        sub = pool[pool["fac_total"] >= cut]
        if len(sub) < 50:
            print(f"  ×{mult:<15}{len(sub):>9}  样本不足")
            continue
        print(f"  ×{mult:<15}{len(sub):>9}{sub['ret1'].mean():>9.3f}"
              f"{sub['ret5'].mean():>9.3f}{(sub['ret5']>0).mean()*100:>8.1f}%")

    # 分月看（其他月 vs 强势月）
    print("\n按 min_total 倍数 × 月段:")
    for mult in (1.0, 1.35):
        cut = MIN_TOTAL * mult
        for tag, sub in (("强势月", pool[pool["month"].isin(STRONG)]),
                         ("其他月", pool[~pool["month"].isin(STRONG)])):
            s = sub[sub["fac_total"] >= cut]
            if len(s) < 50:
                continue
            print(f"  ×{mult} {tag}: n={len(s):>6} T+5={s['ret5'].mean():>6.2f}% "
                  f"胜率={(s['ret5']>0).mean()*100:>5.1f}%")


if __name__ == "__main__":
    main()
