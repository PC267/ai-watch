#!/usr/bin/env python3
"""截面優選 + MA5剔[-2,+2] + 预期振幅<3.0 模拟测试（800只 11 年）

口径 1 比较（全池等权，T+1/T+5 收益）：
  A. 截面優選原参数（cs top80%）
  B. A + MA5 剔 [-2,+2]
  C. B + 预期振幅 pred_vol < 3.0   ← 本次重点
  D. A + pred_vol < 3.0

pred_vol 计算（与生产一致）：
  - 每只股票重算 add_indicators → feature_frame（16 特征，shift(1)）
  - 当日截面 rank 标准化 → vol_model 岭回归预测
  - 用 results/vol_model.json 的权重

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

from data.tdx_local import read_code  # noqa: E402
from engine.factors import add_indicators  # noqa: E402
from engine.vol_model import load_model, feature_frame, predict  # noqa: E402
from engine.cross_sec import FACTOR_SPEC  # noqa: E402

CS_TOP_PCT = 0.80
PRED_CACHE = os.path.join(BASE, "results", "csma_predvol_800.pkl")


def compute_predvol(replay: pd.DataFrame) -> pd.DataFrame:
    """对回放覆盖的每只股票，逐日算 pred_vol（与生产一致，T-1 特征预测 T 振幅）"""
    model = load_model()
    if model is None:
        print("错误：vol_model.json 不存在")
        return pd.DataFrame(columns=["date", "code", "pred_vol"])
    feats = model.get("features")
    if not feats:
        print("错误：vol_model 无 features")
        return pd.DataFrame(columns=["date", "code", "pred_vol"])
    codes = sorted(replay["code"].unique())
    print(f"计算 pred_vol，涉及 {len(codes)} 只 ...")
    frames = []
    t0 = time.time()
    for i, code in enumerate(codes):
        try:
            h = read_code(code, "day")
        except Exception:
            continue
        if h is None or len(h) < 40:
            continue
        h = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
        try:
            ind = add_indicators(h)
        except Exception:
            continue
        if ind is None or len(ind) < 30:
            continue
        try:
            feat = feature_frame(ind)
        except Exception:
            continue
        if feat is None or feat.empty:
            continue
        # 逐日预测：X 全部行（feature_frame 已 shift(1)，无前视）
        X = feat[feats].to_numpy(dtype=float)
        valid = ~np.isnan(X).any(axis=1)
        if not valid.any():
            continue
        pv = np.full(len(X), np.nan)
        pv[valid] = predict(np.array(model["w_vol"]), X[valid])
        pv = np.clip(pv, 0, 30)
        d = pd.DataFrame({"date": h["date"].to_numpy(), "code": code, "pred_vol": pv})
        d = d.dropna(subset=["pred_vol"])
        frames.append(d)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(codes)} · {time.time()-t0:.0f}s", flush=True)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "code", "pred_vol"])
    print(f"pred_vol 完成 {len(out)} 行 · {time.time()-t0:.0f}s")
    return out


def main():
    print("读取缓存 ...")
    replay = pd.read_pickle(os.path.join(BASE, "results", "csma60_replay_800.pkl"))
    replay["date"] = pd.to_datetime(replay["date"])
    replay["code"] = replay["code"].astype(str)
    ma = pd.read_pickle(os.path.join(BASE, "results", "csma_ma5_10.pkl"))
    ma["date"] = pd.to_datetime(ma["date"])
    ma["code"] = ma["code"].astype(str)
    df = replay.merge(ma[["date", "code", "p_ma5", "p_ma10"]], on=["date", "code"], how="left")

    # pred_vol
    if os.path.exists(PRED_CACHE):
        pv = pd.read_pickle(PRED_CACHE)
        print(f"复用 pred_vol 缓存 {len(pv)} 行")
    else:
        pv = compute_predvol(replay)
        pv.to_pickle(PRED_CACHE)
    pv["date"] = pd.to_datetime(pv["date"])
    pv["code"] = pv["code"].astype(str)
    df = df.merge(pv, on=["date", "code"], how="left")
    print(f"合并后 {len(df)} 行")

    # cs_score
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
    df["final"] = df["cs_score"] * 0.72
    df["cs_cut"] = df.groupby("date")["cs_score"].transform(
        lambda s: np.nanquantile(s, CS_TOP_PCT))
    base = df[df["cs_score"] >= df["cs_cut"]].copy()

    print(f"\n截面優選池（80% 分位）：{len(base)} 条")
    print(f"{'方案':<46}{'信号数':>9}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
    print("-" * 84)
    schemes = {
        "A 截面優選(原)": base,
        "B +MA5剔[-2,+2]": base[~((base["p_ma5"] > -2) & (base["p_ma5"] < 2))],
        "C +MA5剔[-2,+2]+振幅<3": base[~((base["p_ma5"] > -2) & (base["p_ma5"] < 2))
                                        & (base["pred_vol"] < 3.0)],
        "D +振幅<3": base[base["pred_vol"] < 3.0],
        "E +MA5剔[-2,+2]+振幅<2": base[~((base["p_ma5"] > -2) & (base["p_ma5"] < 2))
                                        & (base["pred_vol"] < 2.0)],
        "F +MA5剔[-2,+2]+振幅<3.5": base[~((base["p_ma5"] > -2) & (base["p_ma5"] < 2))
                                        & (base["pred_vol"] < 3.5)],
    }
    for label, pool in schemes.items():
        if len(pool) < 100:
            print(f"  {label:<44}{len(pool):>9}  样本不足")
            continue
        r1 = pool["ret1"].mean(); r5 = pool["ret5"].mean(); w5 = (pool["ret5"] > 0).mean() * 100
        print(f"  {label:<44}{len(pool):>9}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

    # pred_vol 覆盖情况
    pv_ok = base["pred_vol"].notna().sum()
    print(f"\npred_vol 覆盖：{pv_ok}/{len(base)} ({pv_ok/len(base)*100:.1f}%)")


if __name__ == "__main__":
    main()
