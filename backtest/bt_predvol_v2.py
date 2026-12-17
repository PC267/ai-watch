#!/usr/bin/env python3
"""修正版 pred_vol 计算：与生产 predict_batch 一致（按日截面 rank 标准化）

上一版错误：逐只股票时序上单独算特征后直接预测，没做「当日截面 rank」。
生产 predict_batch 是：
    for c in FEATURES:
        df[c] = df[c].rank(pct=True)     # ← 同一天/同一批候选内比大小
    X = df[FEATURES].to_numpy()
    pred_vol = predict(w_vol, X).clip(0, 30)

本脚本：
  1) 逐只股票算 feature_frame（16 特征，shift(1)）
  2) 拼成全市场×全历史面板
  3) **按 date 分组** 对每个特征做 rank(pct=True)
  4) 预测 pred_vol
  5) 落盘 results/csma_predvol_800_v2.pkl

用法：python backtest/bt_predvol_v2.py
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
from engine.vol_model import feature_frame, load_model, predict  # noqa: E402

OUT_CACHE = os.path.join(BASE, "results", "csma_predvol_800_v2.pkl")
FEAT_CACHE = os.path.join(BASE, "results", "csma_feat_800.pkl")


def build_feature_panel(codes: list[str]) -> pd.DataFrame:
    """逐只算 feature_frame，拼成全市场面板（date, code, 16 特征）"""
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
            feat = feature_frame(ind)
        except Exception:
            continue
        if feat is None or feat.empty:
            continue
        feat = feat.copy()
        feat["date"] = h["date"].to_numpy()[: len(feat)]
        feat["code"] = code
        frames.append(feat)
        if (i + 1) % 100 == 0:
            print(f"  特征面板 {i+1}/{len(codes)} · {time.time()-t0:.0f}s", flush=True)
    panel = pd.concat(frames, ignore_index=True)
    print(f"特征面板 {len(panel)} 行 · {time.time()-t0:.0f}s")
    return panel


def main():
    model = load_model()
    if model is None:
        print("错误：vol_model.json 缺失")
        return
    feats = model["features"]
    print(f"模型特征 {len(feats)} 个")

    replay = pd.read_pickle(os.path.join(BASE, "results", "csma60_replay_800.pkl"))
    codes = sorted(replay["code"].unique())
    print(f"股票池 {len(codes)} 只")

    if os.path.exists(FEAT_CACHE):
        panel = pd.read_pickle(FEAT_CACHE)
        print(f"复用特征面板 {len(panel)} 行")
    else:
        panel = build_feature_panel(codes)
        panel.to_pickle(FEAT_CACHE)

    # ---- 关键：按 date 分组做 rank(pct=True)，与生产一致 ----
    print("按日截面 rank 标准化 ...")
    t = time.time()
    for c in feats:
        if c not in panel.columns:
            panel[c] = np.nan
        panel[c] = panel.groupby("date")[c].rank(pct=True)
    print(f"  rank 完成 {time.time()-t:.0f}s")

    # ---- 预测 ----
    panel = panel.dropna(subset=feats)
    X = panel[feats].to_numpy(dtype=float)
    pv = predict(np.array(model["w_vol"]), X)
    panel["pred_vol"] = np.clip(pv, 0, 30)
    out = panel[["date", "code", "pred_vol"]].copy()
    print(f"pred_vol 描述: mean={out['pred_vol'].mean():.2f} "
          f"p25={out['pred_vol'].quantile(.25):.2f} p50={out['pred_vol'].median():.2f} "
          f"p75={out['pred_vol'].quantile(.75):.2f} max={out['pred_vol'].max():.2f}")
    out.to_pickle(OUT_CACHE)
    print(f"已写 {OUT_CACHE} ({len(out)} 行)")


if __name__ == "__main__":
    main()
