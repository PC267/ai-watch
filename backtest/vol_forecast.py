"""方向3 · 波动率 / 换手率预测

核心思路：不预测方向（日线量价预测方向已被证明难有 alpha），
改预测波动率和换手率 —— 这两者自相关性极强，是可建模的。

用途：
  - 波动率预测 → 仓位管理 / 止损宽度 / 期权定价
  - 换手率预测 → 流动性评估 / 交易成本预估 / 异常放量预警

模型：只用 T 日及之前的特征，预测 T+1 日的波动率/换手率
      （严格无前视：特征全部 lag 1 期）

评估指标：
  - Rank IC（截面）
  - R² / MAE（绝对误差）
  - 与朴素基线（用昨日值直接当预测）对比 —— 必须显著优于基线才算有效

用法:
  python vol_forecast.py --sample 400 --days 450
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))


# ==========================================================
# 特征构造（全部 lag 1，严格无前视）
# ==========================================================
def build_features(code: str, hist: pd.DataFrame) -> pd.DataFrame:
    if hist is None or len(hist) < 80:
        return pd.DataFrame()
    h = hist.sort_values("date").reset_index(drop=True)
    c = h["close"].to_numpy(dtype=float)
    o = h["open"].to_numpy(dtype=float)
    hi = h["high"].to_numpy(dtype=float)
    lo = h["low"].to_numpy(dtype=float)
    v = h["volume"].to_numpy(dtype=float)
    n = len(h)

    ret = np.full(n, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1
    amp = np.where(o > 0, (hi - lo) / o, np.nan)

    df = pd.DataFrame({
        "date": pd.to_datetime(h["date"]),
        "code": code,
        "close": c,
        "open": o,
        "high": hi,
        "low": lo,
        "ret": ret,
        "amp": amp,
        "volume": v,
    })

    # 目标：T+1 日波动率（日内振幅）、T+1 日换手代理（成交量相对20日均量）
    df["vol_target"] = df["amp"].shift(-1) * 100            # 次日振幅%
    df["vol20"] = df["volume"].rolling(20).mean()
    df["to_target"] = (df["volume"].shift(-1) / df["vol20"]) * 100

    # ---- 特征（全部 shift(1) 后可用）----
    df["f_amp1"] = df["amp"].shift(1) * 100                  # 昨日振幅
    df["f_amp5"] = df["amp"].rolling(5).mean().shift(1) * 100
    df["f_amp20"] = df["amp"].rolling(20).mean().shift(1) * 100
    df["f_std5"] = df["ret"].rolling(5).std().shift(1) * 100
    df["f_std20"] = df["ret"].rolling(20).std().shift(1) * 100
    df["f_vr1"] = (df["volume"] / df["vol20"]).shift(1)
    df["f_vr5"] = (df["volume"].rolling(5).mean() / df["vol20"]).shift(1)
    df["f_ret1"] = df["ret"].shift(1) * 100
    df["f_ret5"] = (df["close"] / df["close"].shift(6) - 1).shift(1) * 100
    df["f_ret20"] = (df["close"] / df["close"].shift(21) - 1).shift(1) * 100
    df["f_range1"] = ((df["high"] - df["low"]) / df["close"]).shift(1) * 100
    df["f_amp_ratio"] = df["f_amp1"] / df["f_amp20"]
    df["f_atr_pct"] = (df["amp"].rolling(14).mean() / 1).shift(1) * 100
    df["f_close_pos"] = ((df["high"] - df["close"]) / (df["high"] - df["low"]).replace(0, np.nan)).shift(1)
    # 波动率聚集：近5日振幅/近20日振幅
    df["f_vol_regime"] = df["f_amp5"] / df["f_amp20"]
    # 量价配合
    df["f_vp"] = (df["f_ret1"].abs() / df["f_vr1"].replace(0, np.nan))

    return df


FEATURES = ["f_amp1", "f_amp5", "f_amp20", "f_std5", "f_std20", "f_vr1", "f_vr5",
            "f_ret1", "f_ret5", "f_ret20", "f_range1", "f_amp_ratio",
            "f_atr_pct", "f_close_pos", "f_vol_regime", "f_vp"]


# ==========================================================
# 截面标准化（按日 rank）
# ==========================================================
def cs_rank(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        d[c] = d.groupby("date")[c].rank(pct=True)
    return d


def fit_linear(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """带截距的 OLS（用 numpy 求解，避免依赖 sklearn）"""
    Xb = np.column_stack([np.ones(len(X)), X])
    # 正态方程 + 小岭项防奇异
    A = Xb.T @ Xb + np.eye(Xb.shape[1]) * 1e-6
    b = Xb.T @ y
    return np.linalg.solve(A, b)


def predict_linear(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])
    return Xb @ w


def spearman(a, b) -> float:
    x, y = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--days", type=int, default=450)
    ap.add_argument("--train_ratio", type=float, default=0.6)
    ap.add_argument("--out", default="results/vol_forecast.json")
    a = ap.parse_args()

    from data.fetcher import fetch_universe, fetch_hist_batch
    uni = fetch_universe(CFG)
    step = max(1, len(uni) // a.sample)
    codes = uni[::step][:a.sample]
    print(f"=== 方向3 波动率/换手率预测，样本 {len(codes)} 只 ===")
    hm = fetch_hist_batch(codes, CFG, days=a.days + 100)
    print(f"日线 {len(hm)} 只")

    parts = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for p in ex.map(lambda it: build_features(it[0], it[1]), list(hm.items())):
            if p is not None and not p.empty:
                parts.append(p)
    panel = pd.concat(parts, ignore_index=True).dropna(subset=FEATURES)
    panel = panel.sort_values("date").reset_index(drop=True)
    print(f"面板 {len(panel)} 行 / {panel['date'].nunique()} 天")

    # 截面标准化特征
    panel = cs_rank(panel, FEATURES)

    # 时间切分（无前视：训练在前，测试在后）
    dates = np.array(sorted(panel["date"].unique()))
    cut = dates[int(len(dates) * a.train_ratio)]
    train = panel[panel["date"] < cut].dropna(subset=["vol_target", "to_target"])
    test = panel[panel["date"] >= cut].dropna(subset=["vol_target", "to_target"])
    print(f"训练 {len(train)} 行（{train['date'].min().date()}~{train['date'].max().date()}）")
    print(f"测试 {len(test)} 行（{test['date'].min().date()}~{test['date'].max().date()}）")

    results = {}

    for target, tname in (("vol_target", "次日振幅"), ("to_target", "次日换手")):
        print("\n" + "=" * 88)
        print(f"目标：{tname}（{target}）")
        print("=" * 88)

        Xtr = train[FEATURES].to_numpy(dtype=float)
        ytr = train[target].to_numpy(dtype=float)
        w = fit_linear(Xtr, ytr)

        Xte = test[FEATURES].to_numpy(dtype=float)
        yte = test[target].to_numpy(dtype=float)
        pred = predict_linear(w, Xte)

        # 朴素基线：用昨日同值预测（f_amp1 对应昨日振幅）
        if target == "vol_target":
            base = test["f_amp1"].to_numpy(dtype=float)
        else:
            base = test["f_vr1"].to_numpy(dtype=float) * 100

        def ev(p, label):
            mae = float(np.nanmean(np.abs(yte - p)))
            ss_res = np.nansum((yte - p) ** 2)
            ss_tot = np.nansum((yte - np.nanmean(yte)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            # 截面 IC（逐日）
            tmp = test[["date"]].copy()
            tmp["pred"] = p
            tmp["y"] = yte
            ics = []
            for _, g in tmp.groupby("date"):
                if len(g) < 20:
                    continue
                ic = spearman(g["pred"], g["y"])
                if np.isfinite(ic):
                    ics.append(ic)
            ics = np.array(ics) if ics else np.array([np.nan])
            return {"label": label, "mae": mae, "r2": float(r2),
                    "ic": float(np.nanmean(ics)),
                    "icir": float(np.nanmean(ics) / np.nanstd(ics)) if np.nanstd(ics) > 0 else np.nan,
                    "ic_win": float((ics > 0).mean() * 100)}

        r_model = ev(pred, "线性模型")
        r_base = ev(base, "朴素基线（昨日值）")

        print(f"{'模型':<22}{'MAE':>10}{'R²':>9}{'截面IC':>10}{'ICIR':>8}{'IC>0':>8}")
        print("-" * 88)
        for r in (r_base, r_model):
            print(f"{r['label']:<22}{r['mae']:>10.3f}{r['r2']:>9.4f}"
                  f"{r['ic']:>+10.4f}{r['icir']:>8.3f}{r['ic_win']:>7.1f}%")

        improve = (r_base["mae"] - r_model["mae"]) / r_base["mae"] * 100
        print(f"\n  MAE 改善：{improve:+.2f}%  "
              f"{'✅ 优于基线' if improve > 1 else '❌ 未显著优于基线'}")

        results[target] = {"model": r_model, "baseline": r_base,
                           "mae_improve_pct": float(improve)}

        # 特征权重
        order = np.argsort(-np.abs(w[1:]))
        print("\n  特征重要性（标准化权重）：")
        for i in order[:8]:
            print(f"    {FEATURES[i]:<16}{w[i+1]:>+9.4f}")

    p = os.path.join(BASE, a.out)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "sample": a.sample, "results": results},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
