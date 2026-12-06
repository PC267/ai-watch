"""波动率 / 换手率预测引擎（方向3 生产版）

实证结论（400 只 × 450 日，严格无前视）：
  次日振幅预测：截面 IC +0.656，ICIR +9.87，MAE 改善 +59.8%
  次日换手预测：截面 IC +0.506，ICIR  +6.62，MAE 改善 +35.9%

用途：不是选股，是风险管理
  - 次日预期振幅 → 仓位建议 / 止损宽度
  - 次日预期换手 → 流动性评估 / 交易成本
  - 振幅骤升预警 → 风险提示

模型：16 特征 + 截面 rank 标准化 + 岭回归（权重落盘 results/vol_model.json）
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "results", "vol_model.json")

FEATURES = [
    "f_amp1", "f_amp5", "f_amp20", "f_std5", "f_std20", "f_vr1", "f_vr5",
    "f_ret1", "f_ret5", "f_ret20", "f_range1", "f_amp_ratio",
    "f_atr_pct", "f_close_pos", "f_vol_regime", "f_vp",
]


# ==========================================================
# 特征构造（严格 lag 1）
# ==========================================================
def feature_frame(ind: pd.DataFrame) -> pd.DataFrame:
    """从已有指标 DataFrame 构造预测特征（全部 shift(1)）"""
    if ind is None or ind.empty or len(ind) < 30:
        return pd.DataFrame()
    d = ind.copy()
    c = d["close"]

    ret = c.pct_change()
    vol20 = d["volume"].rolling(20).mean()
    amp = d["amp"] if "amp" in d.columns else (d["high"] - d["low"]) / c.shift(1) * 100

    out = pd.DataFrame(index=d.index)
    out["f_amp1"] = amp.shift(1)
    out["f_amp5"] = amp.rolling(5).mean().shift(1)
    out["f_amp20"] = amp.rolling(20).mean().shift(1)
    out["f_std5"] = ret.rolling(5).std().shift(1) * 100
    out["f_std20"] = ret.rolling(20).std().shift(1) * 100
    out["f_vr1"] = (d["volume"] / vol20).shift(1)
    out["f_vr5"] = (d["volume"].rolling(5).mean() / vol20).shift(1)
    out["f_ret1"] = ret.shift(1) * 100
    out["f_ret5"] = (c / c.shift(5) - 1).shift(1) * 100
    out["f_ret20"] = (c / c.shift(20) - 1).shift(1) * 100
    out["f_range1"] = ((d["high"] - d["low"]) / c).shift(1) * 100
    out["f_amp_ratio"] = out["f_amp1"] / out["f_amp20"].replace(0, np.nan)
    out["f_atr_pct"] = (d["atr_pct"] if "atr_pct" in d.columns
                        else (d["high"] - d["low"]).rolling(14).mean() / c * 100).shift(1)
    rng = (d["high"] - d["low"]).replace(0, np.nan)
    out["f_close_pos"] = ((d["high"] - c) / rng).shift(1)
    out["f_vol_regime"] = out["f_amp5"] / out["f_amp20"].replace(0, np.nan)
    out["f_vp"] = (out["f_ret1"].abs() / out["f_vr1"].replace(0, np.nan))
    return out


# ==========================================================
# 模型 I/O
# ==========================================================
def load_model() -> dict | None:
    try:
        with open(MODEL_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_model(w_vol: np.ndarray, w_to: np.ndarray, meta: dict) -> None:
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "features": FEATURES,
            "w_vol": list(map(float, w_vol)),
            "w_to": list(map(float, w_to)),
            **meta,
        }, f, ensure_ascii=False, indent=2)


def fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])
    A = Xb.T @ Xb + np.eye(Xb.shape[1]) * ridge
    return np.linalg.solve(A, Xb.T @ y)


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])
    return Xb @ w


# ==========================================================
# 训练（用历史缓存）
# ==========================================================
def train_from_cache(codes: list[str], cfg: dict, log=print) -> bool:
    from data.fetcher import cache_get_hist_batch
    from engine.factors import add_indicators

    log(f"训练波动率模型：{len(codes)} 只 ...")
    px = cache_get_hist_batch(codes, cfg)
    rows = []
    for code, h in px.items():
        if h is None or len(h) < 80:
            continue
        try:
            ind = add_indicators(h)
        except Exception:
            continue
        f = feature_frame(ind)
        if f.empty:
            continue
        tgt_vol = (ind["amp"].shift(-1)).rename("vol_target")
        vol20 = ind["volume"].rolling(20).mean()
        tgt_to = (ind["volume"].shift(-1) / vol20).rename("to_target")
        block = pd.concat([ind["date"], f, tgt_vol, tgt_to], axis=1)
        block["code"] = code
        rows.append(block)

    if not rows:
        log("训练失败：无数据")
        return False
    panel = pd.concat(rows, ignore_index=True)
    panel = panel.dropna(subset=FEATURES + ["vol_target", "to_target"])
    if len(panel) < 5000:
        log(f"训练数据不足：{len(panel)} 行")
        return False

    # 截面 rank 标准化
    for c in FEATURES:
        panel[c] = panel.groupby("date")[c].rank(pct=True)

    X = panel[FEATURES].to_numpy(dtype=float)
    w_vol = fit(X, panel["vol_target"].to_numpy(dtype=float))
    w_to = fit(X, panel["to_target"].to_numpy(dtype=float))
    save_model(w_vol, w_to, {
        "trained_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_rows": int(len(panel)),
        "n_codes": int(panel["code"].nunique()),
    })
    log(f"模型已保存 {MODEL_PATH}（{len(panel)} 行 / {panel['code'].nunique()} 只）")
    return True


# ==========================================================
# 推理（盘中）
# ==========================================================
def predict_batch(panel_raw: pd.DataFrame, model: dict | None = None) -> pd.DataFrame:
    """对当前候选池预测次日振幅/换手

    参数:
        panel_raw: 需含 code + FEATURES 原始值（未标准化）
    返回:
        DataFrame[code, pred_vol, pred_to, vol_percentile]
    """
    model = model or load_model()
    if model is None or panel_raw is None or panel_raw.empty:
        return pd.DataFrame(columns=["code", "pred_vol", "pred_to"])

    df = panel_raw.copy()
    for c in FEATURES:
        if c not in df.columns:
            df[c] = np.nan
    df = df.dropna(subset=FEATURES)
    if df.empty:
        return pd.DataFrame(columns=["code", "pred_vol", "pred_to"])

    # 当日截面 rank 标准化（与训练一致）
    for c in FEATURES:
        df[c] = df[c].rank(pct=True)

    X = df[FEATURES].to_numpy(dtype=float)
    df["pred_vol"] = predict(np.array(model["w_vol"]), X)
    df["pred_to"] = predict(np.array(model["w_to"]), X)
    df["pred_vol"] = df["pred_vol"].clip(0, 30)
    df["pred_to"] = df["pred_to"].clip(0, 500)
    # 当日截面分位（0~1，高=波动预期高）
    df["vol_percentile"] = df["pred_vol"].rank(pct=True)
    return df[["code", "pred_vol", "pred_to", "vol_percentile"]]


def risk_tag(pred_vol: float, pct: float) -> tuple[str, str]:
    """把预测振幅转成可读的风险档位"""
    if pred_vol >= 8.0 or pct >= 0.90:
        return "高波动", "⚠️"
    if pred_vol >= 5.0 or pct >= 0.70:
        return "偏波动", "▲"
    if pred_vol <= 2.0 or pct <= 0.20:
        return "低波动", "▽"
    return "正常", "·"
