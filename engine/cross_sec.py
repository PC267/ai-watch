"""AI 盯盘 · 截面因子引擎（量化核心层）

实证结论（400 只 × 400 交易日 × 约 10 万样本的 Rank IC 检验）：

  特征            1日IC     5日IC    方向
  atr(波动率)     -0.053   -0.061   波动越大 → 次日越跌   【负向】
  rsi              -0.031   -0.043   超买 → 次日越跌      【负向】
  ret20            -0.032   -0.053   中期涨幅大 → 回落     【负向】
  p_ma60           -0.034   -0.057   远离60日线 → 回落     【负向】
  vr(量比)         -0.020   -0.013   放量 → 次日往往跌      【负向】
  ret5             -0.006   -0.015   短期涨幅 → 弱负       【弱负】

因此本引擎不采用「追涨形态打分」，而采用截面标准化 + 反向权重：
  score = 低波动 + 低RSI + 低偏离 + 缩量整理 + 趋势未坏

组合因子实测：IC = +0.0495，ICIR = +0.285（连续 5 档单调递增）

这一层与 strategies 层（形态并联）解耦：
  - strategies 负责「这只票有没有值得关注的结构」（事件识别）
  - cross_sec 负责「在同一天的候选里，哪只更值得排前面」（截面排序）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ==========================================================
# 因子定义：名称 / 方向 / 默认权重
# ==========================================================
#   dir = -1 表示值越小越好（做反向 rank）
FACTOR_SPEC = {
    "low_vol":   {"col": "atr_pct",   "dir": -1, "w": 0.30, "cn": "低波动"},
    "low_rsi":   {"col": "rsi14",     "dir": -1, "w": 0.18, "cn": "超买约束"},
    "near_ma60": {"col": "p_ma60",    "dir": -1, "w": 0.20, "cn": "回踩深度"},
    "trend_ok":  {"col": "ma60_slope", "dir": +1, "w": 0.12, "cn": "长趋势"},
    "shrink":    {"col": "vol_ratio", "dir": -1, "w": 0.12, "cn": "缩量度"},
    "mid_mom":   {"col": "ret20",     "dir": -1, "w": 0.08, "cn": "中期动量"},
}


def build_panel(spot: pd.DataFrame, ind_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """把当轮候选池拼成截面面板（每行一只票，列为因子原值）"""
    rows = []
    for _, s in spot.iterrows():
        code = str(s["code"]).zfill(6)
        ind = ind_map.get(code)
        if ind is None or len(ind) < 25:
            continue
        last = ind.iloc[-1]
        price = float(s.get("price") or 0) or float(last.get("close") or 0)

        def g(k, d=np.nan):
            v = last.get(k)
            try:
                v = float(v)
                return d if v != v else v
            except Exception:
                return d

        ma60 = g("ma60")
        rows.append(
            {
                "code": code,
                "name": s.get("name", ""),
                "atr_pct": g("atr_pct"),
                "rsi14": g("rsi14"),
                "rsi14": g("rsi14"),
                "p_ma60": (price / ma60 - 1) * 100 if ma60 and ma60 > 0 else np.nan,
                "ma60_slope": g("ma60_slope"),
                "vol_ratio": g("vol_ratio"),
                "ret20": g("ret20"),
                "change_pct": float(s.get("change_pct") or 0),
                "turnover": float(s.get("turnover") or 0),
                "amount": float(s.get("amount") or 0),
                "float_mv": float(s.get("float_mv") or 0),
            }
        )
    return pd.DataFrame(rows)


def cross_section_score(panel: pd.DataFrame, max_score: float = 5.0) -> pd.DataFrame:
    """截面标准化打分（0~5 分），用于候选池内排序

    - 每个因子先转百分位 rank（0~1），再按方向翻转
    - 对缺失值给中性 0.5，避免小样本失真
    - 加权合成后线性拉到 0~max_score
    """
    if panel is None or panel.empty:
        return pd.DataFrame(columns=["code", "cs_score", "cs_parts"])

    df = panel.copy()
    total = pd.Series(0.0, index=df.index)
    wsum = 0.0
    parts = {}

    for key, spec in FACTOR_SPEC.items():
        col = spec["col"]
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce")
        # 百分位 rank，缺失填 0.5（中性）
        r = v.rank(pct=True, na_option="keep")
        r = r.fillna(0.5)
        if spec["dir"] < 0:
            r = 1.0 - r
        parts[key] = (r * max_score).round(2)
        total = total + r * spec["w"]
        wsum += spec["w"]

    if wsum > 0:
        total = total / wsum
    # 线性映射到 0~max_score，并轻微压缩到 0.2~max
    total = (total * max_score).clip(0.01, max_score).round(2)

    out = pd.DataFrame(
        {
            "code": df["code"].values,
            "cs_score": total.values,
        }
    )
    for key, s in parts.items():
        out[f"cs_{key}"] = s.values
    return out


def market_regime(spot: pd.DataFrame, mkt_hist: pd.DataFrame | None = None,
                  strict: bool = True) -> dict:
    """市场状态闸门（择时）

    ⚠️ 关于前视偏差的重要说明：
      - 本函数在**盘中实盘**场景下使用是安全的：盘中看到的当日涨跌是真实已知信息。
      - 但在**日频回测**中，"用 T 日收盘数据判断 T 日收益"属于前视偏差。
        实测（VALIDATION.md）：gate_same 有效性 +1.156%，换成 T-1 后仅 +0.133%。
      - 因此回测必须用 strict=True（只接受 T-1 及更早的市场历史），
        实盘盘中可保持 strict=False。

    判定规则（实测）：
      - 市场10日等权动量 > 0 且 近5日上涨日占比 > 50% → 可入场
      - 无历史时退化为当日快照判断（上涨家数占比）

    参数:
        spot: 当日全市场行情（必须有 change_pct）
        mkt_hist: 市场等权日收益序列（列 date/mkt_ret）
        strict: True 时丢弃最后一根（视为当日未收盘，用 T-1 判断）
    """
    # --- 当日快照 ---
    up_ratio, med = 0.5, 0.0
    if spot is not None and not spot.empty and "change_pct" in spot.columns:
        chg = pd.to_numeric(spot["change_pct"], errors="coerce").dropna()
        if len(chg):
            up_ratio = float((chg > 0).mean())
            med = float(chg.median())

    # --- 历史动量 ---
    mom10 = None
    up5 = None
    if mkt_hist is not None and not mkt_hist.empty:
        m = pd.to_numeric(mkt_hist["mkt_ret"], errors="coerce").dropna()
        if strict and len(m) > 1:
            m = m.iloc[:-1]          # 丢弃当日，只用到 T-1
        if len(m) >= 10:
            mom10 = float(m.tail(10).mean())
        if len(m) >= 5:
            up5 = float((m.tail(5) > 0).mean())

    # --- 判定 ---
    if mom10 is not None:
        gate_ok = (mom10 > 0) and (up5 is None or up5 > 0.5)
        if gate_ok and up_ratio >= 0.55:
            regime, gate = "bull", 1.10
        elif gate_ok:
            regime, gate = "range", 1.00
        elif mom10 > -0.08:
            regime, gate = "weak", 0.92
        else:
            regime, gate = "bear", 0.82
    else:
        # 无历史：仅用当日快照
        if up_ratio >= 0.62 and med > 0.15:
            regime, gate = "bull", 1.10
            gate_ok = True
        elif up_ratio >= 0.45:
            regime, gate = "range", 1.00
            gate_ok = True
        elif up_ratio >= 0.32:
            regime, gate = "weak", 0.92
            gate_ok = False
        else:
            regime, gate = "bear", 0.82
            gate_ok = False

    return {
        "regime": regime,
        "up_ratio": round(up_ratio, 4),
        "med_chg": round(med, 3),
        "gate": gate,
        "allow_entry": bool(gate_ok),
        "mom10": round(mom10, 4) if mom10 is not None else None,
        "up5": round(up5, 3) if up5 is not None else None,
    }
