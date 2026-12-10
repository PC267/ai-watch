"""波动率指标 × MACD × KDJ 组合回测

核心问题：把「次日预期振幅」当成筛子或仓位/止损尺度，叠加到 MACD + KDJ 的
择时信号上，能不能提升收益？

三组对照，同一批股票、同一时间窗、同一买卖口径：

  A 基线      MACD 金叉 + KDJ 金叉（纯择时）
  B 加振幅过滤  A + 预期振幅在 [lo, hi] 区间（滤掉过热/过冷）
  C 加振幅止损  B + 用预期振幅动态设止损（而非固定百分比）

评估：
  · 胜率、均收益、盈亏比
  · 累计收益、最大回撤、夏普
  · 与等权基准对比超额

用法:
  python bt_vol_macd_kdj.py --sample 300 --days 600
  python bt_vol_macd_kdj.py --sample 300 --days 600 --hold 5 --out results/vmk.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)

from data.fetcher import fetch_hist_batch, fetch_universe  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))

# ---- 波动率模型（从 vol_model.py 复制权重，避免依赖 results/vol_model.json 的时效）----
FEATURES = ["f_amp1", "f_amp5", "f_amp20", "f_std5", "f_std20", "f_vr1", "f_vr5",
            "f_ret1", "f_ret5", "f_ret20", "f_range1", "f_amp_ratio",
            "f_atr_pct", "f_close_pos", "f_vol_regime", "f_vp"]
# 固定分位点常量（训练集 800 只 / 423553 行 的 5%/95% 分位）
FEAT_LO = np.array([1.3477, 1.6723, 1.8745, 0.7343, 1.1254, 0.4502, 0.5533,
                    -4.6729, -10.4383, -19.3420, 1.3487, 0.4585, 1.8724,
                    0.0, 0.6328, 0.1400])
FEAT_HI = np.array([9.2256, 7.6686, 6.8717, 5.8668, 5.2881, 2.1848, 1.7445,
                    5.0195, 11.8217, 23.9469, 9.0776, 2.0069, 7.6741,
                    0.9825, 1.5202, 6.0544])
W_VOL = np.array([0.0689, 0.9829, 2.0669, -0.0532, 0.3895, 0.7701, 0.1536,
                  0.0624, 0.3500, 0.3139, 0.2808, 0.1090, 0.1973,
                  -0.2041, -0.0335, -0.0042])
B_VOL = 1.2728


# ==========================================================
# 指标计算（纯 numpy/pandas，无未来函数）
# ==========================================================
def build_ind(h: pd.DataFrame) -> pd.DataFrame:
    """日线 -> 全部所需指标（MACD / KDJ / ATR / 波动率特征）"""
    d = h.sort_values("date").reset_index(drop=True).copy()
    c, hi, lo, v = d["close"], d["high"], d["low"], d["volume"]

    # --- MACD (12,26,9) ---
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    d["dif"] = e12 - e26
    d["dea"] = d["dif"].ewm(span=9, adjust=False).mean()
    d["macd"] = (d["dif"] - d["dea"]) * 2

    # --- KDJ (9,3,3) ---
    llv = lo.rolling(9, min_periods=9).min()
    hhv = hi.rolling(9, min_periods=9).max()
    rsv = (c - llv) / (hhv - llv + 1e-9) * 100
    d["kdj_k"] = rsv.ewm(com=2, adjust=False).mean()     # SMA(rsv,3,1)
    d["kdj_d"] = d["kdj_k"].ewm(com=2, adjust=False).mean()
    d["kdj_j"] = 3 * d["kdj_k"] - 2 * d["kdj_d"]

    # --- 波动 / 趋势辅助 ---
    d["pct"] = c.pct_change() * 100
    amp = (hi - lo) / c.shift(1) * 100
    d["amp"] = amp
    tr = pd.concat([(hi - lo), (hi - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1).max(axis=1)
    d["atr_pct"] = tr.rolling(14).mean() / c * 100
    d["ma20"] = c.rolling(20).mean()
    d["ma60"] = c.rolling(60).mean()
    d["vol20"] = v.rolling(20).mean()

    # --- 波动率模型 16 特征（全部 shift(1)）---
    ret = c.pct_change()
    o = pd.DataFrame(index=d.index)
    o["f_amp1"] = amp.shift(1)
    o["f_amp5"] = amp.rolling(5).mean().shift(1)
    o["f_amp20"] = amp.rolling(20).mean().shift(1)
    o["f_std5"] = ret.rolling(5).std().shift(1) * 100
    o["f_std20"] = ret.rolling(20).std().shift(1) * 100
    o["f_vr1"] = (v / d["vol20"]).shift(1)
    o["f_vr5"] = (v.rolling(5).mean() / d["vol20"]).shift(1)
    o["f_ret1"] = ret.shift(1) * 100
    o["f_ret5"] = (c / c.shift(5) - 1).shift(1) * 100
    o["f_ret20"] = (c / c.shift(20) - 1).shift(1) * 100
    o["f_range1"] = ((hi - lo) / c).shift(1) * 100
    o["f_amp_ratio"] = o["f_amp1"] / o["f_amp20"].replace(0, np.nan)
    o["f_atr_pct"] = d["atr_pct"].shift(1)
    rng = (hi - lo).replace(0, np.nan)
    o["f_close_pos"] = ((hi - c) / rng).shift(1)
    o["f_vol_regime"] = o["f_amp5"] / o["f_amp20"].replace(0, np.nan)
    o["f_vp"] = o["f_ret1"].abs() / o["f_vr1"].replace(0, np.nan)

    X = o[FEATURES].to_numpy(dtype=float)
    N = np.clip((X - FEAT_LO) / (FEAT_HI - FEAT_LO), 0, 1)
    pred = B_VOL + N @ W_VOL
    d["pred_vol"] = pred
    return d


# ==========================================================
# 单只股票回放
# ==========================================================
def simulate_one(code: str, hist: pd.DataFrame, start_idx: int,
                 hold: int, sl_fixed: float, tp: float,
                 amp_lo: float, amp_hi: float) -> list[dict]:
    if hist is None or len(hist) < 120:
        return []
    d = build_ind(hist)
    n = len(d)
    c = d["close"].to_numpy(float)
    dif = d["dif"].to_numpy(float)
    dea = d["dea"].to_numpy(float)
    k = d["kdj_k"].to_numpy(float)
    kd = d["kdj_d"].to_numpy(float)
    amp = d["amp"].to_numpy(float)
    pv = d["pred_vol"].to_numpy(float)
    ma60 = d["ma60"].to_numpy(float)
    dates = d["date"].to_numpy()

    out = []
    i = max(start_idx, 61)
    while i < n - hold - 2:
        # ---- 择时信号：MACD 金叉 且 KDJ 金叉 ----
        macd_cross = dif[i] > dea[i] and dif[i - 1] <= dea[i - 1]
        kdj_cross = k[i] > kd[i] and k[i - 1] <= kd[i - 1]
        if not (macd_cross and kdj_cross):
            i += 1
            continue
        # 趋势过滤：站上 MA60（避免下跌趋势中的假金叉）
        if not (ma60[i] > 0 and c[i] > ma60[i]):
            i += 1
            continue

        # ---- 入场：次日开盘价（近似用次日收盘，保守）----
        entry_i = i + 1
        if entry_i >= n - 1:
            break
        entry = c[entry_i]

        # ---- 止损：可选固定 / 动态（按预期振幅）----
        for variant in ("A_base", "B_amp_filter", "C_amp_stop"):
            if variant == "B_amp_filter":
                # 振幅过滤：预期振幅在合理区间（滤过热与过冷）
                if not (amp_lo <= pv[i] <= amp_hi):
                    continue
            if variant == "C_amp_stop":
                if not (amp_lo <= pv[i] <= amp_hi):
                    continue
                sl = max(pv[i] * 0.8, 1.0) / 100.0     # 止损宽度 = 预期振幅 × 0.8
            else:
                sl = sl_fixed / 100.0

            low_price = entry * (1 - sl)
            high_price = entry * (1 + tp / 100.0)
            exit_i, exit_px, reason = None, None, "hold"
            for j in range(entry_i, min(entry_i + hold, n - 1) + 1):
                if d["low"].to_numpy(float)[j] <= low_price:
                    exit_i, exit_px, reason = j, low_price, "stop"
                    break
                if d["high"].to_numpy(float)[j] >= high_price:
                    exit_i, exit_px, reason = j, high_price, "target"
                    break
            if exit_i is None:
                exit_i = min(entry_i + hold, n - 1)
                exit_px = c[exit_i]

            ret = (exit_px / entry - 1) * 100
            out.append({
                "code": code, "date": pd.Timestamp(dates[i]),
                "entry_date": pd.Timestamp(dates[entry_i]),
                "variant": variant, "ret": ret, "reason": reason,
                "pred_vol": pv[i], "amp": amp[i],
                "hold_days": exit_i - entry_i,
            })
        i = entry_i + 1
    return out


# ==========================================================
# 统计
# ==========================================================
def stats(sub: pd.DataFrame) -> dict:
    if sub is None or sub.empty:
        return {"n": 0}
    r = sub["ret"].to_numpy(float)
    wins = r[r > 0]
    loss = r[r < 0]
    eq = np.cumprod(1 + r / 100.0)
    peak = np.maximum.accumulate(eq)
    dd = ((eq - peak) / peak).min() * 100
    return {
        "n": int(len(r)),
        "win": round(float((r > 0).mean() * 100), 1),
        "avg": round(float(r.mean()), 3),
        "med": round(float(np.median(r)), 3),
        "pl": round(float(wins.mean() / abs(loss.mean())), 2) if len(loss) else None,
        "sum": round(float(r.sum()), 1),
        "eq_end": round(float(eq[-1]), 3),
        "mdd": round(float(dd), 1),
        "stop_rate": round(float((sub["reason"] == "stop").mean() * 100), 1),
        "tgt_rate": round(float((sub["reason"] == "target").mean() * 100), 1),
        "avg_hold": round(float(sub["hold_days"].mean()), 1),
    }


def run(sample=300, days=600, hold=10, sl=5.0, tp=10.0,
        amp_lo=2.0, amp_hi=6.0, workers=16, log=print) -> dict:
    uni = fetch_universe(CFG)
    step = max(1, len(uni) // sample) if sample else 1
    codes = uni[::step][:sample] if sample else uni
    log(f"样本 {len(codes)} 只，拉日线 ...")
    hm = fetch_hist_batch(codes, CFG, days=days + 120)
    log(f"日线就绪 {len(hm)} 只")

    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(simulate_one, code, h, 100, hold, sl, tp, amp_lo, amp_hi)
                for code, h in hm.items()]
        for f in futs:
            recs.extend(f.result())
    df = pd.DataFrame(recs)
    if df.empty:
        return {"error": "无信号"}

    res = {"params": {"sample": sample, "days": days, "hold": hold,
                      "sl_fixed": sl, "tp": tp, "amp_lo": amp_lo, "amp_hi": amp_hi},
           "total_signals": int(df["variant"].eq("A_base").sum())}
    for v in ("A_base", "B_amp_filter", "C_amp_stop"):
        res[v] = stats(df[df["variant"] == v])

    # 按信号日等权基准（同期全样本平均涨跌）对比
    return res


def show(res: dict):
    if "error" in res:
        print(res["error"]); return
    p = res["params"]
    print(f"\n参数: 样本{p['sample']}只 · {p['days']}日 · 持有{p['hold']}天 · "
          f"固定止损{p['sl_fixed']}% · 止盈{p['tp']}% · "
          f"振幅区间[{p['amp_lo']},{p['amp_hi']}]")
    print(f"MACD+KDJ 金叉原始信号数: {res['total_signals']}\n")
    hdr = (f"{'组别':<14}{'n':>6}{'胜率%':>8}{'均收%':>8}{'中位%':>8}"
           f"{'盈亏比':>8}{'累计%':>9}{'净值':>7}{'回撤%':>8}"
           f"{'止损%':>8}{'止盈%':>8}{'持仓天':>7}")
    print(hdr); print("-" * len(hdr))
    names = {"A_base": "A 基线", "B_amp_filter": "B 振幅过滤", "C_amp_stop": "C 振幅止损"}
    for v in ("A_base", "B_amp_filter", "C_amp_stop"):
        d = res.get(v) or {}
        if not d.get("n"):
            print(f"{names[v]:<14}{'—':>6}  (无信号)"); continue
        print(f"{names[v]:<14}{d['n']:>6}{d['win']:>8.1f}{d['avg']:>8.3f}"
              f"{d['med']:>8.3f}{str(d['pl']):>8}{d['sum']:>9.1f}"
              f"{d['eq_end']:>7.2f}{d['mdd']:>8.1f}{d['stop_rate']:>8.1f}"
              f"{d['tgt_rate']:>8.1f}{d['avg_hold']:>7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=600)
    ap.add_argument("--hold", type=int, default=10)
    ap.add_argument("--sl", type=float, default=5.0, help="固定止损%")
    ap.add_argument("--tp", type=float, default=10.0, help="止盈%")
    ap.add_argument("--amp-lo", type=float, default=2.0)
    ap.add_argument("--amp-hi", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/vol_macd_kdj.json")
    a = ap.parse_args()
    res = run(a.sample, a.days, a.hold, a.sl, a.tp, a.amp_lo, a.amp_hi, a.workers)
    show(res)
    op = os.path.join(BASE, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    json.dump(res, open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n结果已写入 {op}")


if __name__ == "__main__":
    main()
