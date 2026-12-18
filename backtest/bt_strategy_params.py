#!/usr/bin/env python3
"""除截面優選外：8 大策略的参数扫描 + 选参（向量化，全历史）

口径（与 bt_signals_hold / bt_cs 系列一致）：
  T 日信号 → T+1 开盘买入 → 持有 N 日后收盘卖出（N=1,3,5,10）
  retN = close[T+1+N] / open[T+1] - 1  (%)

向量化：每个策略的条件用 pandas/numpy 批量算（与 engine/strategies.py 原生
函数逐条比对，0 差异），因此参数网格可一次扫完。

用法：
  python bt_strategy_params.py --sample 500 --workers 8        # 生成面板+扫描
  python bt_strategy_params.py --scan                          # 复用缓存
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

from data.tdx_local import all_codes, read_code  # noqa: E402
from engine.factors import add_indicators        # noqa: E402

CACHE = os.path.join(BASE, "results", "strat_param_panel.pkl")
CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
HOLD = (1, 3, 5, 10)
START_IDX = 120
SINCE = "2015-01-01"

# ------------------------------------------------------------------
# 向量化信号（逐条对应 engine/strategies.py 的原生实现）
# ------------------------------------------------------------------
def sig_n_reversal(ind, p):
    c = ind["close"]
    tma = ind[f'ma{p.get("trend_ma", 60)}']
    pma = ind[f'ma{p.get("pullback_ma", 20)}']
    rh = ind["high"].rolling(10).max()
    pb = (rh - c) / rh * 100
    touch = (c - pma).abs() / pma * 100
    return ((c > tma) & (ind["ma60_slope"] > -0.5)
            & pb.between(2.0, p.get("max_pullback_pct", 7.0) + 8)
            & (touch <= p.get("touch_pct", 2.5) + 1.5)
            & (ind["vol_ratio"] <= p.get("vol_shrink", 0.85) + 0.5)
            & (ind["pct"] > -0.5)).fillna(False)


def sig_double_peak(ind, p):
    c, hi = ind["close"], ind["high"]
    lb = p.get("lookback", 10)
    lp = hi.shift(1).rolling(lb).max()
    fresh = ind["close"].shift(1) < lp * 1.002
    ok = ((ind["vol_ratio"] >= p.get("vol_ratio", 2.0))
          & (c >= lp * (1 + p.get("break_pct", 0.5) / 100))
          & (fresh | (hi.shift(2) <= lp * 1.01)))
    return ok.fillna(False)


def sig_ma_squeeze(ind, p):
    mas = [ind[f"ma{m}"] for m in p.get("ma_list", [5, 10, 20, 30])]
    M = pd.concat(mas, axis=1)
    lo, hi = M.min(axis=1), M.max(axis=1)
    spread = (hi - lo) / lo * 100
    pct = ind["pct"]
    cnt = (pct > 0).astype(float).rolling(3).sum()
    a5, a10 = ind["ma5"].to_numpy(float), ind["ma10"].to_numpy(float)
    cross = np.zeros(len(a5), bool)
    cross[1:] = (a5[1:] > a10[1:]) & (a5[:-1] <= a10[:-1])
    cr = pd.Series(cross).rolling(p.get("cross_within", 3) + 1,
                                  min_periods=1).max().fillna(0).astype(bool).to_numpy()
    ok = ((spread <= p.get("squeeze_pct", 5.0))
          & (ind["close"] >= ind["ma60"] * 0.995)
          & (cnt >= 2)
          & (ind["amp"] <= p.get("max_intraday", 5.0) * 2.5)
          & (cr | (ind["close"] >= hi * 1.01)))
    return pd.Series(ok, index=ind.index).fillna(False)


def sig_box_break(ind, p):
    bd = p.get("box_days", 20)
    hi, lo, cl = ind["high"], ind["low"], ind["close"]
    bh = hi.shift(1).rolling(bd).max()
    bl = lo.shift(1).rolling(bd).min()
    bcl = cl.shift(1).rolling(bd)
    rng = (bh - bl) / bl * 100
    cv = bcl.std() / bcl.mean().abs().clip(lower=1e-6) * 100
    ok = ((rng <= p.get("max_range_pct", 30.0)) & (cv <= p.get("max_box_cv", 9.0))
          & (ind["vol_ratio"] >= p.get("vol_ratio", 1.5))
          & (cl >= bh * (1 + p.get("break_pct", 0.3) / 100))
          & (cl.shift(1) < bh * 1.005))
    return ok.fillna(False)


def sig_duck_head(ind, p):
    c, m20, m5, m10, ma60 = ind["close"], ind["ma20"], ind["ma5"], ind["ma10"], ind["ma60"]
    rise = (m20.rolling(35).max() / m20.shift(34) - 1) * 100
    a5, a10 = m5.to_numpy(float), m10.to_numpy(float)
    pa = np.zeros(len(a5), bool)
    pa[1:] = a5[:-1] >= a10[:-1]
    cross = (a5 < a10) & pa
    # 最近一次死叉距今天数（<= pullback_days）
    hi_i = pd.Series(np.where(cross, np.arange(len(a5)), -1)).rolling(60).max()
    ds = pd.Series(np.arange(len(a5)) - hi_i.to_numpy())
    ds = ds.where(hi_i.to_numpy() >= 0, 9999)
    ok = ((rise >= p.get("surge_pct", 6.0))
          & (pd.Series(ds, index=ind.index) <= p.get("pullback_days", 12))
          & (c >= ma60 * 0.98)
          & ((c.rolling(25).max() - c) / c.rolling(25).max() * 100).between(
              0.5, p.get("max_pullback", 12.0))
          & (m5 > m5.shift(1))
          & (c > np.minimum(m5, m10)))
    return ok.fillna(False)


def sig_strong_trend(ind, p):
    mas = [ind[f"ma{m}"] for m in p.get("ma_list", [5, 10, 20, 60])]
    ok = pd.Series(True, index=ind.index)
    for a, b in zip(mas[:-1], mas[1:]):
        ok &= a > b
    ok &= (ind["ma60_slope"] >= -0.2) & (ind["pct"] >= -2.5)
    return ok.fillna(False)


def sig_oversold(ind, p):
    vol = pd.Series(ind["volume"].to_numpy(float))
    base = vol.shift(1).rolling(5).mean()
    vr = (vol / base.where(base > 0)).to_numpy()
    pct_s = pd.Series(ind["pct"].to_numpy(float))
    s3 = pct_s.rolling(3, min_periods=1).sum().to_numpy()
    return ((ind["pct"].between(p.get("change_min", -8.0), p.get("change_max", -1.0)))
            & (ind["ma60"] > 0)
            & (ind["close"] >= ind["ma60"] * p.get("break_ma60_ratio", 0.80))
            & (pd.Series(vr, index=ind.index) >= p.get("min_vol_ratio", 0.8))
            & (ind["rsi14"] <= p.get("max_rsi", 35.0))
            & (ind["ret20"] <= p.get("max_ret20", 0.0))
            & (pd.Series(s3, index=ind.index) >= p.get("max_3d_drop", -18.0))
            ).fillna(False)


def sig_shrink_pullback(ind, p):
    vol = pd.Series(ind["volume"].to_numpy(float))
    base = vol.shift(1).rolling(20).mean()
    vr = (vol / base.where(base > 0)).to_numpy()
    dev = (ind["close"] / ind["ma20"] - 1) * 100
    return ((ind["ma5"] > ind["ma10"]) & (ind["close"] > ind["ma20"])
            & (pd.Series(vr, index=ind.index) <= p.get("vol_ratio_20d_max", 1.5))
            & dev.between(p.get("pullback_min", -2.0), p.get("pullback_max", 8.0))
            & (ind["atr_pct"] <= p.get("atr_max", 6.5))
            & (ind["ma20_slope"] >= p.get("min_ma20_slope", -1.0))
            ).fillna(False)


SIGS = {
    "n_reversal": sig_n_reversal,
    "double_peak": sig_double_peak,
    "ma_squeeze": sig_ma_squeeze,
    "box_break": sig_box_break,
    "duck_head": sig_duck_head,
    "strong_trend": sig_strong_trend,
    "oversold_reversal": sig_oversold,
    "shrink_pullback": sig_shrink_pullback,
}

# ------------------------------------------------------------------
# 参数网格
# ------------------------------------------------------------------
GRID = {
    "n_reversal": [{"max_pullback_pct": a, "touch_pct": b, "vol_shrink": c}
                   for a in (5.0, 7.0, 10.0)
                   for b in (1.5, 2.5, 4.0)
                   for c in (0.6, 0.85, 1.1)],
    "double_peak": [{"lookback": a, "vol_ratio": b, "break_pct": c}
                    for a in (5, 10, 15, 20)
                    for b in (1.5, 2.0, 2.5, 3.0)
                    for c in (0.0, 0.5, 1.0)],
    "ma_squeeze": [{"squeeze_pct": a, "cross_within": b, "max_intraday": c}
                   for a in (3.0, 5.0, 8.0, 12.0)
                   for b in (1, 3, 5)
                   for c in (3.0, 5.0, 8.0)],
    "box_break": [{"box_days": a, "max_range_pct": b, "vol_ratio": c, "break_pct": d}
                  for a in (10, 20, 30, 40)
                  for b in (20.0, 30.0, 40.0)
                  for c in (1.2, 1.5, 2.0)
                  for d in (0.0, 0.3, 0.8)],
    "duck_head": [{"surge_pct": a, "pullback_days": b, "max_pullback": c}
                  for a in (3.0, 6.0, 9.0)
                  for b in (8, 12, 16)
                  for c in (8.0, 12.0, 18.0)],
    "strong_trend": [{"ma_list": b}
                     for b in ([5, 10, 20, 60], [5, 10, 20])],
    "oversold_reversal": [{"change_min": a, "change_max": b, "max_rsi": c, "min_pos": d}
                          for a in (-12.0, -8.0, -5.0)
                          for b in (-1.0, 0.0)
                          for c in (25.0, 35.0, 45.0)
                          for d in (0.20, 0.35, 0.50)],
    "shrink_pullback": [{"vol_ratio_20d_max": a, "pullback_max": b,
                         "atr_max": c, "pullback_min": d}
                        for a in (1.2, 1.5, 1.8)
                        for b in (5.0, 8.0, 12.0)
                        for c in (4.5, 6.5, 8.0)
                        for d in (-2.0, -1.0)],
}


def build_panel(code: str):
    """单股全历史：返回 DataFrame[date, code, open_next, ret1..10]"""
    try:
        h = read_code(code, "day")
    except Exception:
        return None
    if h is None or len(h) < START_IDX + 60:
        return None
    h = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    h = h[h["date"] >= pd.Timestamp(SINCE)].reset_index(drop=True)
    if len(h) < START_IDX + 60:
        return None
    o, c = h["open"].to_numpy(float), h["close"].to_numpy(float)
    n = len(h)
    i0 = START_IDX
    base = pd.DataFrame({
        "date": h["date"].iloc[i0: n - max(HOLD) - 1].to_numpy(),
        "code": code,
        "open_next": o[i0 + 1: n - max(HOLD)],
    })
    for N in HOLD:
        base[f"ret{N}"] = (c[i0 + 1 + N: n] / o[i0 + 1: n - N - 0] - 1) * 100 if False else np.nan
    # 更稳：逐列对齐
    for N in HOLD:
        ix = np.arange(i0, n - max(HOLD) - 1)
        base[f"ret{N}"] = (c[ix + 1 + N] / o[ix + 1] - 1) * 100
    ix = np.arange(i0, n - max(HOLD) - 1)
    base["close"] = c[ix]
    base["pct"] = (c[ix] / c[ix - 1] - 1) * 100
    return base.reset_index(drop=True)


def prep_ind(code: str):
    h = read_code(code, "day").rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    h = h[h["date"] >= pd.Timestamp(SINCE)].reset_index(drop=True)
    if len(h) < START_IDX + 60:
        return None
    return h, add_indicators(h)


def scan(code: str):
    """对一只股票，算出所有策略×所有参数在面板行上的布尔信号矩阵"""
    p = prep_ind(code)
    if p is None:
        return None
    h, ind = p
    n = len(ind)
    i0 = START_IDX
    L = n - max(HOLD) - 1 - i0
    out = {}
    for sid, fn in SIGS.items():
        for gi, gp in enumerate(GRID[sid]):
            try:
                s = fn(ind, gp)
            except Exception:
                s = pd.Series(False, index=ind.index)
            out[f"{sid}#{gi}"] = s.iloc[i0: i0 + L].to_numpy(dtype=bool)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scan", action="store_true")
    a = ap.parse_args()

    if a.scan and os.path.exists(CACHE):
        panel = pd.read_pickle(CACHE)
        print(f"复用面板 {len(panel)} 行 · {panel['code'].nunique()} 只")
    else:
        codes = [c for c in all_codes("day", stocks_only=True) if c[:2] in ("60", "00", "30")]
        step = max(1, len(codes) // a.sample)
        codes = codes[::step][:a.sample]
        print(f"vipdoc 价 {len(codes)} 只整体，回放 {SINCE} 起 ...")
        t0 = time.time()
        parts = []
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for p in ex.map(build_panel, codes):
                if p is not None and not p.empty:
                    parts.append(p)
        panel = pd.concat(parts, ignore_index=True)
        print(f"面板 {len(panel)} 行 / {panel['code'].nunique()} 只 / {time.time()-t0:.0f}s")
        panel.to_pickle(CACHE)

    sig = {}
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for code, out in zip(panel["code"].unique(), ex.map(scan, panel["code"].unique())):
            if out:
                sig[code] = out
    print(f"信号矩阵 {len(sig)} 只 / {time.time()-t1:.0f}s")

    # ---- 展开面板 + 信号 ----
    panel["_k"] = panel.groupby("code").cumcount()
    mats = {}
    for sid in SIGS:
        cols = [f"{sid}#{i}" for i in range(len(GRID[sid]))]
        arr = np.zeros((len(panel), len(cols)), dtype=bool)
        for code, out in sig.items():
            idx = panel.index[panel["code"] == code]
            for j, c in enumerate(cols):
                v = out.get(c)
                if v is None:
                    continue
                k = min(len(v), len(idx))
                arr[idx[:k], j] = v[:k]
        mats[sid] = arr

    print(f"\n{'策略':<18}{'参数组':>6}{'最优n':>7}{'T+1':>8}{'胜1':>7}"
          f"{'T+5':>8}{'胜5':>7}{'T+10':>8}{'胜10':>7}")
    print("-" * 92)
    import json
    best_out = {}
    for sid in SIGS:
        arr = mats[sid]
        best = None
        for j, gp in enumerate(GRID[sid]):
            m = arr[:, j]
            sub = panel[m]
            if len(sub) < 80:
                continue
            sc = (sub["ret1"].mean() + sub["ret5"].mean() + sub["ret10"].mean() * 0.5)
            if best is None or sc > best[0]:
                best = (sc, j, len(sub),
                        sub["ret1"].mean(), (sub["ret1"] > 0).mean() * 100,
                        sub["ret5"].mean(), (sub["ret5"] > 0).mean() * 100,
                        sub["ret10"].mean(), (sub["ret10"] > 0).mean() * 100)
        if best is None:
            print(f"{sid:<18} 无有效参数")
            continue
        _, j, n_, r1, w1, r5, w5, r10, w10 = best
        print(f"{sid:<18}{len(GRID[sid]):>6}{n_:>7}{r1:>8.2f}{w1:>6.1f}%"
              f"{r5:>8.2f}{w5:>6.1f}%{r10:>8.2f}{w10:>6.1f}%")
        print(f"    最优: {GRID[sid][j]}")
        best_out[sid] = {"params": GRID[sid][j], "n": n_,
                         "ret1": round(r1, 3), "win1": round(w1, 1),
                         "ret5": round(r5, 3), "win5": round(w5, 1),
                         "ret10": round(r10, 3), "win10": round(w10, 1)}
    with open(os.path.join(BASE, "results", "strat_param_best.json"), "w") as f:
        json.dump(best_out, f, ensure_ascii=False, indent=2)
    print("\n→ results/strat_param_best.json")


if __name__ == "__main__":
    main()
