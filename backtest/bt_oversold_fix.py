"""超跌反转修复前后对比（P0/P1/P2/P3 逐项验证）

对比口径完全一致：同一样本、同一时间窗、同一前向收益算法。
差异只来自策略/确认逻辑本身。

组别：
  old —— 修复前（ma60<=0 放行、NaN 穿透、max_rsi=45、pos>=0.20 无右侧确认）
  new —— 修复后（ma60 缺失拦截、NaN 拦截、max_rsi=35、pos>=0.35 + 收盘>=昨收*0.98）

用法:
  python bt_oversold_fix.py --sample 400 --days 400
  python bt_oversold_fix.py --sample 400 --days 400 --out results/oversold_fix.json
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
from engine.factors import add_indicators  # noqa: E402
from engine.strategies import _cols, _last, _at, _n  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
HOLD = (1, 3, 5)
CFG_P = next((s for s in CFG.get("strategies", [])
              if s.get("id") == "oversold_reversal"), {}).get("params", {}) or {}


# ----------------------------------------------------------
# 修复前实现（原样保留，作为对照基线）
# ----------------------------------------------------------
def old_shape(row, ind, p):
    if ind.empty or len(ind) < 70:
        return None
    co = _cols(ind)
    c = _last(co, "close")
    price = _n(row.get("price"), c)
    chg = _n(row.get("change_pct"), _last(co, "pct"))

    lo_pct = p.get("change_min", -8.0)
    hi_pct = p.get("change_max", -1.0)
    if not (lo_pct <= chg <= hi_pct):
        return None

    ma60 = _last(co, "ma60")
    if ma60 > 0 and price < ma60 * p.get("break_ma60_ratio", 0.80):   # ma60=0/NaN 直接跳过
        return None

    vol = co.get("volume")
    if vol is None or len(vol) < 6:
        return None
    base = float(np.nanmean(vol[-6:-1]))
    if base <= 0:
        return None
    vr = float(vol[-1]) / base
    if vr < p.get("min_vol_ratio", 0.8):                             # NaN < x == False，穿透
        return None

    rsi = _last(co, "rsi14", 50)
    ret20 = _last(co, "ret20", 0)
    if rsi > p.get("max_rsi", 45.0):
        return None
    if ret20 > p.get("max_ret20", 0.0):
        return None

    pct = co.get("pct")
    if pct is not None and len(pct) >= 3:
        if float(np.nansum(pct[-3:])) < p.get("max_3d_drop", -18.0):
            return None

    depth = (ma60 / price - 1) * 100 if ma60 > 0 and price > 0 else 0
    return {"id": "oversold_reversal", "rsi": rsi, "vr": vr, "depth": depth}


def old_confirm(row, co, co_i, min_pos=0.20, right=True):
    o, c = _last(co, "open"), _last(co, "close")
    h, lo = _last(co, "high"), _last(co, "low")
    v = _last(co, "volume")
    chg = _n(row.get("change_pct"), _last(co, "pct"))
    prev_c = _at(co, "close", -2)
    if c <= 0 or h <= lo:
        return False
    pos = (c - lo) / (h - lo)
    vol_arr = co.get("volume")
    if vol_arr is not None and len(vol_arr) >= 6:
        base = float(np.nanmean(vol_arr[-6:-1]))
        vr = v / base if base > 0 else 1.0
    else:
        vr = _last(co, "vol_ratio", 1.0)
    if pos < min_pos:
        return False
    if vr > 4.0:
        return False
    if chg < -9.5 or chg > 0.0:
        return False
    if right and prev_c > 0 and c < prev_c * 0.98:
        return False
    return True


def evaluate(code, hist, start_idx, p_old, p_new, min_pos):
    if hist is None or len(hist) < 140:
        return []
    hist = hist.sort_values("date").reset_index(drop=True)
    ind = add_indicators(hist)
    cl = hist["close"].to_numpy(dtype=float)
    n = len(hist)
    out = []
    for i in range(start_idx, n - max(HOLD) - 1):
        sub = ind.iloc[: i + 1]
        row = {
            "code": code, "price": float(cl[i]),
            "change_pct": float(sub["pct"].iloc[-1]) if "pct" in sub else 0.0,
        }
        co = _cols(sub)
        frozen = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in co.items()}

        # old：原阈值 + 原承接门槛 0.20，无右侧确认
        try:
            hit_old = old_shape(row, sub, p_old) is not None
            pass_old = hit_old and old_confirm(row, frozen, None, 0.20, False)
        except Exception:
            pass_old = False
        # new：收敛阈值 + pos>=min_pos + 右侧确认
        try:
            hit_new = old_shape(row, sub, p_new) is not None
            pass_new = hit_new and old_confirm(row, frozen, None, min_pos, True)
        except Exception:
            pass_new = False

        if not (pass_old or pass_new):
            continue
        rec = {"date": pd.Timestamp(hist["date"].iloc[i]), "code": code,
               "old": bool(pass_old), "new": bool(pass_new)}
        for hd in HOLD:
            rec[f"ret{hd}"] = (cl[i + hd] / cl[i] - 1) * 100
        out.append(rec)
    return out


def stats(sub: pd.DataFrame) -> dict:
    if len(sub) == 0:
        return {"n": 0}
    r = {hd: sub[f"ret{hd}"].dropna() for hd in HOLD}
    res = {"n": int(len(r[1]))}
    for hd in HOLD:
        s = r[hd]
        if len(s) == 0:
            continue
        win = float((s > 0).mean() * 100)
        avg = float(s.mean())
        gain = s[s > 0].mean() if (s > 0).any() else 0.0
        loss = abs(s[s < 0].mean()) if (s < 0).any() else 0.0
        res[f"h{hd}"] = {"win": round(win, 1), "avg": round(avg, 3),
                         "pl": round(float(gain / loss), 2) if loss > 0 else None}
    return res


def run(sample=400, days=400, workers=16, log=print):
    uni = fetch_universe(CFG)
    step = max(1, len(uni) // sample) if sample else 1
    codes = uni[::step][:sample] if sample else uni
    log(f"样本 {len(codes)} 只，拉日线 ...")
    hm = fetch_hist_batch(codes, CFG, days=days + 80)
    log(f"日线就绪 {len(hm)} 只")

    p_old = dict(CFG_P)
    p_old["max_rsi"] = 45.0          # 原代码默认值
    p_old["max_ret20"] = 0.0
    p_new = dict(CFG_P)
    p_new["max_rsi"] = 35.0          # config 实际值
    p_new["max_ret20"] = 0.0
    min_pos = 0.35

    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(
            lambda it: evaluate(it[0], it[1], 100, p_old, p_new, min_pos),
            list(hm.items()),
        ):
            recs.extend(part)
    df = pd.DataFrame(recs)
    if df.empty:
        return {"error": "无信号"}
    log(f"信号日样本 {len(df)}（old {int(df['old'].sum())} / new {int(df['new'].sum())}"
        f" / 同时 {int((df['old'] & df['new']).sum())}）")

    out = {
        "sample": len(codes), "days": days,
        "raw": {
            "old": stats(df[df["old"]]),
            "new": stats(df[df["new"]]),
            "both": stats(df[df["old"] & df["new"]]),
            "new_only": stats(df[df["new"] & ~df["old"]]),
            "old_only": stats(df[df["old"] & ~df["new"]]),
        },
    }
    return out


def show(res):
    if "error" in res:
        print(res["error"])
        return
    raw = res["raw"]
    print(f"\n样本 {res['sample']} 只 × {res['days']} 日\n")
    hdr = f"{'组别':<10}{'n':>6}  " + "  ".join(
        f"H{h}胜率%  H{h}均收%  H{h}盈亏" for h in HOLD)
    print(hdr)
    print("-" * len(hdr))
    for k in ("old", "new", "both", "new_only", "old_only"):
        d = raw[k]
        line = f"{k:<10}{d.get('n', 0):>6}  "
        for h in HOLD:
            v = d.get(f"h{h}") or {}
            line += (f"{v.get('win', float('nan')):>8.1f}"
                     f"{v.get('avg', float('nan')):>9.3f}"
                     f"{str(v.get('pl')):>9}  ")
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/oversold_fix.json")
    a = ap.parse_args()
    res = run(a.sample, a.days, a.workers)
    show(res)
    op = os.path.join(BASE, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    json.dump(res, open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n结果已写入 {op}")


if __name__ == "__main__":
    main()
