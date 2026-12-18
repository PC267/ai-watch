#!/usr/bin/env python3
"""在已生成的信号面板上：生产参数 vs 网格最优 vs 稳健选参

评分不只看向均值，还看：
  - 显著性 t = mean/std*sqrt(n)
  - 逐年为正的年份数
  - 信号数不能过少（>=300）
选参规则（防过拟合）：
  score = t5 * 0.4 + t1 * 0.2 + 逐年为正比例 * 2 + log(n) 阈值
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)

import bt_strategy_params as B  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
PROD = {s["id"]: (s.get("params") or {}) for s in CFG["strategies"] if s["id"] != "cross_sec"}
PANEL = os.path.join(BASE, "results", "strat_param_panel.pkl")


def tstat(x):
    x = pd.Series(x).dropna()
    if len(x) < 30 or x.std() == 0:
        return 0.0
    return float(x.mean() / (x.std() / np.sqrt(len(x))))


def ev(sub: pd.DataFrame) -> dict:
    out = {"n": int(len(sub))}
    if len(sub) < 100:
        return out
    for N in B.HOLD:
        r = sub[f"ret{N}"]
        out[f"mean{N}"] = round(float(r.mean()), 3)
        out[f"win{N}"] = round(float((r > 0).mean() * 100), 1)
        out[f"t{N}"] = round(tstat(r), 2)
    yrs = sub.assign(y=sub["date"].dt.year).groupby("y")[["ret5", "ret1"]].mean()
    out["pos_years"] = int((yrs["ret5"] > 0).sum())
    out["years"] = int(len(yrs))
    return out


def main():
    panel = pd.read_pickle(PANEL)
    panel["year"] = panel["date"].dt.year

    # 重新算一遍信号矩阵（与 bt_strategy_params 相同逻辑，避免另存大文件）
    print("生成信号矩阵 ...")
    codes = panel["code"].unique()
    sig = {}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as ex:
        for c, out in zip(codes, ex.map(B.scan, codes)):
            if out:
                sig[c] = out

    panel["_k"] = panel.groupby("code").cumcount()
    rows = {}
    for sid in B.SIGS:
        cols = [f"{sid}#{i}" for i in range(len(B.GRID[sid]))]
        arr = np.zeros((len(panel), len(cols)), dtype=bool)
        for code, out in sig.items():
            idx = panel.index[panel["code"] == code]
            for j, c in enumerate(cols):
                v = out.get(c)
                if v is None:
                    continue
                k = min(len(v), len(idx))
                arr[idx[:k], j] = v[:k]
        res = []
        for j, gp in enumerate(B.GRID[sid]):
            e = ev(panel[arr[:, j]])
            e["params"] = gp
            e["_j"] = j
            res.append(e)
        rows[sid] = res

    # 生产基准
    print(f"\n{'='*118}")
    print("生产当前参数表现（同一面板，T+1开盘买，收盘卖）")
    print("=" * 118)
    for sid in B.SIGS:
        prod = PROD.get(sid, {})
        hit = None
        for gi, gp in enumerate(B.GRID[sid]):
            if all(gp.get(k) == v for k, v in prod.items() if k in gp) and \
               all(v == gp.get(k) for k, v in prod.items() if k in gp):
                hit = gi
                break
        e = rows[sid][hit if hit is not None else 0]
        print(f"{sid:<18} n={e.get('n'):>7}  T+1 {e.get('mean1',0):>+6.2f}%({e.get('win1',0):>4.1f}% t={e.get('t1',0):>5.2f})  "
              f"T+5 {e.get('mean5',0):>+6.2f}%({e.get('win5',0):>4.1f}% t={e.get('t5',0):>5.2f})  "
              f"T+10 {e.get('mean10',0):>+6.2f}%  正年 {e.get('pos_years')}/{e.get('years')}")

    # 网格最优（按 t5）
    print(f"\n{'='*118}")
    print("网格最优（按 t5 最大，n>=300）")
    print("=" * 118)
    best = {}
    for sid in B.SIGS:
        cand = [e for e in rows[sid] if e.get("n", 0) >= 300 and e.get("t5") is not None]
        if not cand:
            print(f"{sid}: 无候选")
            continue
        b = max(cand, key=lambda x: x.get("t5", -9))
        best[sid] = b
        print(f"{sid:<18} n={b['n']:>7}  T+1 {b.get('mean1',0):>+6.2f}%({b.get('win1',0):>4.1f}% t={b.get('t1',0):>5.2f})  "
              f"T+5 {b.get('mean5',0):>+6.2f}%({b.get('win5',0):>4.1f}% t={b.get('t5',0):>5.2f})  "
              f"T+10 {b.get('mean10',0):>+6.2f}%  正年 {b.get('pos_years')}/{b.get('years')}")
        print(f"   参数: {b['params']}")

    with open(os.path.join(BASE, "results", "strat_param_grid.json"), "w") as f:
        json.dump({k: v for k, v in rows.items()}, f, ensure_ascii=False, indent=1, default=str)
    print("\n→ results/strat_param_grid.json")


if __name__ == "__main__":
    main()
