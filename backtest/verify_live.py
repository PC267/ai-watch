"""生产口径回测验收（三条腿：老鸭头 / 超跌反转 / 缩量回踩）

与线上完全一致的条件：
  - 六策略按 config.yaml 的 enabled 开关
  - 每个策略各自的 confirm_signal 模式（default / reversal / pullback）
  - 市场择时：mom10>0 且 up5>0.5
  - 幻方标准：1日胜率≥50% + 均收益>0 + 盈亏比>1 + 超额>0

用法:
  python verify_live.py --sample 300 --days 300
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

from data.fetcher import fetch_hist_batch, fetch_universe  # noqa: E402
from engine.factors import add_indicators  # noqa: E402
from engine.strategies import run_strategies  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
HOLD = (1, 3, 5)
STRATS = CFG["strategies"]


def simulate_one(code: str, hist: pd.DataFrame, start: int = 100) -> list[dict]:
    if hist is None or len(hist) < 150:
        return []
    hist = hist.sort_values("date").reset_index(drop=True)
    ind = add_indicators(hist)
    cl = hist["close"].to_numpy(dtype=float)
    n = len(hist)
    out = []
    for i in range(start, n - max(HOLD) - 1):
        sub = ind.iloc[: i + 1]
        last = sub.iloc[-1]
        row = {
            "code": code, "name": "",
            "price": float(cl[i]),
            "change_pct": float(last.get("pct") or 0),
            "turnover": 0.0,
            "high": float(last.get("high") or 0),
            "low": float(last.get("low") or 0),
        }
        # 与线上同一个入口（含 enabled 开关 + 各策略确认模式）
        hits = run_strategies(row, sub, STRATS)
        if not hits:
            continue
        rec = {"date": pd.Timestamp(hist["date"].iloc[i]), "code": code,
               "sid": hits[0]["id"], "name": hits[0]["name"],
               "sids": tuple(sorted(h["id"] for h in hits))}
        for hd in HOLD:
            rec[f"ret{hd}"] = (cl[i + hd] / cl[i] - 1) * 100
        out.append(rec)
    return out


def run(sample=300, days=300, workers=16, log=print) -> dict:
    uni = fetch_universe(CFG)
    step = max(1, len(uni) // sample)
    codes = uni[::step][:sample]
    log(f"样本 {len(codes)} 只 ...")
    hm = fetch_hist_batch(codes, CFG, days=days + 80)
    log(f"日线 {len(hm)} 只")

    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(lambda it: simulate_one(it[0], it[1]), list(hm.items())):
            recs.extend(part)
    df = pd.DataFrame(recs)
    if df.empty:
        return {"error": "无信号"}
    log(f"信号 {len(df)}")

    mkt = df.groupby("date")["ret1"].mean().sort_index()
    fm = 1 + mkt / 100.0
    bench = {hd: float((fm.rolling(hd).apply(np.prod, raw=True) - 1).mean() * 100) for hd in HOLD}
    mdf = pd.DataFrame({"date": mkt.index, "m": mkt.to_numpy()})
    mdf["mom10"] = mdf["m"].rolling(10).mean()
    mdf["up5"] = (mdf["m"] > 0).rolling(5).mean()
    mdf["gate"] = (mdf["mom10"] > 0) & (mdf["up5"] > 0.5)
    df = df.merge(mdf[["date", "gate"]], on="date", how="left")

    def ev(sub, label):
        if len(sub) < 40:
            return {"label": label, "n": len(sub), "skip": True}
        r = {}
        for hd in HOLD:
            x = sub[f"ret{hd}"].dropna()
            g, l = x[x > 0], x[x < 0]
            r[f"win{hd}"] = round(float((x > 0).mean() * 100), 2)
            r[f"avg{hd}"] = round(float(x.mean()), 3)
            r[f"pf{hd}"] = round(float(g.mean() / abs(l.mean())), 2) if len(g) and len(l) else 0.0
        r["n"] = int(len(sub))
        r["label"] = label
        r["ex1"] = round(r["avg1"] - bench[1], 3)
        r["pass"] = (r["win1"] >= 50 and r["avg1"] > 0 and r["pf1"] > 1 and r["ex1"] > 0)
        return r

    gate_df = df[df["gate"] == True]
    res = {"bench": bench, "total": len(df),
           "legs": {}, "combo": ev(gate_df, "三腿组合 + 择时"),
           "ungated": ev(df, "三腿组合（不择时）")}
    for sid in ("duck_head", "oversold_reversal", "shrink_pullback"):
        res["legs"][sid] = ev(
            gate_df[gate_df["sids"].apply(lambda t: sid in t)], sid
        )
    return res


def show(r: dict):
    print("\n" + "=" * 90)
    print("生产口径回测验收 · 三条腿（老鸭头 / 超跌反转 / 缩量回踩）")
    print("  标准：1日胜率≥50% + 均收益>0 + 盈亏比>1 + 超额>0")
    print("=" * 90)
    b = r["bench"]
    print(f"基准: 1日 {b[1]:+.3f}%  3日 {b[3]:+.3f}%  5日 {b[5]:+.3f}%")
    print(f"总信号 {r['total']}")
    hdr = f"{'':<26}{'样本':>6}{'1日胜率':>9}{'1日均收':>9}{'盈亏比':>7}{'超额':>8}{'3日均':>9}{'5日均':>9}{'判定':>5}"
    for title, key in (("【单腿（择时后）】", "legs"),
                       ("【组合】", "combo"),
                       ("【对照：不择时】", "ungated")):
        print("\n" + title)
        print(hdr)
        print("-" * 90)
        if key == "legs":
            items = r["legs"].items()
        else:
            items = [(key, r[key])]
        for k, v in items:
            if not isinstance(v, dict) or v.get("skip"):
                n = v.get("n", 0) if isinstance(v, dict) else 0
                print(f"{k:<26}{n:>6}   样本不足")
                continue
            print(f"{v['label']:<26}{v['n']:>6}{v['win1']:>8.1f}%{v['avg1']:>+9.3f}"
                  f"{v['pf1']:>7.2f}{v['ex1']:>+8.3f}{v['avg3']:>+9.3f}{v['avg5']:>+9.3f}"
                  f"{'  ✅' if v['pass'] else '  ❌':>5}")
    print("=" * 90)
    return r["combo"].get("pass", False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/verify_live.json")
    a = ap.parse_args()
    r = run(a.sample, a.days, a.workers)
    if r.get("error"):
        print("失败:", r["error"])
        return
    ok = show(r)
    p = os.path.join(BASE, a.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({**r, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "pass": ok}, f, ensure_ascii=False, indent=2, default=str)
    print(f"已保存 {p}")


if __name__ == "__main__":
    main()
