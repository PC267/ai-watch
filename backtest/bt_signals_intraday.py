"""信号明细的「分时买入 × 分时卖出」交叉回测

买入时点（信号日 T 之后）：
  B1 signal_close : 发现信号即按 T 日收盘价买入（= 收盘前 15 分钟的收盘价近似）
  B2 close15      : T 日收盘前 15 分钟（14:45 那根 5 分钟 K 的收盘价）
  B3 next_open15  : T+1 开盘后 15 分钟内（09:45 那根 5 分钟 K 的收盘价）

卖出时点（持股 N 个交易日，N=1..5，从买入日开始数第 N 个交易日的对应时点）：
  S1 open15       : 当日开盘后 15 分钟内（09:45 K 线收盘价）
  S2 close15      : 当日收盘前 15 分钟（14:45 K 线收盘价）
  S3 next_open15  : 次一交易日开盘后 15 分钟内（09:45 K 线收盘价）

输出：每 (买入, 卖出, N) 组合的均值/中位/胜率，以及按策略拆分
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

from data.tdx_local import read_code  # noqa: E402

CACHE = os.path.join(BASE, "results", "min_cache")
SIG = os.path.join(BASE, "results", "signals.csv")
NORM = {"縮量回踩": "缩量回踩", "老鴨頭": "老鸭头", "截面優選": "截面优选"}


def load_min(code: str) -> pd.DataFrame | None:
    p = os.path.join(CACHE, f"{code}.parquet")
    if not os.path.exists(p):
        return None
    d = pd.read_parquet(p)
    d["dt"] = pd.to_datetime(d["dt"])
    d["date"] = d["dt"].dt.normalize()
    d["hm"] = d["dt"].dt.strftime("%H:%M")
    return d


def main():
    sig = pd.read_csv(SIG, dtype={"code": str})
    sig["code"] = sig["code"].str.zfill(6)
    sig["strategy"] = sig["strategy"].map(lambda s: NORM.get(str(s).strip(), str(s).strip()))
    sig["date"] = pd.to_datetime(sig["date"])
    sig = sig.sort_values(["date", "time"]).drop_duplicates(["date", "code", "strategy"], keep="first")
    # 只保留信号日（3个买入/卖出时点都需要 T 日 14:45 及之后的数据）
    print("信号去重:", len(sig))

    # 交易日历：从分钟缓存推导（覆盖到 2026-12-18）
    import glob
    cdir = os.path.join(BASE, "results", "min_cache")
    days = set()
    for f in glob.glob(os.path.join(cdir, "*.parquet"))[:200]:
        dd = pd.read_parquet(f)
        days |= set(pd.to_datetime(dd["dt"]).dt.normalize().unique())
    cal = pd.DatetimeIndex(sorted(days))
    idx = {d: i for i, d in enumerate(cal)}

    rows = []
    miss = 0
    for _, r in sig.iterrows():
        code = r["code"]
        d = load_min(code)
        if d is None:
            miss += 1
            continue
        t0 = r["date"]
        if t0 not in idx:
            continue
        i0 = idx[t0]
        if i0 + 7 >= len(cal):
            continue
        # 需要 T 日 14:45 的价格（B1/B2）
        def px(day, hm):
            m = d[(d["date"] == day) & (d["hm"] == hm)]
            if m.empty:
                return np.nan
            return float(m["close"].iloc[0])

        c_T = px(t0, "14:45")
        if np.isnan(c_T):
            # T 日无分钟数据（如信号日停牌）
            continue

        # 三个买入价
        buy = {
            "B1_signal_close": c_T,
            "B2_close15": px(t0, "14:45"),
            "B3_next_open15": px(cal[i0 + 1], "09:45"),
        }
        # 检查 T+1 开盘15
        if np.isnan(buy["B3_next_open15"]):
            continue

        for bname, bpx in buy.items():
            if np.isnan(bpx) or bpx <= 0:
                continue
            # 买入日：B1/B2 为 T 日，B3 为 T+1 日
            bday = i0 if bname != "B3_next_open15" else i0 + 1
            for N in (1, 2, 3, 4, 5):
                sd = bday + N  # 第 N 个交易日
                if sd >= len(cal):
                    continue
                for sname, hm, off in (
                    ("S1_open15", "09:45", 0),
                    ("S2_close15", "14:45", 0),
                    ("S3_next_open15", "09:45", 1),
                ):
                    j = sd + off
                    if j >= len(cal):
                        continue
                    spx = px(cal[j], hm)
                    if np.isnan(spx):
                        continue
                    rows.append({
                        "date": t0.date(), "code": code, "name": r["name"],
                        "strategy": r["strategy"], "score": r["score"],
                        "buy": bname, "sell": sname, "N": N,
                        "buy_px": bpx, "sell_px": spx,
                        "ret": spx / bpx - 1.0,
                    })

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(BASE, "results", "signal_intraday_bt.csv"),
               index=False, encoding="utf-8-sig")
    print(f"样本 {len(res)} 条; 缺分钟数据股票 {miss}")

    # ---- 组合汇总 ----
    g = res.groupby(["buy", "sell", "N"])["ret"].agg(
        n="count", mean=lambda s: s.mean() * 100,
        med=lambda s: s.median() * 100,
        win=lambda s: (s > 0).mean() * 100).round(3)
    print("\n=== 全组合（按策略不加权，全样本） ===")
    print(g.to_string())

    print("\n=== 各组合 Top20（按均值） ===")
    print(g.sort_values("mean", ascending=False).head(20).to_string())

    print("\n=== 按策略 × 最优组合（N=5, B1S2 等） ===")
    for (b, s, n) in [("B1_signal_close", "S2_close15", 5),
                      ("B2_close15", "S2_close15", 5),
                      ("B3_next_open15", "S2_close15", 5),
                      ("B1_signal_close", "S1_open15", 3)]:
        sub = res[(res.buy == b) & (res.sell == s) & (res.N == n)]
        if sub.empty:
            continue
        print(f"\n-- {b} -> {s} N={n}: 均值 {sub.ret.mean()*100:.3f}% 中位 {sub.ret.median()*100:.3f}% 胜率 {(sub.ret>0).mean()*100:.1f}%")
        print(sub.groupby("strategy")["ret"].agg(
            n="count", mean=lambda x: x.mean() * 100,
            win=lambda x: (x > 0).mean() * 100).round(2).sort_values("mean", ascending=False).to_string())


if __name__ == "__main__":
    main()
