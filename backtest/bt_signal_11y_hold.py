"""11年均线粘合信号持有回测：金叉 vs 待发散
买入: T+1 开盘价(open) 卖出: T+N 收盘价(close)  N=1..5
数据源: cache.db 日线
"""
from __future__ import annotations

import os
import sqlite3
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

DB = os.path.join(BASE, "results", "cache.db")
SIG = os.path.join(BASE, "results", "signal_11y.parquet")


def main():
    sig = pd.read_parquet(SIG)
    sig["date"] = pd.to_datetime(sig["date"])
    print(f"信号 {len(sig)}: 金叉 {sig.cross.sum()} 待发散 {(~sig.cross).sum()}")
    print("年份分布:\n", sig.assign(y=sig.date.dt.year).groupby("y")["cross"].agg(["sum", "count"]).to_string())

    con = sqlite3.connect(DB)
    # 交易日历
    cal = pd.read_sql_query("SELECT DISTINCT date FROM kline ORDER BY date", con)
    cal = pd.DatetimeIndex(pd.to_datetime(cal["date"]))
    idx = {d: i for i, d in enumerate(cal)}

    # 预取全部股票日线到内存
    print("载入日线...", flush=True)
    px = {}
    for code in sig["code"].unique():
        df = pd.read_sql_query(
            "SELECT date, open, close FROM kline WHERE code=? ORDER BY date",
            con, params=(code,))
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            px[code] = df.set_index("date")
    con.close()
    print(f"载入 {len(px)} 只股票日线", flush=True)

    rows = []
    for _, r in sig.iterrows():
        code = r["code"]
        d = px.get(code)
        if d is None or r["date"] not in d.index or r["date"] not in idx:
            continue
        i0 = idx[r["date"]]
        o1 = float(d.loc[r["date"]]["open"])
        for N in (1, 2, 3, 4, 5):
            j = i0 + N
            if j >= len(cal) or cal[j] not in d.index:
                continue
            cN = float(d.loc[cal[j]]["close"])
            rows.append({"date": r["date"].date(), "code": code, "cross": r["cross"],
                         "N": N, "ret": cN / o1 - 1.0})

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(BASE, "results", "signal_11y_bt.csv"), index=False)
    print(f"\n回测样本 {len(res)}")

    for N in (1, 2, 3, 4, 5):
        sub = res[res["N"] == N]
        print(f"\n===== N={N} =====")
        for label, cond in [("金叉", sub.cross == True), ("待发散", sub.cross == False)]:  # noqa: E712
            s = sub[cond]["ret"]
            if len(s) == 0:
                continue
            win = s[s > 0]
            loss = s[s <= 0]
            pl = win.mean() / abs(loss.mean()) if len(loss) > 0 and loss.mean() != 0 else np.inf
            print(f"{label}: n={len(s)} 均值{s.mean()*100:6.2f}% 中位{s.median()*100:6.2f}% "
                  f"胜率{(s>0).mean()*100:5.1f}% 盈亏比{pl:5.2f} 最大亏{min(s)*100:6.2f}%")

    # 按年份看金叉 vs 待发散稳定性
    res["y"] = pd.to_datetime(res["date"]).dt.year
    print("\n===== 分年度 (N=4, 金叉 vs 待发散) =====")
    sub = res[res["N"] == 4]
    for label, cond in [("金叉", sub.cross == True), ("待发散", sub.cross == False)]:  # noqa: E712
        g = sub[cond].groupby("y")["ret"].agg(n="count", mean=lambda s: s.mean() * 100,
                                              win=lambda s: (s > 0).mean() * 100).round(2)
        print(f"\n-- {label}:"); print(g.to_string())


if __name__ == "__main__":
    main()
