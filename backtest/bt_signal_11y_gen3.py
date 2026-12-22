"""11年均线粘合信号生成（全表一次读取 + 向量化）
先一次性读出 cache.db 全部日线，再按 code 分组逐只跑 gen_one
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

import engine.factors as F  # noqa: E402

DB = os.path.join(BASE, "results", "cache.db")
OUT = os.path.join(BASE, "results", "signal_11y.parquet")
CONF = dict(squeeze_pct=5.0, require_above=60, ma_list=[5, 10, 20, 30],
            cross_within=3, max_intraday=5.0)
START = "2014-06-01"
WARM = 70


def gen_one(df: pd.DataFrame, code: str) -> pd.DataFrame:
    if len(df) < WARM + 2:
        return pd.DataFrame()
    ind = F._add_indicators_impl(df)
    n = len(ind)
    close = ind["close"].to_numpy(float)
    pct = ind["pct"].to_numpy(float)
    amp = ind["amp"].to_numpy(float)
    ma5 = ind["ma5"].to_numpy(float); ma10 = ind["ma10"].to_numpy(float)
    ma20 = ind["ma20"].to_numpy(float); ma30 = ind["ma30"].to_numpy(float)
    ma60 = ind["ma60"].to_numpy(float)
    squeeze_pct = CONF["squeeze_pct"]; max_intraday = CONF["max_intraday"]; cross_within = CONF["cross_within"]
    w = cross_within + 2
    i = np.arange(WARM, n)
    mas = np.stack([ma5[i], ma10[i], ma20[i], ma30[i]])
    spread = (mas.max(0) - mas.min(0)) / np.where(mas.min(0) > 0, mas.min(0), np.nan) * 100
    ok = np.isfinite(spread) & (spread <= squeeze_pct)
    ok &= (ma60[i] > 0) & (close[i] >= ma60[i] * 0.995)
    p3 = np.stack([pct[i - 2], pct[i - 1], pct[i]])
    ups = np.nansum(np.where(p3 > 0, 1, 0), axis=0)
    ok &= (ups >= 2)
    ok &= (amp[i] <= max_intraday * 2.5)
    ma5w = np.stack([ma5[i - w + 1 + k] for k in range(w)])
    ma10w = np.stack([ma10[i - w + 1 + k] for k in range(w)])
    cross_ok = np.any((ma5w[1:] > ma10w[1:]) & (ma5w[:-1] <= ma10w[:-1]), axis=0)
    above = close[i] >= np.max(mas, axis=0) * 1.01
    final = ok & (cross_ok | above)
    idxs = i[final]
    return pd.DataFrame({
        "date": df["date"].to_numpy()[idxs],
        "code": code,
        "cross": cross_ok[final],
    })


def main():
    t0 = time.time()
    con = sqlite3.connect(DB)
    df = pd.read_sql_query(
        "SELECT code,date,open,high,low,close,volume,amount FROM kline", con)
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    print(f"全表 {len(df)} 行, {df.code.nunique()} 股, 耗时{time.time()-t0:.0f}s", flush=True)

    # 只需日期较新、含START之前数据的股票
    codes = df.groupby("code")["date"].agg(["min", "count"]).reset_index()
    use = codes[(codes["count"] >= WARM + 2) & (codes["min"] <= pd.Timestamp(START))]["code"].tolist()
    print(f"可用股票 {len(use)}", flush=True)

    alls = []
    for k, code in enumerate(use):
        sub = df[df["code"] == code].sort_values("date").reset_index(drop=True)
        s = gen_one(sub, code)
        if not s.empty:
            s = s[s["date"] >= START]
            alls.append(s)
        if (k + 1) % 1000 == 0:
            print(f"{k+1}/{len(use)} 已收集 {sum(len(x) for x in alls)} 耗时{time.time()-t0:.0f}s", flush=True)

    if alls:
        out = pd.concat(alls, ignore_index=True)
        out = out.drop_duplicates(["date", "code"]).sort_values(["date", "code"]).reset_index(drop=True)
        print(f"\n总信号 {len(out)}: 金叉 {int(out.cross.sum())} 待发散 {int((~out.cross).sum())} 代码数 {out.code.nunique()}", flush=True)
        out.to_parquet(OUT)
        print(f"存 {OUT} 总耗时{time.time()-t0:.0f}s", flush=True)
    else:
        print("无信号")


if __name__ == "__main__":
    main()
