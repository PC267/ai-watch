"""11年均线粘合信号生成（向量化，快）
等价复刻 engine.strategies.s_ma_squeeze 的判定条件：
  1) MA5/10/20/30 粘合 spread<=squeeze_pct
  2) 收盘站上 MA60*0.995
  3) 近3日至少2日上涨 (pct>0)
  4) 振幅 amp <= max_intraday*2.5
  5) 近 cross_within 日内 MA5 上穿 MA10（金叉），否则要求 price>=max(ma)*1.01
输出 date, code, cross(bool 金叉)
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
WARM = 70  # 前70日作指标预热


def gen_one(df: pd.DataFrame, code: str) -> pd.DataFrame:
    if len(df) < WARM + 2:
        return pd.DataFrame()
    ind = F._add_indicators_impl(df)
    n = len(ind)
    close = ind["close"].to_numpy(float)
    high = ind["high"].to_numpy(float)
    low = ind["low"].to_numpy(float)
    pct = ind["pct"].to_numpy(float)
    amp = ind["amp"].to_numpy(float)
    ma = {p: ind[f"ma{p}"].to_numpy(float) for p in CONF["ma_list"]}
    ma60 = ind["ma60"].to_numpy(float)

    squeeze_pct = CONF["squeeze_pct"]
    max_intraday = CONF["max_intraday"]
    cross_within = CONF["cross_within"]
    w = cross_within + 2
    i = np.arange(WARM, n)
    # 条件1: 粘合
    mas = np.stack([ma[p][i] for p in CONF["ma_list"]])
    spread = (mas.max(0) - mas.min(0)) / np.where(mas.min(0) > 0, mas.min(0), np.nan) * 100
    ok = np.isfinite(spread) & (spread <= squeeze_pct)
    # 条件2: 站上 MA60
    ok &= (ma60[i] > 0) & (close[i] >= ma60[i] * 0.995)
    # 条件3: 近3日至少2涨（构造 3xn 矩阵）
    p3 = np.stack([pct[i - 2], pct[i - 1], pct[i]])
    ups = np.nansum(np.where(p3 > 0, 1, 0), axis=0)
    ok &= ups >= 2
    # 条件4: 振幅
    ok &= amp[i] <= max_intraday * 2.5
    # 条件5: 金叉(近w日内 MA5上穿MA10) 或 price>=max*1.01
    ma5w = np.stack([ma[5][i - w + 1 + k] for k in range(w)])
    ma10w = np.stack([ma[10][i - w + 1 + k] for k in range(w)])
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
    con = sqlite3.connect(DB)
    codes = [r[0] for r in con.execute("SELECT DISTINCT code FROM kline")]
    t0 = time.time()
    alls = []
    for k, code in enumerate(codes):
        df = pd.read_sql_query(
            "SELECT date,open,high,low,close,volume,amount FROM kline WHERE code=? ORDER BY date",
            con, params=(code,))
        if len(df) < WARM + 2:
            continue
        df["date"] = pd.to_datetime(df["date"])
        if df["date"].min() > pd.Timestamp(START):
            continue
        s = gen_one(df, code)
        if not s.empty:
            s = s[s["date"] >= START]
            alls.append(s)
        if (k + 1) % 100 == 0:
            print(f"{k+1}/{len(codes)} 已收集 {sum(len(x) for x in alls)} 耗时{time.time()-t0:.0f}s", flush=True)
    con.close()

    if alls:
        out = pd.concat(alls, ignore_index=True)
    else:
        print("无信号"); return
    out["date"] = pd.to_datetime(out["date"])
    out = out.drop_duplicates(["date", "code"]).sort_values(["date", "code"]).reset_index(drop=True)
    print(f"\n总信号 {len(out)}: 金叉 {int(out.cross.sum())} 待发散 {int((~out.cross).sum())} 代码数 {out.code.nunique()}", flush=True)
    out.to_parquet(OUT)
    print(f"存 {OUT} 耗时{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
