"""11年历史回测：均线粘合金叉/待发散
数据源：cache.db 日线（2009-08 ~ 2026-12）
信号：engine/strategies.s_ma_squeeze（四线粘合 MA5/10/20/30，站上MA60，近3日金叉）
买入：T+1 开盘价（日线 open，近似次日开盘15分）
卖出：持股N个交易日后的收盘价（日线 close，近似收盘前15分）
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
import engine.strategies as S  # noqa: E402

DB = os.path.join(BASE, "results", "cache.db")
CONF = {"squeeze_pct": 5.0, "require_above": 60, "ma_list": [5, 10, 20, 30],
        "cross_within": 3, "max_intraday": 5.0}


def load_stock(con: sqlite3.Connection, code: str) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT date, open, high, low, close, volume, amount "
        "FROM kline WHERE code=? ORDER BY date", con, params=(code,))
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


def generate_signals(code: str, df: pd.DataFrame, min_date: str) -> pd.DataFrame:
    """对一只股票逐日生成均线粘合信号，返回 [(date, reason_金叉bool)]"""
    if len(df) < 90:
        return pd.DataFrame()
    ind = F._add_indicators_impl(df)
    rows = []
    for i in range(70, len(df)):
        d = df.iloc[i]
        row = {"price": float(d["close"]), "change_pct": float(d.get("close") / df["close"].iloc[i - 1] - 1) * 100}
        win = ind.iloc[: i + 1]
        hit = S.s_ma_squeeze(row, win, CONF)
        if hit:
            cross = "金叉" in hit.get("reason", "")
            rows.append({"date": d["date"], "code": code,
                         "cross": cross})
    return pd.DataFrame(rows)


def main():
    con = sqlite3.connect(DB)
    codes = [r[0] for r in con.execute("SELECT DISTINCT code FROM kline")]
    # 用上证指数(000001 sz)或沪深300确立交易日历 —— 用 600000 即可
    cal_df = load_stock(con, "600000")
    cal = pd.DatetimeIndex(sorted(cal_df["date"].unique()))
    print(f"交易日 {len(cal)} 个: {cal.min().date()} ~ {cal.max().date()}", flush=True)

    MIN_D = "2014-06-01"  # 预留 60 日指标预热
    sig_all = []
    t0 = time.time()
    for k, code in enumerate(codes):
        df = load_stock(con, code)
        if len(df) < 90 or df["date"].min() > pd.Timestamp(MIN_D):
            continue
        s = generate_signals(code, df, MIN_D)
        if not s.empty:
            s = s[s["date"] >= MIN_D]
            sig_all.append(s)
        if (k + 1) % 500 == 0:
            print(f"{k+1}/{len(codes)} 已收集信号 {sum(len(x) for x in sig_all)} 耗时{time.time()-t0:.0f}s", flush=True)
    con.close()

    if sig_all:
        sig = pd.concat(sig_all, ignore_index=True)
    else:
        print("无信号"); return
    print(f"\n总信号 {len(sig)}: 金叉 {sig.cross.sum()} 待发散 {(~sig.cross).sum()}", flush=True)
    sig.to_parquet(os.path.join(BASE, "results", "signal_11y.parquet"))
    print("已存 signal_11y.parquet")


if __name__ == "__main__":
    main()
