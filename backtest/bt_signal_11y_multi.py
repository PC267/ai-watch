"""11年多策略横向对比（T+1开盘买入，持N日收盘卖出）
策略: N字反转 / 老鸭头 / 强势趋势 / 均线粘合 / 倍量过左峰 / 箱体突破 / 缩量回踩 / 超跌反弹
用权威 bt_strategy_params 的策略函数，默认参数。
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
sys.path.insert(0, os.path.join(BASE, "backtest"))

import engine.factors as F  # noqa: E402
from bt_strategy_params import (  # noqa: E402
    sig_n_reversal, sig_double_peak, sig_ma_squeeze, sig_box_break,
    sig_duck_head, sig_strong_trend, sig_oversold, sig_shrink_pullback,
)

DB = os.path.join(BASE, "results", "cache.db")
PANEL = os.path.join(BASE, "results", "strat_param_panel.pkl")
OUT = os.path.join(BASE, "results", "signal_11y_multi_bt.csv")

# 默认参数（对应生产/策略卡）
STRATS = {
    "N字反转": (sig_n_reversal, {"max_pullback_pct": 7.0, "touch_pct": 2.5, "vol_shrink": 0.85}),
    "倍量过左峰": (sig_double_peak, {"lookback": 10, "vol_ratio": 2.0, "break_pct": 0.5}),
    "均线粘合": (sig_ma_squeeze, {"squeeze_pct": 5.0, "cross_within": 3, "max_intraday": 5.0}),
    "箱体突破": (sig_box_break, {"box_days": 20, "max_range_pct": 30.0, "vol_ratio": 1.5, "break_pct": 0.3}),
    "老鸭头": (sig_duck_head, {"surge_pct": 6.0, "pullback_days": 12, "max_pullback": 12.0}),
    "强势趋势": (sig_strong_trend, {"ma_list": [5, 10, 20, 60]}),
    "缩量回踩": (sig_shrink_pullback, {"vol_ratio_20d_max": 1.5, "pullback_max": 8.0,
                                       "atr_max": 6.5, "pullback_min": -2.0}),
    "超跌反弹": (sig_oversold, {"change_min": -8.0, "change_max": -1.0, "max_rsi": 35.0}),
}


def main():
    panel = pd.read_pickle(PANEL)
    panel["date"] = pd.to_datetime(panel["date"])
    panel["code"] = panel["code"].astype(str).str.zfill(6)
    codes = sorted(panel["code"].unique())
    print(f"panel {len(panel)} 行, {len(codes)} 股", flush=True)

    con = sqlite3.connect(DB)
    rows = []
    for k, code in enumerate(codes):
        df = pd.read_sql_query(
            "SELECT date,open,high,low,close,volume,amount FROM kline WHERE code=? ORDER BY date",
            con, params=(code,))
        if df.empty or len(df) < 120:
            continue
        df["date"] = pd.to_datetime(df["date"])
        ind = F._add_indicators_impl(df)
        # panel 用 START_IDX 对齐，这里是全历史；与 panel 按 date merge 即可
        for sname, (fn, p) in STRATS.items():
            try:
                sig = fn(ind, p)
            except Exception as e:
                continue
            sig = sig.reset_index(drop=True)
            hit = df[sig.to_numpy(bool)]
            if hit.empty:
                continue
            for _, r in hit.iterrows():
                rows.append({"date": r["date"], "code": code, "strategy": sname})
        if (k + 1) % 50 == 0:
            print(f"  {k+1}/{len(codes)} 信号累计 {len(rows)}", flush=True)
    con.close()

    sig = pd.DataFrame(rows)
    print(f"\n总信号 {len(sig)}", flush=True)

    # merge 收益
    rcol = {1: "ret1", 3: "ret3", 5: "ret5"}
    out = sig.copy()
    for N, rc in rcol.items():
        m = panel.rename(columns={rc: f"ret{N}"})[["date", "code", f"ret{N}"]]
        out = out.merge(m, on=["date", "code"], how="left")
    out.to_csv(OUT, index=False)
    print("存", OUT)

    print("\n===== 各策略 11 年横向对比 =====")
    summary = []
    for N in [1, 3, 5]:
        sub = out.dropna(subset=[f"ret{N}"])
        g = sub.groupby("strategy")[f"ret{N}"].agg(
            n="count", mean=lambda s: s.mean(), med=lambda s: s.median(),
            win=lambda s: (s > 0).mean() * 100).round(3)
        summary.append((N, g.sort_values("mean", ascending=False)))
    for N, g in summary:
        print(f"\n-- N={N} (基准=T+1开盘) 按均值降序:")
        print(g.to_string())

    # 分年度胜率稳定年数
    print("\n===== 各策略 胜率>50% 年数 (N=5) =====")
    out["y"] = out.date.dt.year
    sub = out.dropna(subset=["ret5"])
    for sname in out.strategy.unique():
        ss = sub[sub.strategy == sname]
        if len(ss) < 50:
            continue
        by = ss.groupby("y")["ret5"].agg(n="count", win=lambda s: (s > 0).mean() * 100)
        wins = ((by.win > 50) & (by.n >= 10)).sum()
        print(f"{sname}: n={len(ss)} 胜率{(ss.ret5>0).mean()*100:.1f}% 胜率>50%年数{wins}/{len(by)}")


if __name__ == "__main__":
    main()
