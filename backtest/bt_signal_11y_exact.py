"""11年均线粘合信号精确回测（88只 merge 股）
从 cache.db 读取真实日线重建 MA5/10/20/30/60，跑权威 sig_ma_squeeze，
用 strat_param_panel 的 ret1/ret3/ret5 做持有收益（T+1开盘为基准）。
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

import engine.factors as F  # noqa: E402
sys.path.insert(0, os.path.join(BASE, "backtest"))
from bt_strategy_params import sig_ma_squeeze

DB = os.path.join(BASE, "results", "cache.db")
PANEL = os.path.join(BASE, "results", "strat_param_panel.pkl")
OUT = os.path.join(BASE, "results", "signal_11y_exact_bt.csv")


def main():
    panel = pd.read_pickle(PANEL)
    panel["date"] = pd.to_datetime(panel["date"])
    panel["code"] = panel["code"].astype(str).str.zfill(6)
    codes = sorted(panel["code"].unique())
    print(f"panel {len(panel)} 行, {len(codes)} 股", flush=True)

    con = sqlite3.connect(DB)
    allsig = []
    for k, code in enumerate(codes):
        df = pd.read_sql_query(
            "SELECT date,open,high,low,close,volume,amount FROM kline WHERE code=? ORDER BY date",
            con, params=(code,))
        if df.empty or len(df) < 90:
            continue
        df["date"] = pd.to_datetime(df["date"])
        ind = F._add_indicators_impl(df)
        # 权威信号（整列布尔）
        sig = sig_ma_squeeze(ind, {"squeeze_pct": 5.0, "require_above": 60,
                                   "ma_list": [5, 10, 20, 30], "cross_within": 3,
                                   "max_intraday": 5.0})
        sig = sig.reset_index(drop=True)
        hit = df[sig.to_numpy(bool)].copy()
        if hit.empty:
            continue
        hit["code"] = code
        hit["cross"] = hit.apply(lambda r: _cross(ind, df, r), axis=1)
        allsig.append(hit)
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(codes)} 信号累计 {sum(len(x) for x in allsig)}", flush=True)
    con.close()

    if not allsig:
        print("无信号"); return
    sig = pd.concat(allsig, ignore_index=True)
    print(f"\n精确信号 {len(sig)}: 金叉 {sig.cross.sum()} 待发散 {(~sig.cross).sum()}", flush=True)
    # merge 收益
    rcol = {1: "ret1", 3: "ret3", 5: "ret5"}
    out = sig[["date", "code", "cross"]].copy()
    for N, rc in rcol.items():
        m = panel.rename(columns={rc: f"ret{N}"})[["date", "code", f"ret{N}"]]
        out = out.merge(m, on=["date", "code"], how="left")
    out.to_csv(OUT, index=False)
    print("存", OUT)

    for N in [1, 3, 5]:
        sub = out.dropna(subset=[f"ret{N}"])
        print(f"\n===== N={N} =====")
        for lab, cond in [("金叉", sub.cross == True), ("待发散", sub.cross == False)]:  # noqa: E712
            s = sub[cond][f"ret{N}"]
            if len(s) == 0: continue
            win = s[s > 0]; loss = s[s <= 0]
            pl = win.mean() / abs(loss.mean()) if len(loss) > 0 and loss.mean() != 0 else np.inf
            print(f"{lab}: n={len(s)} 均值{s.mean():6.2f}% 中位{s.median():6.2f}% 胜率{(s>0).mean()*100:5.1f}% 盈亏比{pl:5.2f}")


def _cross(ind, df, r):
    """判断该信号日近3日内是否 MA5 上穿 MA10"""
    date = r["date"]
    i = int(np.where(df["date"] == date)[0][0])
    a5 = ind["ma5"].to_numpy(float); a10 = ind["ma10"].to_numpy(float)
    for k in range(max(1, i - 3), i + 1):
        if a5[k] > a10[k] and a5[k - 1] <= a10[k - 1]:
            return True
    return False


if __name__ == "__main__":
    main()
