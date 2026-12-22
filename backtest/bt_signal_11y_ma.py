"""11年均线粘合信号回测（用 MA 偏离 pkl + 收益 panel，绕开慢速 cache.db）

数据：
  csma_ma5_10.pkl      p_ma5/p_ma10/p_ma20/p_ma60x = (close/ma-1)*100
  strat_param_panel.pkl open_next, ret1/ret3/ret5/ret10, close

信号判定（近似原 engine/strategies.s_ma_squeeze）：
  粘合: 三条线 p_ma5/p_ma10/p_ma20 的极差 <= squeeze_pct (5%)
  站上MA60: p_ma60x < 0  (close > ma60)
  近3日至少2涨: 用 close 序列算 pct
  金叉: 近 cross_within(3) 日内 MA5 上穿 MA10（用 p_ma5, p_ma10 的走势判断交叉）
  待发散: 未金叉但 close >= max(ma)*1.01

收益: ret1/ret3/ret5 = 未来1/3/5交易日收益（T+1开盘为基准的持有收益）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

MA_PKL = os.path.join(BASE, "results", "csma_ma5_10.pkl")
PANEL_PKL = os.path.join(BASE, "results", "strat_param_panel.pkl")
OUT = os.path.join(BASE, "results", "signal_11y_ma_bt.csv")
SQUEEZE = 5.0
CROSS_WITHIN = 3


def main():
    m = pd.read_pickle(MA_PKL)
    p = pd.read_pickle(PANEL_PKL)
    m["date"] = pd.to_datetime(m["date"]); m["code"] = m["code"].astype(str).str.zfill(6)
    p["date"] = pd.to_datetime(p["date"]); p["code"] = p["code"].astype(str).str.zfill(6)
    df = m.merge(p, on=["date", "code"], how="inner")
    df = df.dropna(subset=["p_ma5", "p_ma10", "p_ma20", "p_ma60x", "close"]).reset_index(drop=True)
    print(f"合并样本 {len(df)} 行, {df.code.nunique()} 股, {df.date.min().date()}~{df.date.max().date()}", flush=True)

    # 按 code+date 排序
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    df["pct"] = df.groupby("code")["close"].pct_change() * 100

    rows = []
    for code, g in df.groupby("code"):
        g = g.reset_index(drop=True)
        n = len(g)
        p5 = g["p_ma5"].to_numpy(float); p10 = g["p_ma10"].to_numpy(float)
        p20 = g["p_ma20"].to_numpy(float); p60 = g["p_ma60x"].to_numpy(float)
        pct = g["pct"].to_numpy(float)
        close = g["close"].to_numpy(float)
        dates = g["date"].to_numpy()
        ret1 = g["ret1"].to_numpy(float); ret3 = g["ret3"].to_numpy(float); ret5 = g["ret5"].to_numpy(float)
        for i in range(3, n):
            spread = max(p5[i], p10[i], p20[i]) - min(p5[i], p10[i], p20[i])
            if not (np.isfinite(spread) and spread <= SQUEEZE):
                continue
            if not (p60[i] < 0):  # close > ma60
                continue
            p3 = pct[i - 2:i + 1]
            if not (np.nansum(p3 > 0) >= 2):
                continue
            # 金叉：近CROSS_WITHIN日内 p_ma5 相对 p_ma10 由 <= 转 >（即 ma5 上穿 ma10）
            w = min(CROSS_WITHIN + 1, i + 1)
            cross = False
            for k in range(i - w + 1, i + 1):
                if p5[k] < p10[k] and p5[k - 1] >= p10[k - 1]:
                    cross = True
                    break
            if not cross:
                # 待发散：需 close >= max(ma)*1.01；max(ma)对应 min(p)（ma越大p越小）
                if not (close[i] >= close[i] / (1 + min(p5[i], p10[i], p20[i]) / 100) * 1.01):
                    continue
            rows.append({
                "date": dates[i], "code": code, "cross": cross,
                "spread": spread, "ret1": ret1[i], "ret3": ret3[i], "ret5": ret5[i],
            })

    res = pd.DataFrame(rows)
    print(f"\n信号 {len(res)}: 金叉 {int(res.cross.sum())} 待发散 {int((~res.cross).sum())}", flush=True)
    res.to_csv(OUT, index=False)
    print("年份分布:\n", res.assign(y=res.date.astype('datetime64[ns]').dt.year).groupby("y")["cross"].agg(["sum", "count"]).to_string())

    print("\n===== 持有 N 日收益 (retN 基准=T+1开盘) =====")
    for rcol, label in [("ret1", "N=1"), ("ret3", "N=3"), ("ret5", "N=5")]:
        print(f"\n-- {label}")
        for cname, cond in [("金叉", res.cross == True), ("待发散", res.cross == False)]:  # noqa: E712
            s = res[cond][rcol]
            if len(s) == 0:
                continue
            win = s[s > 0]
            loss = s[s <= 0]
            pl = win.mean() / abs(loss.mean()) if len(loss) > 0 and loss.mean() != 0 else np.inf
            print(f"{cname}: n={len(s)} 均值{s.mean()*100:6.2f}% 中位{s.median()*100:6.2f}% 胜率{(s>0).mean()*100:5.1f}% 盈亏比{pl:5.2f}")

    print("\n===== 分年度 (N=5, 金叉 vs 待发散) =====")
    res["y"] = res.date.astype('datetime64[ns]').dt.year
    for cname, cond in [("金叉", res.cross == True), ("待发散", res.cross == False)]:  # noqa: E712
        g = res[cond].groupby("y")["ret5"].agg(n="count", mean=lambda s: s.mean() * 100,
                                               win=lambda s: (s > 0).mean() * 100).round(2)
        print(f"\n-- {cname}:"); print(g.to_string())


if __name__ == "__main__":
    main()
