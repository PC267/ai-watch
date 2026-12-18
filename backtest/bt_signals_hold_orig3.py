"""按「最初推送标准」（score >= 3.0，不分组、不卡截面、不卡振幅）复测

与 bt_signals_hold.py 完全同一套口径，只多了一道过滤：
    仅保留 signals.csv 里 score >= 3.0 的信号（= 65f97d5 首版 push_all 的规则）

口径：
  T   = 信号日（signals.csv 的 date）
  T+1 = 下一个交易日，开盘价买入
  开盘溢价 = T+1 开盘 / T 收盘 - 1
  卖出 = 持股 N 个交易日（N=1,3,4,5）后的盘中随机时点：
         sell = low + u*(high-low), u ~ U(0,1)
  收益 = sell / T+1开盘 - 1

用法: python bt_signals_hold_orig3.py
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

RESULTS = os.path.join(BASE, "results")
SIG = os.path.join(RESULTS, "signals.csv")
OUT = os.path.join(RESULTS, "signal_hold_bt_orig3.csv")

NORM = {
    "縮量回踩": "缩量回踩",
    "老鴨頭": "老鸭头",
    "截面優選": "截面优选",
    "强势趋势": "强势趋势",
}
SCORE_MIN = 3.0


def norm_strategy(s: str) -> str:
    s = str(s).strip()
    return NORM.get(s, s)


def load_signals() -> pd.DataFrame:
    df = pd.read_csv(SIG, dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)
    df["strategy"] = df["strategy"].map(norm_strategy)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "time"]).drop_duplicates(
        ["date", "code", "strategy"], keep="first"
    )
    return df.reset_index(drop=True)


def main() -> None:
    sig_all = load_signals()
    sig = sig_all[sig_all["score"] >= SCORE_MIN].reset_index(drop=True)
    print(f"全部信号(去重后): {len(sig_all)} | score>=3.0: {len(sig)} "
          f"({len(sig)/len(sig_all)*100:.1f}%)")
    print(f"区间 {sig.date.min().date()} ~ {sig.date.max().date()}")
    print(sig["strategy"].value_counts().to_string())

    cal = sorted(pd.to_datetime(read_code("600000", "day")["dt"]).dt.normalize().tolist())
    cal = pd.to_datetime(cal)
    idx_of = {d: i for i, d in enumerate(cal)}

    rng = np.random.default_rng(20261218)
    rows = []
    cache: dict[str, pd.DataFrame] = {}

    for _, r in sig.iterrows():
        code = r["code"]
        if code not in cache:
            d = read_code(code, "day")
            if d.empty:
                cache[code] = d
            else:
                d = d.copy()
                d["d"] = pd.to_datetime(d["dt"]).dt.normalize()
                cache[code] = d.set_index("d").sort_index()
        d = cache[code]
        if d.empty:
            continue

        t0 = r["date"]
        i0 = idx_of.get(t0)
        if i0 is None:
            ti = np.searchsorted(cal.values, np.datetime64(t0))
            if ti >= len(cal):
                continue
            i0 = ti
            t0 = cal[ti]
        if i0 + 1 >= len(cal):
            continue
        buy_day = cal[i0 + 1]
        if buy_day not in d.index or t0 not in d.index:
            continue

        c0 = float(d.loc[t0, "close"])
        o1 = float(d.loc[buy_day, "open"])
        if c0 <= 0 or o1 <= 0:
            continue
        prem = o1 / c0 - 1.0

        rec = {
            "date": t0.date(), "code": code, "name": r["name"],
            "strategy": r["strategy"], "score": r["score"],
            "signal_price": r["price"], "close_T": c0,
            "open_T1": o1, "premium": prem,
        }
        for N in (1, 3, 4, 5):
            i_sell = i0 + N
            if i_sell >= len(cal):
                continue
            sd = cal[i_sell]
            if sd not in d.index:
                continue
            hi = float(d.loc[sd, "high"])
            lo = float(d.loc[sd, "low"])
            u = rng.random()
            sell = lo + u * (hi - lo)
            rec[f"ret_N{N}_close"] = float(d.loc[sd, "close"]) / o1 - 1.0
            rec[f"ret_N{N}_rand"] = sell / o1 - 1.0
            rec[f"ret_N{N}_high"] = hi / o1 - 1.0
            rec[f"ret_N{N}_low"] = lo / o1 - 1.0
        rows.append(rec)

    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n可回测信号: {len(res)} / {len(sig)}")

    print("\n=== 1) 次日开盘溢价（score>=3.0）===")
    print(f"整体: n={len(res)} 均值={res.premium.mean()*100:.3f}% 中位={res.premium.median()*100:.3f}% "
          f"正溢价比例={(res.premium>0).mean()*100:.1f}%")
    print(res.groupby("strategy")["premium"].agg(
        n="count", mean=lambda s: s.mean() * 100, median=lambda s: s.median() * 100,
        win=lambda s: (s > 0).mean() * 100).round(3).sort_values("mean", ascending=False).to_string())

    print("\n=== 2) 持股 N 日盘中随机卖出收益 ===")
    for N in (1, 3, 4, 5):
        col = f"ret_N{N}_rand"
        if col not in res:
            continue
        g = res.groupby("strategy")[col].agg(
            n="count", mean=lambda s: s.mean() * 100, median=lambda s: s.median() * 100,
            win=lambda s: (s > 0).mean() * 100).round(3).sort_values("mean", ascending=False)
        print(f"\n-- N={N} 整体均值={res[col].mean()*100:.3f}% "
              f"中位={res[col].median()*100:.3f}% 胜率={(res[col]>0).mean()*100:.1f}%")
        print(g.to_string())

    print("\n=== 3) 分持有期整体（score>=3.0）===")
    for N in (1, 3, 4, 5):
        col = f"ret_N{N}_rand"
        print(f"N={N}: 均值={res[col].mean()*100:.3f}% 中位={res[col].median()*100:.3f}% "
              f"胜率={(res[col]>0).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
