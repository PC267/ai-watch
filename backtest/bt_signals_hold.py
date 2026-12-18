"""按 signals.csv 信号明细做「发现信号→次日开盘买入」的持有收益统计

口径：
  T   = 信号日（signals.csv 的 date）
  T+1 = 下一个交易日
  买入 = T+1 开盘价（开盘溢价 = T+1 开盘 / T 收盘 - 1）
  卖出 = 持股 N 个交易日（N=3,4,5）后，在盘中随机时点卖出。
         用日线 high/low 的随机分位近似「盘中随机卖出价」：
           price = low + u*(high-low), u ~ U(0,1)
  收益 = 卖出价 / 买入价 - 1

用法: python bt_signals_hold.py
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

# 策略名繁简统一
NORM = {
    "縮量回踩": "缩量回踩",
    "老鴨頭": "老鸭头",
    "截面優選": "截面优选",
    "强势趋势": "强势趋势",
}


def norm_strategy(s: str) -> str:
    s = str(s).strip()
    return NORM.get(s, s)


def load_signals() -> pd.DataFrame:
    df = pd.read_csv(SIG, dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)
    df["strategy"] = df["strategy"].map(norm_strategy)
    df["date"] = pd.to_datetime(df["date"])
    # 同一 (date, code, strategy) 去重，保留首次出现
    df = df.sort_values(["date", "time"]).drop_duplicates(["date", "code", "strategy"], keep="first")
    return df.reset_index(drop=True)


def main() -> None:
    sig = load_signals()
    print(f"信号条数(去重后): {len(sig)}, 区间 {sig.date.min().date()} ~ {sig.date.max().date()}")
    print(sig["strategy"].value_counts().to_string())

    # 交易日历（用上证指数或全部交易日 union）
    cal = sorted(read_code("600000", "day").dt.dt.normalize().tolist())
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
        if t0 not in idx_of:
            ti = np.searchsorted(cal.values, np.datetime64(t0))
            if ti >= len(cal):
                continue
            d0 = cal[ti]
        else:
            d0 = t0
        i0 = idx_of[d0]
        if i0 + 1 >= len(cal):
            continue
        buy_day = cal[i0 + 1]
        if buy_day not in d.index or d0 not in d.index:
            continue

        c0 = float(d.loc[d0, "close"])
        o1 = float(d.loc[buy_day, "open"])
        if c0 <= 0 or o1 <= 0:
            continue
        prem = o1 / c0 - 1.0

        rec = {
            "date": d0.date(), "code": code, "name": r["name"],
            "strategy": r["strategy"], "score": r["score"],
            "signal_price": r["price"], "close_T": c0,
            "open_T1": o1, "premium": prem,
        }

        # 持股 N 个交易日（T+1 买入当天算第 1 天）
        for N in (1, 3, 4, 5):
            i_sell = i0 + N  # 买入日 i0+1，第 N 天 = i0+N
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
    res.to_csv(os.path.join(RESULTS, "signal_hold_bt.csv"), index=False, encoding="utf-8-sig")
    print(f"\n可回测信号: {len(res)} / {len(sig)}")

    print("\n=== 1) 次日开盘溢价 ===")
    print(f"整体: n={len(res)} 均值={res.premium.mean()*100:.3f}% 中位={res.premium.median()*100:.3f}% "
          f"胜率(>0)={(res.premium>0).mean()*100:.1f}%")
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
            win=lambda s: (s > 0).mean() * 100)
        g = g.round(3).sort_values("mean", ascending=False)
        print(f"\n-- N={N} (随机价) 整体均值={res[col].mean()*100:.3f}% 中位={res[col].median()*100:.3f}% 胜率={(res[col]>0).mean()*100:.1f}%")
        print(g.to_string())

    print("\n=== 3) 收盘价基准（N 日） ===")
    for N in (1, 3, 4, 5):
        col = f"ret_N{N}_close"
        if col in res:
            print(f"N={N}: 均值={res[col].mean()*100:.3f}% 中位={res[col].median()*100:.3f}% 胜率={(res[col]>0).mean()*100:.1f}%")

    print("\n=== 4) 各策略综合（N=5 随机卖，按均值） ===")
    g = res.groupby("strategy").agg(
        n=("code", "count"),
        prem=("premium", lambda s: s.mean() * 100),
        r5=("ret_N5_rand", lambda s: s.mean() * 100),
        w5=("ret_N5_rand", lambda s: (s > 0).mean() * 100),
    ).round(3).sort_values("r5", ascending=False)
    print(g.to_string())


if __name__ == "__main__":
    main()
