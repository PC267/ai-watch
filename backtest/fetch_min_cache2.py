"""用 TdxAiData 批量拉 signals.csv 涉及股票的 5 分钟线，缓存到 results/min_cache/*.parquet"""
from __future__ import annotations

import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

CACHE = os.path.join(BASE, "results", "min_cache")
SIG = os.path.join(BASE, "results", "signals.csv")


def suffix(code: str) -> str:
    c = str(code).zfill(6)
    if c[0] == "6":
        return "SH"
    if c[0] in "023":
        return "SZ"
    return "BJ"


def main():
    from tdxaidata import tqs

    os.makedirs(CACHE, exist_ok=True)
    s = pd.read_csv(SIG, dtype={"code": str})
    codes = sorted(s["code"].str.zfill(6).unique())
    todo = [c for c in codes if not os.path.exists(os.path.join(CACHE, f"{c}.parquet"))]
    print(f"总 {len(codes)}，待拉 {len(todo)}")

    B = 200
    for i in range(0, len(todo), B):
        batch = todo[i:i + B]
        syms = [f"{c}.{suffix(c)}" for c in batch]
        d = tqs.get_market_data(
            field_list=["Open", "High", "Low", "Close", "Volume", "Amount"],
            stock_list=syms, period="5m",
            start_time="20261120", end_time="20261220")
        if not d:
            print("empty batch", i)
            continue
        cl = d["Close"]
        n = 0
        for sym in syms:
            if sym not in cl.columns:
                continue
            code = sym.split(".")[0]
            df = pd.DataFrame({
                "dt": cl.index,
                "open": d["Open"][sym].values,
                "high": d["High"][sym].values,
                "low": d["Low"][sym].values,
                "close": d["Close"][sym].values,
                "volume": d["Volume"][sym].values if "Volume" in d else None,
                "amount": d["Amount"][sym].values if "Amount" in d else None,
            }).dropna(subset=["close"])
            if len(df) > 20:
                df.to_parquet(os.path.join(CACHE, f"{code}.parquet"), index=False)
                n += 1
        print(f"batch {i}-{i+len(batch)}: saved {n}/{len(batch)}")

    print("files:", len(os.listdir(CACHE)))


if __name__ == "__main__":
    main()
