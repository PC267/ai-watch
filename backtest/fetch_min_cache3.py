"""用新浪分钟接口批量拉 signals.csv 涉及股票的 5 分钟线，缓存到 results/min_cache/*.parquet"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

CACHE = os.path.join(BASE, "results", "min_cache")
SIG = os.path.join(BASE, "results", "signals.csv")


def sym(code: str) -> str:
    c = str(code).zfill(6)
    if c[0] == "6":
        return "sh" + c
    if c[0] in "023":
        return "sz" + c
    return "bj" + c


def fetch(code: str):
    p = os.path.join(CACHE, f"{code}.parquet")
    if os.path.exists(p) and os.path.getsize(p) > 500:
        return code, "skip"
    import akshare as ak
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_minute(symbol=sym(code), period="5", adjust="")
            if df is None or df.empty:
                return code, "empty"
            df = df.rename(columns={"day": "dt"})
            df["dt"] = pd.to_datetime(df["dt"])
            if df["dt"].max() < pd.Timestamp("2026-12-10"):
                return code, "stale"
            df.to_parquet(p, index=False)
            return code, f"ok {len(df)}"
        except Exception as e:
            time.sleep(1.0 * (attempt + 1))
            err = f"{type(e).__name__}:{str(e)[:80]}"
    return code, f"fail {err}"


def main():
    os.makedirs(CACHE, exist_ok=True)
    s = pd.read_csv(SIG, dtype={"code": str})
    codes = sorted(s["code"].str.zfill(6).unique())
    todo = [c for c in codes if not os.path.exists(os.path.join(CACHE, f"{c}.parquet"))]
    print(f"总 {len(codes)}，待拉 {len(todo)}", flush=True)

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, (c, st) in enumerate(ex.map(fetch, todo), 1):
            if st.startswith("fail") or st in ("empty", "stale"):
                fail += 1
                print("BAD", c, st, flush=True)
            else:
                ok += 1
            if i % 50 == 0:
                print(f"{i}/{len(todo)} ok={ok} bad={fail}", flush=True)
    print("done", ok, "bad", fail, "files", len(os.listdir(CACHE)), flush=True)


if __name__ == "__main__":
    main()
