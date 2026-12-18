"""拉取 signals.csv 涉及股票的 5 分钟线，缓存到 results/min_cache/{code}.csv"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

CACHE = os.path.join(BASE, "results", "min_cache")
SIG = os.path.join(BASE, "results", "signals.csv")


def fetch(code: str):
    import akshare as ak

    p = os.path.join(CACHE, f"{code}.csv")
    if os.path.exists(p) and os.path.getsize(p) > 500:
        return code, "skip"
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_hist_min_em(
                symbol=code, start_date="2026-11-25 09:15:00",
                end_date="2026-12-19 15:00:00", period="5", adjust="")
            if df is None or df.empty:
                return code, "empty"
            df.to_csv(p, index=False)
            return code, f"ok {len(df)}"
        except Exception as e:
            time.sleep(1.5 * (attempt + 1))
            err = f"{type(e).__name__}:{e}"
    return code, f"fail {err}"


def main():
    os.makedirs(CACHE, exist_ok=True)
    s = pd.read_csv(SIG, dtype={"code": str})
    codes = sorted(s["code"].str.zfill(6).unique())
    print(f"代码数 {len(codes)}")
    done = fail = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch, c): c for c in codes}
        for i, f in enumerate(as_completed(futs), 1):
            c, st = f.result()
            if st.startswith("fail"):
                fail += 1
                print("FAIL", c, st)
            done += 1
            if i % 50 == 0:
                print(f"{i}/{len(codes)} fail={fail}")
    print("done", done, "fail", fail)


if __name__ == "__main__":
    main()
