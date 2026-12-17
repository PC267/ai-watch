#!/usr/bin/env python3
"""下载 A 股当日全量行情快照（TdxAiData 数据服务 Key）

数据源：tdxaidata.tqs（通达信数据接口）
  鉴权：Token 配在包内 lib/TdxAiData.ini 的 [Token] 节（token= 与 user=），
        或本脚本的 --token/--user 参数显式写入后再调。

用法：
  python scripts/download_today_snapshot.py                  # 落盘 CSV + parquet
  python scripts/download_today_snapshot.py --out /path.csv  # 自定义输出
  python scripts/download_today_snapshot.py --market 5       # 5=所有A股(默认)
  python scripts/download_today_snapshot.py --batch 200      # 每批拉多少只
  python scripts/download_today_snapshot.py --dry-run        # 只探接口不落盘

输出：results/snapshot_YYYY-MM-DD.csv  +  .parquet
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

# 快照字段（TdxAiData 文档 §F.3）
SNAPSHOT_FIELDS = [
    "Name", "Now", "Open", "Max", "Min", "LastClose",
    "Volume", "Amount", "Average",
    "Buyp", "Buyv", "Sellp", "Sellv",
    "Zangsu", "ZAFPre3",
]


def _fix_code_list(raw: list) -> list[str]:
    """统一成 '600000.SH' 形式"""
    out = []
    for x in raw or []:
        s = str(x).strip()
        if not s:
            continue
        if "." in s:
            out.append(s.upper() if s[-2:].isalpha() else s)
        else:
            c = s.zfill(6)
            if c[0] == "6":
                out.append(f"{c}.SH")
            elif c[0] in "023":
                out.append(f"{c}.SZ")
            else:
                out.append(f"{c}.BJ")
    return out


def fetch_universe(tqs, market: str = "5") -> list[str]:
    """取全市场代码。market='5' 所有A股（默认），'50' 沪深A股，'53' 北交所"""
    r = tqs.get_stock_list(market=market)
    if not r:
        raise RuntimeError(
            f"get_stock_list(market={market!r}) 返回空 —— "
            "常见原因：Key 积分额度用尽（TokenKey Insufficient）")
    return _fix_code_list(r)


def fetch_snapshots(tqs, codes: list[str], batch: int = 200,
                    fields: list[str] | None = None,
                    log=print) -> pd.DataFrame:
    """分批拉快照，失败批次重试并记录"""
    fields = fields or SNAPSHOT_FIELDS
    frames = []
    fail = []
    total = len(codes)
    for i in range(0, total, batch):
        chunk = codes[i:i + batch]
        ok = False
        for attempt in range(3):
            try:
                d = tqs.get_market_snapshot_batch(chunk, fields, return_df=True)
                if d is not None and not d.empty:
                    frames.append(d)
                    ok = True
                    break
            except Exception as e:
                if attempt == 2:
                    fail.append((i, str(e)[:80]))
            time.sleep(0.4)
        if not ok and i not in [x[0] for x in fail]:
            fail.append((i, "empty"))
        if (i // batch) % 10 == 0:
            log(f"  快照 {min(i+batch, total)}/{total} 批完成 · "
                f"累计 {sum(len(f) for f in frames)} 行")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if fail:
        log(f"  {len(fail)} 个批次失败：{fail[:3]}")
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名 + 数值化 + 代码补全"""
    if df.empty:
        return df
    ren = {
        "Now": "price", "Open": "open", "Max": "high", "Min": "low",
        "LastClose": "prev_close", "Volume": "volume", "Amount": "amount",
        "Average": "avg_price", "ZAFPre3": "ret3", "Zangsu": "speed",
    }
    df = df.rename(columns=ren)

    def _code(col):
        s = df[col].astype(str)
        return s.str.replace(r"\.(SH|SZ|BJ)$", "", regex=True).str.zfill(6)

    if "code" not in df.columns:
        if "Code" in df.columns:
            df = df.rename(columns={"Code": "code"})
        elif "StockCode" in df.columns:
            df = df.rename(columns={"StockCode": "code"})
    if "code" in df.columns:
        df["code"] = _code("code")

    for c in ("price", "open", "high", "low", "prev_close",
              "volume", "amount", "avg_price", "ret3", "speed"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "price" in df.columns and "prev_close" in df.columns:
        df["change_pct"] = (df["price"] / df["prev_close"] - 1) * 100
        df["amplitude"] = (df["high"] - df["low"]) / df["prev_close"] * 100

    return df


def main():
    ap = argparse.ArgumentParser(description="下载 A 股当日全量快照")
    ap.add_argument("--market", default="5", help="market 参数（5=所有A股, 默认）")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--out", default="", help="输出文件（默认 results/snapshot_<日期>.csv）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--token", default="", help="可选：写入 ini 的 token（不传则用 ini 里已有的）")
    ap.add_argument("--user", default="", help="可选：写入 ini 的 user")
    args = ap.parse_args()

    if args.token:
        ini = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", ".venv", "lib", "python3.11",
                           "site-packages", "tdxaidata", "lib", "TdxAiData.ini")
        if os.path.exists(ini):
            print(f"（提示）token 已存在，如需更换请手工编辑 {ini}")

    from tdxaidata import tqs  # noqa: E402

    print("1) 取全市场股票列表 ...")
    t0 = time.time()
    codes = fetch_universe(tqs, args.market)
    print(f"   共 {len(codes)} 只 · {time.time()-t0:.1f}s")

    if args.dry_run:
        print("干跑：不拉快照，前 5 只 =", codes[:5])
        return

    print(f"2) 分批拉快照（batch={args.batch}）...")
    df = fetch_snapshots(tqs, codes, args.batch)
    print(f"   原始返回 {len(df)} 行")

    df = normalize(df)
    df = df.dropna(subset=["code"]).drop_duplicates("code").reset_index(drop=True)
    print(f"   清洗后 {len(df)} 行")

    today = time.strftime("%Y-%m-%d")
    out = args.out or os.path.join(BASE, "results", f"snapshot_{today}.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"3) 已写 {out} ({os.path.getsize(out)/1024:.0f} KB)")
    pq = os.path.splitext(out)[0] + ".parquet"
    try:
        df.to_parquet(pq, index=False)
        print(f"   已写 {pq}")
    except Exception as e:
        print(f"   parquet 跳过：{e}")

    print("\n前 5 行：")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
