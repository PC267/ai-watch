#!/usr/bin/env python3
"""更新 cache.db：把本地 vipdoc 的日线增量同步进 SQLite。

设计要点（2026-12-14 重写）：
  1. 单遍处理：并发读 vipdoc 后把 DataFrame 直接带进写库阶段，不重读。
     （旧版先并发读一遍统计、再串行重读一遍写库，I/O 翻倍，7 分钟只写了 136 只）
  2. 增量优先：先查每只股票库内最后日期，vipdoc 不比它新就跳过，不做无谓写入。
  3. 批量导入模式：写入期间 PRAGMA synchronous=OFF + journal_mode=MEMORY，
     结束恢复 DELETE/NORMAL。这是 SQLite 大批量导入的标准做法，快 10~100 倍。
  4. 分段提交：每 N 只 commit 一次，进程被中断也不会丢已提交部分。
  5. 单连接串行写：绕开 cache_put_hist 每只 commit 的开销与写锁竞争。

用法：
  python scripts/update_cache.py                 # 增量同步（默认）
  python scripts/update_cache.py --full          # 全量重写（忽略库内已有日期）
  python scripts/update_cache.py --dry-run       # 只统计将更新多少只，不写库
  python scripts/update_cache.py --codes 600000,000001
  python scripts/update_cache.py --workers 24 --commit-every 500
  python scripts/update_cache.py --vacuum        # 同步后 VACUUM 收缩

输出示例：
  股票池 5529 只 · 并发 16 · 增量模式
  库内最后日期 2026-12-08 · vipdoc 最新 2026-12-14
  待更新 5218 只（跳过 311 只：无新数据 309 / vipdoc 缺失 2）
  写入 5218 只 / 1,356,680 行，用时 42s
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import yaml  # noqa: E402

from data.fetcher import _try_vipdoc  # noqa: E402
from data.tdx_local import all_codes  # noqa: E402

KEEP_BARS = 260          # 每只股票保留的日线根数（与线上扫描口径一致）


def load_cfg() -> dict:
    path = os.environ.get("AW_CONFIG", os.path.join(BASE, "config.yaml"))
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def db_path(cfg: dict) -> str:
    p = cfg.get("data", {}).get("db_path", "results/cache.db")
    return p if os.path.isabs(p) else os.path.join(BASE, p)


def last_dates(conn: sqlite3.Connection, codes: list[str]) -> dict[str, str]:
    """批量取每只股票库内最后日期。

    走 `code IN (...)` + GROUP BY，主键 (code,date) 的自动索引可覆盖。
    分组按 code 索引有序，无需 ORDER BY。
    """
    out: dict[str, str] = {}
    step = 500
    for i in range(0, len(codes), step):
        chunk = codes[i: i + step]
        ph = ",".join("?" * len(chunk))
        for code, d in conn.execute(
            f"SELECT code, MAX(date) FROM kline WHERE code IN ({ph}) GROUP BY code",
            chunk,
        ):
            out[code] = d
    return out


def read_one(code: str, keep: int = KEEP_BARS):
    """并发读单只股票的 vipdoc 日线。返回 (code, df) 或 (code, None)。"""
    try:
        df = _try_vipdoc(code)
    except Exception:
        return code, None
    if df is None or df.empty:
        return code, None
    df = df.sort_values("date").reset_index(drop=True)
    if len(df) > keep:
        df = df.tail(keep).reset_index(drop=True)
    return code, df


def main() -> None:
    ap = argparse.ArgumentParser(description="更新 cache.db（vipdoc -> SQLite 增量同步）")
    ap.add_argument("--full", action="store_true", help="全量重写，忽略库内已有最后日期")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写库")
    ap.add_argument("--codes", type=str, default="", help="只处理指定代码，逗号分隔")
    ap.add_argument("--workers", type=int, default=16, help="并发读线程数")
    ap.add_argument("--commit-every", type=int, default=500, help="每 N 只提交一次")
    ap.add_argument("--keep", type=int, default=KEEP_BARS, help="每只保留的日线根数")
    ap.add_argument("--vacuum", action="store_true", help="同步后 VACUUM 收缩库文件")
    args = ap.parse_args()

    keep = args.keep

    cfg = load_cfg()
    path = db_path(cfg)
    if not os.path.exists(path):
        print(f"库不存在：{path}", file=sys.stderr)
        sys.exit(1)

    # ---- 股票池 ----
    if args.codes:
        codes = [c.strip().zfill(6) for c in args.codes.split(",") if c.strip()]
    else:
        codes = all_codes(kind="day", stocks_only=True)
    print(f"股票池 {len(codes)} 只 · 并发 {args.workers} · "
          f"{'全量' if args.full else '增量'}模式 · 每只保留 {keep} 根")
    print(f"库：{path} ({os.path.getsize(path)/1024/1024:.0f} MB)")

    conn = sqlite3.connect(path, timeout=60)
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=NORMAL")

    # ---- 增量筛选：只挑 vipdoc 比库内新的 ----
    t0 = time.time()
    if args.full:
        db_last = {}
    else:
        print("读取库内最后日期 ...")
        db_last = last_dates(conn, codes)

    print(f"并发读取 vipdoc（{len(codes)} 只）...")
    pairs = []
    skip_old = skip_missing = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for code, df in ex.map(lambda c: read_one(c, keep), codes):
            if df is None or df.empty:
                skip_missing += 1
                continue
            newest = str(df["date"].iloc[-1])[:10]
            if not args.full and db_last.get(code, "") >= newest:
                skip_old += 1
                continue
            pairs.append((code, df, newest))

    t_read = time.time() - t0
    print(f"待写入 {len(pairs)} 只（跳过：库内已最新 {skip_old} / vipdoc 缺失 {skip_missing}）"
          f"· 读取用时 {t_read:.0f}s")

    if not pairs:
        print("无需更新")
        conn.close()
        return

    newest_dist = Counter(p[2] for p in pairs)
    print("将写入的最新日期分布（前 5）：")
    for k in sorted(newest_dist, reverse=True)[:5]:
        print(f"   {k}: {newest_dist[k]} 只")

    if args.dry_run:
        print("\n干跑结束，未写入")
        conn.close()
        return

    # ---- 批量写入：关同步 + 内存 journal，分段提交 ----
    print("\n开始写入（synchronous=OFF, journal=MEMORY）...")
    conn.execute("PRAGMA journal_mode=MEMORY")
    conn.execute("PRAGMA synchronous=OFF")

    t1 = time.time()
    written = rows_total = 0
    sql = ("INSERT OR REPLACE INTO kline "
           "(code,date,open,high,low,close,volume,amount,updated) "
           "VALUES (?,?,?,?,?,?,?,?,?)")
    try:
        conn.execute("BEGIN")
        now = time.time()
        for i, (code, df, _newest) in enumerate(pairs, 1):
            payload = [
                (
                    code,
                    str(r.date)[:10],
                    float(r.open) if r.open == r.open else None,
                    float(r.high) if r.high == r.high else None,
                    float(r.low) if r.low == r.low else None,
                    float(r.close) if r.close == r.close else None,
                    float(r.volume) if r.volume == r.volume else None,
                    float(r.amount) if r.amount == r.amount else None,
                    now,
                )
                for r in df.itertuples(index=False)
            ]
            conn.executemany(sql, payload)
            written += 1
            rows_total += len(payload)
            if i % args.commit_every == 0:
                conn.commit()
                conn.execute("BEGIN")
                print(f"  {i}/{len(pairs)} 只 · {rows_total:,} 行 · "
                      f"{time.time()-t1:.0f}s")
        conn.commit()
    except KeyboardInterrupt:
        conn.commit()
        print(f"\n被中断，已提交 {written} 只 / {rows_total:,} 行")
        raise
    finally:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=NORMAL")

    print(f"\n写入完成：{written} 只 / {rows_total:,} 行，用时 {time.time()-t1:.0f}s")

    # ---- 结果核对 ----
    total = conn.execute("SELECT COUNT(*) FROM kline").fetchone()[0]
    print(f"库总行数：{total:,}")
    print("最近 6 个交易日：")
    for d, n in conn.execute(
        "SELECT date, COUNT(*) FROM kline GROUP BY date ORDER BY date DESC LIMIT 6"
    ):
        print(f"   {d}: {n} 只")

    if args.vacuum:
        print("\nVACUUM 中 ...")
        conn.execute("VACUUM")
        print(f"收缩完成：{os.path.getsize(path)/1024/1024:.0f} MB")

    conn.close()


if __name__ == "__main__":
    main()
