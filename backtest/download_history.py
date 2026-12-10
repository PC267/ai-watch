"""历史数据下载器 —— 把全市场日线灌进 results/cache.db（供长期回测用）

背景
    data/fetcher.py 的 _fetch_hist_net() 为了盘中性能，会把读到的日线
    强制截断到最近 260 根（见确认逻辑），所以 cache.db 里绝大部分股票
    只有 1-2 年数据，做不了 11 年回测。

    本脚本绕开这个截断，直接从本地通达信 vipdoc（最深，2015 年起）
    或腾讯接口拉全量历史，写进 cache.db。

数据源优先级
    1. 本地 vipdoc  /vol1/1000/docker/TDX-Data/vipdoc  （最快、最深，推荐）
    2. 腾讯接口     （vipdoc 缺该股时兜底，只返回约 640 根）

用法
    # 全市场，默认 vipdoc 优先（几分钟）
    python download_history.py

    # 只补缓存里历史不足 1000 根的
    python download_history.py --min-bars 1000

    # 指定股票
    python download_history.py --codes 000001,600519,300750

    # 强制只用本地 vipdoc（不联网）
    python download_history.py --offline

    # 只统计不写入
    python download_history.py --dry-run

    # 指定目标库（默认 results/cache.db）
    python download_history.py --db results/cache_hist.db

注意
    · 写入用 INSERT OR REPLACE，不删旧数据
    · 默认保留每只股票的全部历史（不截断）；--max-bars 可限制
    · 并发读写 SQLite 会锁库，脚本内部用单连接串行写，读用多线程
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)

from data.fetcher import _fetch_hist_net  # noqa: E402
from data.tdx_local import all_codes, read_code  # noqa: E402

DB_DEFAULT = os.path.join(BASE, "results", "cache.db")


# ==========================================================
# 数据源
# ==========================================================
def read_vipdoc(code: str) -> pd.DataFrame:
    """本地通达信日线（全量，最深可到 2015 年）"""
    try:
        df = read_code(code, "day")
        if df is None or df.empty:
            return pd.DataFrame()
        out = pd.DataFrame({
            "date": df["dt"],
            "open": df["open"], "high": df["high"], "low": df["low"],
            "close": df["close"], "volume": df["volume"], "amount": df["amount"],
        })
        return out.sort_values("date").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def read_tencent(code: str, days: int = 640) -> pd.DataFrame:
    """腾讯日线兜底（vipdoc 缺失时用；注意要绕开 260 根截断）"""
    try:
        from data.fetcher import _fetch_hist_net  # noqa
        # 直接调用底层网络函数会截断到 260，这里自己请求
        from data.fetcher import to_market_symbol, _thread_session
        sym = to_market_symbol(code)
        url = (
            "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
            f"?param={sym},day,,,{days}"
        )
        r = _thread_session().get(url, timeout=10)
        j = r.json()
        data = j.get("data", {})
        node = data.get(sym, {}) if isinstance(data, dict) else {}
        rows = node.get("qfqday") or node.get("day") or []
        if not rows:
            return pd.DataFrame()
        recs = []
        for row in rows:
            recs.append({
                "date": pd.to_datetime(row[0]),
                "open": float(row[1]), "close": float(row[2]),
                "high": float(row[3]), "low": float(row[4]),
                "volume": float(row[5]) * 100,
                "amount": float(row[6]) if len(row) > 6 else 0.0,
            })
        return pd.DataFrame(recs).sort_values("date").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


# ==========================================================
# 数据库
# ==========================================================
def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS kline (
               code TEXT NOT NULL,
               date TEXT NOT NULL,
               open REAL, high REAL, low REAL, close REAL,
               volume REAL, amount REAL,
               updated REAL,
               PRIMARY KEY (code, date)
           )"""
    )
    conn.commit()


def existing_bar_counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute("SELECT code, COUNT(*) FROM kline GROUP BY code").fetchall()
    return {r[0]: r[1] for r in rows}


def write_rows(conn: sqlite3.Connection, code: str, df: pd.DataFrame,
               max_bars: int | None = None) -> int:
    """把一只股票的日线写入库（INSERT OR REPLACE），返回写入行数"""
    if df is None or df.empty:
        return 0
    d = df.sort_values("date").reset_index(drop=True)
    if max_bars and len(d) > max_bars:
        d = d.tail(max_bars).reset_index(drop=True)
    now = time.time()
    recs = [
        (code, pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
         float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]),
         float(r["volume"]), float(r["amount"]), now)
        for _, r in d.iterrows()
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO kline "
        "(code,date,open,high,low,close,volume,amount,updated) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        recs,
    )
    return len(recs)


# ==========================================================
# 主流程
# ==========================================================
def run(targets: list[str], db: str, offline: bool, max_bars: int | None,
        workers: int, dry_run: bool, log=print) -> dict:
    os.makedirs(os.path.dirname(db), exist_ok=True)
    conn = sqlite3.connect(db, timeout=60)
    ensure_schema(conn)
    before = existing_bar_counts(conn)
    log(f"目标库 {db}")
    log(f"现有股票 {len(before)} 只，总行数 {sum(before.values()):,}")

    if not targets:
        log("未指定股票，使用 vipdoc 全量清单 ...")
        targets = all_codes("day")
        log(f"vipdoc 清单 {len(targets)} 只")

    # 先去重排序
    targets = sorted({str(c).zfill(6) for c in targets})
    log(f"待处理 {len(targets)} 只，并发 {workers}")

    if dry_run:
        log("\n[dry-run] 只读取不写库")
        sample = targets[:50]
        ok = 0
        for c in sample:
            df = read_vipdoc(c) if not offline else read_vipdoc(c)
            if not df.empty:
                ok += 1
        log(f"抽样 {len(sample)} 只，vipdoc 命中 {ok}")
        conn.close()
        return {"dry_run": True, "sampled": len(sample), "hit": ok}

    stats = {"from_vipdoc": 0, "from_tencent": 0, "miss": 0,
             "rows_written": 0, "failed": []}
    t0 = time.time()

    # 读用多线程（纯文件 IO），写用主线程串行（避免 SQLite 锁）
    def fetch_one(code: str):
        df = read_vipdoc(code)
        if not df.empty:
            return code, df, "vipdoc"
        if offline:
            return code, pd.DataFrame(), "miss"
        df = read_tencent(code)
        if not df.empty:
            return code, df, "tencent"
        return code, pd.DataFrame(), "miss"

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for code, df, src in ex.map(fetch_one, targets):
            done += 1
            if src == "miss" or df.empty:
                stats["miss"] += 1
                stats["failed"].append(code)
            else:
                stats["from_vipdoc" if src == "vipdoc" else "from_tencent"] += 1
                try:
                    stats["rows_written"] += write_rows(conn, code, df, max_bars)
                except Exception as e:
                    stats["failed"].append(code)
                    if os.environ.get("AW_DEBUG"):
                        log(f"  写库失败 {code}: {e}")
            if done % 500 == 0:
                conn.commit()
                log(f"  进度 {done}/{len(targets)}  已写 {stats['rows_written']:,} 行  "
                    f"耗时 {time.time()-t0:.0f}s")
    conn.commit()

    after = existing_bar_counts(conn)
    log(f"\n完成，耗时 {time.time()-t0:.0f}s")
    log(f"  vipdoc {stats['from_vipdoc']} 只 / 腾讯 {stats['from_tencent']} 只 / "
        f"缺失 {stats['miss']} 只")
    log(f"  写入 {stats['rows_written']:,} 行")
    log(f"  库内股票 {len(after)} 只，总行数 {sum(after.values()):,}")

    # 历史深度分布
    if after:
        dist = {}
        for n in after.values():
            if n >= 2000: dist["≥2000根(8年+)"] = dist.get("≥2000根(8年+)", 0) + 1
            elif n >= 1000: dist["1000-2000根"] = dist.get("1000-2000根", 0) + 1
            elif n >= 500: dist["500-1000根"] = dist.get("500-1000根", 0) + 1
            elif n >= 260: dist["260-500根"] = dist.get("260-500根", 0) + 1
            else: dist["<260根"] = dist.get("<260根", 0) + 1
        log("  历史深度分布:")
        for k in ("≥2000根(8年+)", "1000-2000根", "500-1000根", "260-500根", "<260根"):
            if k in dist:
                log(f"    {k:<16} {dist[k]:>5} 只")

    conn.close()
    return stats


def main():
    ap = argparse.ArgumentParser(description="下载全市场日线历史到 cache.db")
    ap.add_argument("--codes", default="", help="逗号分隔的股票代码；空=全市场")
    ap.add_argument("--db", default=DB_DEFAULT, help="目标数据库路径")
    ap.add_argument("--min-bars", type=int, default=0,
                    help="只处理库内现有行数少于该值的股票（0=全部）")
    ap.add_argument("--max-bars", type=int, default=0,
                    help="每只最多写入 N 根（0=全量不截断）")
    ap.add_argument("--offline", action="store_true", help="只用本地 vipdoc，不联网")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写库")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    if a.codes.strip():
        targets = [c.strip() for c in a.codes.split(",") if c.strip()]
    else:
        targets = []
        # 需要按 min-bars 过滤时先读库
        if a.min_bars > 0 and os.path.exists(a.db):
            conn = sqlite3.connect(a.db, timeout=30)
            ensure_schema(conn)
            have = existing_bar_counts(conn)
            conn.close()
            pool = all_codes("day")
            targets = [c for c in pool if have.get(c, 0) < a.min_bars]
            print(f"库内已有 {len(have)} 只，其中 {len(targets)} 只历史不足 {a.min_bars} 根")

    run(targets, a.db, a.offline, a.max_bars or None, a.workers, a.dry_run)


if __name__ == "__main__":
    main()
