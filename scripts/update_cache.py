#!/usr/bin/env python3
"""更新 cache.db：只补当天（一个交易日）的 A 股日线。

流程（默认 = 只写当天）：
  1. 读 config.yaml 找到 cache.db；库/表不存在就建。
  2. 定出「当天」：优先 --date；否则取腾讯行情里最近一个交易日（实时报价
     里带日期，节假日自然退回到上一个交易日）。
  3. 股票池：优先本地 vipdoc；本地为空 -> 联网取沪深京全 A。
  4. 逐只取「当天这一根」日线：本地 vipdoc 有当天 -> 用它；没有 -> 腾讯
     newfqkline 拉当天区间（只留该日一根）。库内已有该日期 -> 跳过。
  5. 单连接串行写：synchronous=OFF + journal=MEMORY，分段 commit。

保留原 vipdoc 模式：
  --full   老行为：整段覆盖（按 vipdoc 最新日逐只增量/全量重写）
  --keep N 每只保留的日线根数（仅 --full 生效）
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import yaml  # noqa: E402

from data.fetcher import _try_vipdoc  # noqa: E402
from data.tdx_local import all_codes  # noqa: E402

KEEP_BARS = 260
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Referer": "https://gu.qq.com/"}


# ==========================================================
# 当天（交易日）判定
# ==========================================================
QUOTE_URL = "https://qt.gtimg.cn/q=sh000001"


def _quote_date(symbol: str = "sh000001"):
    """从腾讯实时行情里取报价日期（YYYYMMDD），失败返回 None。

    节假日会自动返回上一个交易日的日期，因此这就是「最近的交易日」。
    """
    try:
        req = urllib.request.Request(QUOTE_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=10) as r:
            txt = r.read().decode("gbk", "ignore")
        f = txt.split('"')[1].split("~")
        if len(f) > 30 and len(f[30]) >= 8 and f[30][:8].isdigit():
            return f[30][:8]
    except Exception:
        pass
    return None


def resolve_trade_date(explicit: str | None = None) -> str:
    """决定要写的那一天：--date > 行情里最近交易日 > 今天（工作日制）。"""
    d = None
    if explicit:
        d = explicit.replace("-", "")
    if not d:
        d = _quote_date()
    if not d:
        d = time.strftime("%Y%m%d")
    if len(d) != 8 or not d.isdigit():
        raise SystemExit(f"--date 格式应为 YYYYMMDD 或 YYYY-MM-DD，收到：{explicit}")
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


# ==========================================================
# 配置 / 库
# ==========================================================
def load_cfg() -> dict:
    path = os.environ.get("AW_CONFIG", os.path.join(BASE, "config.yaml"))
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def db_path(cfg: dict) -> str:
    p = cfg.get("data", {}).get("db_path", "results/cache.db")
    return p if os.path.isabs(p) else os.path.join(BASE, p)


SCHEMA = """
CREATE TABLE IF NOT EXISTS kline (
    code TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    volume REAL, amount REAL,
    updated REAL,
    PRIMARY KEY (code, date)
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated REAL
);
"""


def ensure_db(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.executescript(SCHEMA)
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def last_dates(conn: sqlite3.Connection, codes: list[str]) -> dict[str, str]:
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


# ==========================================================
# 股票池（本地 vipdoc；本地没有才联网）
# ==========================================================
def local_codes() -> list[str]:
    """本地 vipdoc 股票池（沪/深个股 + 北交所全量含 920/900 新码）。"""
    try:
        codes = set(all_codes(kind="day", stocks_only=True))
    except Exception as e:
        print(f"本地 vipdoc 股票池读取失败: {e}", file=sys.stderr)
        codes = set()
    # 北交所新代码段（920/900）被 tdx_local 的 is_stock 过滤掉了，这里补回
    try:
        import data.tdx_local as tdx
        p = os.path.join(tdx.VIPDOC, "bj", "lday")
        if os.path.isdir(p):
            for fn in os.listdir(p):
                if fn.endswith(".day"):
                    c = fn[2:8]
                    if c.isdigit() and c.startswith(("92", "90")):
                        codes.add(c)
    except Exception:
        pass
    return sorted(codes)


def _get_json(url: str, ref: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={**HEADERS, "Referer": ref})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def net_codes() -> list[str]:
    """联网取全市场 A 股代码：上交所 + 深交所 + 北交所（雪球）。"""
    out: list[str] = []
    seen: set[str] = set()

    def add(code):
        c = str(code).strip().zfill(6)
        if c.isdigit() and c not in seen:
            seen.add(c)
            out.append(c)

    # 上交所
    try:
        url = ("http://query.sse.com.cn/sseQuery/commonQuery.do?"
               "sqlId=COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L&isPagination=true"
               "&pageHelp.pageSize=10000&pageHelp.pageNo=1&pageHelp.beginPage=1"
               "&pageHelp.cacheSize=1&pageHelp.endPage=1")
        js = _get_json(url, "http://www.sse.com.cn/")
        for r in (js.get("pageHelp", {}).get("data") or []):
            if str(r.get("STOCK_TYPE", "1")) != "1":
                continue
            add(r.get("A_STOCK_CODE") or r.get("SECURITY_CODE"))
        print(f"上交所 A股 {len(out)}")
    except Exception as e:
        print(f"上交所列表获取失败: {e}", file=sys.stderr)

    # 深交所
    n0 = len(out)
    try:
        page = 1
        while page <= 200:
            url = ("http://www.szse.cn/api/report/ShowReport/data?"
                   f"SHOWTYPE=JSON&CATALOGID=1110&TABKEY=tab1&PAGENO={page}&random={time.time()}")
            js = _get_json(url, "http://www.szse.cn/")
            meta = (js[0].get("metadata") or {}) if js else {}
            for r in (js[0].get("data") or []):
                add(r.get("agdm"))
            pc = int(meta.get("pagecount") or 1)
            if page >= pc or pc > 1000:
                break
            page += 1
            time.sleep(0.2)
        print(f"深交所 A股 {len(out) - n0}")
    except Exception as e:
        print(f"深交所列表获取失败: {e}", file=sys.stderr)

    # 北交所（雪球）
    n0 = len(out)
    try:
        hdr = {"User-Agent": UA, "Referer": "https://xueqiu.com/"}
        with urllib.request.urlopen(urllib.request.Request("https://xueqiu.com/", headers=hdr),
                                    timeout=15) as r:
            ck = (r.headers.get("Set-Cookie") or "").split(";")[0]
        if ck:
            hdr["Cookie"] = ck
        page = 1
        while page <= 20:
            url = ("https://xueqiu.com/service/v5/stock/screener/quote/list?"
                   f"page={page}&size=100&order=asc&order_by=symbol&market=CN&type=bj")
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=15) as r:
                js = json.loads(r.read().decode("utf-8", "ignore"))
            data = js.get("data") or {}
            lst = data.get("list") or []
            if not lst:
                break
            for x in lst:
                add(str(x.get("symbol", ""))[-6:])
            if len(lst) < 100 or page * 100 >= int(data.get("count") or 0):
                break
            page += 1
            time.sleep(0.3)
        print(f"北交所 A股 {len(out) - n0}")
    except Exception as e:
        print(f"雪球北交所列表失败: {e}", file=sys.stderr)

    return out


def universe(conn: sqlite3.Connection) -> list[str]:
    """股票池：本地 vipdoc 有就用本地，没有才联网；仍为空则退回库内已有个股。"""
    codes = local_codes()
    if codes:
        print(f"股票池来源：本地 vipdoc（{len(codes)} 只）")
        return codes
    codes = net_codes()
    if codes:
        print(f"股票池来源：联网（{len(codes)} 只）")
        return codes
    codes = [r[0] for r in conn.execute("SELECT DISTINCT code FROM kline ORDER BY code")]
    print(f"股票池来源：库内已有（{len(codes)} 只）", file=sys.stderr)
    return codes


# ==========================================================
# 日线：本地 vipdoc 优先，缺失时腾讯 newfqkline
# ==========================================================
def tencent_symbol(code: str) -> str:
    code = str(code).zfill(6)
    if code.startswith(("920", "83", "87", "43")):
        return "bj" + code
    if code.startswith(("60", "68", "90", "50", "51", "56", "58")):
        return "sh" + code
    return "sz" + code


def fetch_kline_tencent(symbol: str, days: int = 2000, retries: int = 3):
    """腾讯日线（不复权）；返回升序 rows（dict: date/open/high/low/close/volume/amount）。"""
    end = time.strftime("%Y-%m-%d")
    beg = time.strftime("%Y-%m-%d", time.localtime(time.time() - 365 * 8 * 86400))
    for attempt in range(retries):
        try:
            qs = urllib.parse.urlencode({"param": f"{symbol},day,{beg},{end},{days},"})
            url = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?" + qs
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as r:
                js = json.loads(r.read().decode("utf-8", "ignore"))
            node = (js.get("data") or {}).get(symbol) or {}
            arr = node.get("day") or []
            rows = []
            for p in arr:
                if len(p) < 6:
                    continue
                try:
                    vol = float(p[5]) * 100.0
                except Exception:
                    vol = 0.0
                amount = 0.0
                if len(p) > 8 and p[8] not in ("", None):
                    try:
                        amount = float(p[8]) * 10000.0
                    except Exception:
                        amount = 0.0
                try:
                    rows.append({
                        "date": str(p[0])[:10],
                        "open": float(p[1]), "high": float(p[3]),
                        "low": float(p[4]), "close": float(p[2]),
                        "volume": vol, "amount": amount,
                    })
                except Exception:
                    continue
            rows.sort(key=lambda x: x["date"])
            return rows
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(min(2 ** attempt, 5) + random.random())
    return None


def fetch_kline_tencent_range(symbol: str, day: str, retries: int = 3):
    """腾讯日线：只取 day（YYYY-MM-DD）这一根，返回 dict 或 None。"""
    d = day.replace("-", "")
    beg = f"{d[:4]}-{d[4:6]}-{d[6:]}"
    end = f"{d[:4]}-{d[4:6]}-{d[6:]}"
    # 结束日 +3 天，避开节假日/时区截断
    try:
        end = time.strftime("%Y-%m-%d", time.localtime(
            time.mktime(time.strptime(beg, "%Y-%m-%d")) + 3 * 86400))
    except Exception:
        end = beg
    for attempt in range(retries):
        try:
            qs = urllib.parse.urlencode({"param": f"{symbol},day,{beg},{end},30,"})
            url = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?" + qs
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as r:
                js = json.loads(r.read().decode("utf-8", "ignore"))
            node = (js.get("data") or {}).get(symbol) or {}
            for p in (node.get("day") or []):
                if len(p) < 6 or str(p[0])[:10] != day:
                    continue
                try:
                    vol = float(p[5]) * 100.0
                except Exception:
                    vol = 0.0
                amount = 0.0
                if len(p) > 8 and p[8] not in ("", None):
                    try:
                        amount = float(p[8]) * 10000.0
                    except Exception:
                        amount = 0.0
                return {
                    "date": day, "open": float(p[1]), "high": float(p[3]),
                    "low": float(p[4]), "close": float(p[2]),
                    "volume": vol, "amount": amount,
                }
            return None
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(min(2 ** attempt, 5) + random.random())
    return None


def _has_day_in_vipdoc(code: str, day: str):
    """vipdoc 里是否已有 day 这一根（只在需要时读，避免无谓 IO）。"""
    try:
        df = _try_vipdoc(code)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    try:
        if str(df["date"].iloc[-1])[:10] == day:
            return df
    except Exception:
        pass
    return None


def read_one_today(code: str, day: str):
    """只取某一天的日线：本地 vipdoc 当天有 -> 用它；否则腾讯当天区间。"""
    try:
        df = _try_vipdoc(code)
    except Exception:
        df = None
    if df is not None and not df.empty:
        try:
            last = str(df["date"].iloc[-1])[:10]
            if last == day:
                r = df.iloc[-1]
                return code, {
                    "date": day,
                    "open": float(r["open"]), "high": float(r["high"]),
                    "low": float(r["low"]), "close": float(r["close"]),
                    "volume": float(r["volume"]), "amount": float(r["amount"]),
                }, "vipdoc"
        except Exception:
            pass
    r = fetch_kline_tencent_range(tencent_symbol(code), day)
    if r:
        return code, r, "tencent"
    return code, None, None


def read_one(code: str, keep: int):
    """并发读单只股票：本地 vipdoc 优先，缺失时联网。返回 (code, df, src) 或 (code, None, None)。"""
    try:
        df = _try_vipdoc(code)
    except Exception:
        df = None
    if df is not None and not df.empty:
        df = df.sort_values("date").reset_index(drop=True)
        if len(df) > keep:
            df = df.tail(keep).reset_index(drop=True)
        return code, df, "vipdoc"
    rows = fetch_kline_tencent(tencent_symbol(code), days=2000)
    if rows:
        if len(rows) > keep:
            rows = rows[-keep:]
        return code, rows, "tencent"
    return code, None, None


# ==========================================================
# 写库
# ==========================================================
INSERT_SQL = ("INSERT OR REPLACE INTO kline "
              "(code,date,open,high,low,close,volume,amount,updated) "
              "VALUES (?,?,?,?,?,?,?,?,?)")


def _dict_row(code: str, r: dict, now: float):
    """单个 K 线 dict → 一条 SQL 参数元组（NaN/inf 统一写 NULL）"""
    def _f(key):
        v = r.get(key)
        if v is None:
            return None
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if v == v and v not in (float("inf"), float("-inf")) else None

    return (code, str(r["date"])[:10], _f("open"), _f("high"), _f("low"),
            _f("close"), _f("volume"), _f("amount"), now)


def rows_payload(code: str, rows, now: float):
    """rows 可为 DataFrame（vipdoc 全量）/ list[dict] / 单个 dict（当天一根）。"""
    if isinstance(rows, dict):
        return [_dict_row(code, rows, now)]
    if isinstance(rows, list):
        return [_dict_row(code, r, now) for r in rows]
    payload = []
    for r in rows.itertuples(index=False):
        payload.append((
            code, str(r.date)[:10],
            float(r.open) if r.open == r.open else None,
            float(r.high) if r.high == r.high else None,
            float(r.low) if r.low == r.low else None,
            float(r.close) if r.close == r.close else None,
            float(r.volume) if r.volume == r.volume else None,
            float(r.amount) if r.amount == r.amount else None,
            now,
        ))
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="更新 cache.db（只补当天 / 全量历史）")
    ap.add_argument("--date", type=str, default="",
                    help="要补的交易日 YYYYMMDD 或 YYYY-MM-DD，默认最近交易日")
    ap.add_argument("--full", action="store_true",
                    help="老行为：按 vipdoc 最新日整段重写（默认只写当天一根）")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写库")
    ap.add_argument("--codes", type=str, default="", help="只处理指定代码，逗号分隔")
    ap.add_argument("--workers", type=int, default=16, help="并发线程数")
    ap.add_argument("--commit-every", type=int, default=500, help="每 N 只提交一次")
    ap.add_argument("--keep", type=int, default=KEEP_BARS, help="每只保留的日线根数（--full）")
    ap.add_argument("--no-online", action="store_true", help="禁止联网，仅用本地 vipdoc")
    ap.add_argument("--vacuum", action="store_true", help="同步后 VACUUM 收缩库文件")
    args = ap.parse_args()

    keep = args.keep
    cfg = load_cfg()
    path = db_path(cfg)
    conn = ensure_db(path)

    # ---- 要写的日期 ----
    day = resolve_trade_date(args.date or None)
    if args.full:
        print(f"模式：全量历史（vipdoc 最新日为准）")
    else:
        print(f"模式：只补当天 · 目标交易日 {day}")

    # ---- 股票池 ----
    if args.codes:
        codes = [c.strip().zfill(6) for c in args.codes.split(",") if c.strip()]
        print(f"股票池：--codes 指定 {len(codes)} 只")
    else:
        codes = universe(conn)
    print(f"股票池 {len(codes)} 只 · 并发 {args.workers} · 每只保留 {keep} 根")
    print(f"库：{path} ({os.path.getsize(path)/1024/1024:.0f} MB)")

    # ---- 只补当天：先看库里是否已经有这一天 ----
    if not args.full:
        have_day = conn.execute(
            "SELECT COUNT(*) FROM kline WHERE date = ?", (day,)).fetchone()[0]
        if have_day:
            print(f"库内已有 {day} 的 {have_day} 只，跳过（如需重刷加 --full 或换 --date）")
            conn.close()
            return

    # ---- 取数 ----
    t0 = time.time()
    pairs = []
    skip_old = skip_missing = 0
    src_counter = Counter()

    if args.full:
        # 老行为：按 vipdoc 最新日整段重写
        print("读取库内最后日期 ...")
        db_last = last_dates(conn, codes)
        print(f"并发读取（vipdoc 优先，缺失走腾讯，{len(codes)} 只）...")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for code, rows, src in ex.map(lambda c: read_one(c, keep), codes):
                if rows is None or (hasattr(rows, "empty") and rows.empty):
                    skip_missing += 1
                    continue
                if isinstance(rows, list):
                    newest = str(rows[-1]["date"])[:10]
                else:
                    newest = str(rows["date"].iloc[-1])[:10]
                if db_last.get(code, "") >= newest:
                    skip_old += 1
                    continue
                src_counter[src] += 1
                pairs.append((code, rows, newest))
    else:
        # 默认：只取 day 这一根
        print(f"并发取 {day} 的日线（vipdoc 当天优先，否则腾讯当天区间，{len(codes)} 只）...")
        # 先扫 vipdoc：当天已有的直接命中，剩下的才走网络（省一半以上请求）
        need_net = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for code, df in ex.map(lambda c: (c, _has_day_in_vipdoc(c, day)), codes):
                if df is not None:
                    try:
                        r = df.iloc[-1]
                        row = {"date": day,
                               "open": float(r["open"]), "high": float(r["high"]),
                               "low": float(r["low"]), "close": float(r["close"]),
                               "volume": float(r["volume"]), "amount": float(r["amount"])}
                        src_counter["vipdoc"] += 1
                        pairs.append((code, row, day))
                        continue
                    except Exception:
                        pass
                need_net.append(code)
        print(f"  vipdoc 命中 {len(pairs)} 只，待联网 {len(need_net)} 只", flush=True)
        if need_net:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                for code, row, src in ex.map(
                        lambda c: (c, fetch_kline_tencent_range(tencent_symbol(c), day), "tencent"),
                        need_net):
                    if row is None:
                        skip_missing += 1
                        continue
                    src_counter[src] += 1
                    pairs.append((code, row, day))
    t_read = time.time() - t0
    print(f"待写入 {len(pairs)} 只（跳过：库内已最新 {skip_old} / 无数据 {skip_missing}）"
          f"· 读取用时 {t_read:.0f}s")
    print("来源分布：" + ", ".join(f"{k}={v}" for k, v in src_counter.most_common()))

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

    # ---- 批量写入 ----
    print("\n开始写入（synchronous=OFF, journal=MEMORY）...")
    conn.execute("PRAGMA journal_mode=MEMORY")
    conn.execute("PRAGMA synchronous=OFF")

    t1 = time.time()
    written = rows_total = 0
    try:
        conn.execute("BEGIN")
        now = time.time()
        for i, (code, rows, _newest) in enumerate(pairs, 1):
            payload = rows_payload(code, rows, now)
            conn.executemany(INSERT_SQL, payload)
            written += 1
            rows_total += len(payload)
            if i % args.commit_every == 0:
                conn.commit()
                conn.execute("BEGIN")
                print(f"  {i}/{len(pairs)} 只 · {rows_total:,} 行 · "
                      f"{time.time()-t1:.0f}s")
        conn.commit()
    except KeyboardInterrupt:
        if conn.in_transaction:
            conn.commit()
        print(f"\n被中断，已提交 {written} 只 / {rows_total:,} 行")
        raise
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        print(f"\n写入失败，已回滚（已处理 {written} 只 / {rows_total:,} 行）",
              file=sys.stderr)
        raise
    finally:
        # PRAGMA 不能在事务内改：先确保事务已收尾（回滚/提交），再恢复
        try:
            if conn.in_transaction:
                conn.rollback()
            conn.execute("PRAGMA journal_mode=DELETE")
            conn.execute("PRAGMA synchronous=NORMAL")
        except Exception as e:
            print(f"恢复 PRAGMA 失败: {e}", file=sys.stderr)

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
