"""AI 盯盘 · 数据层

多源降级行情获取：
  tencent -> sina -> eastmoney
同一时刻优先用腾讯（低延迟高稳定），失败自动切换。
历史日线走东财（带 SQLite 磁盘缓存 + TTL），并做失败降级到腾讯日线接口。
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Iterable

import numpy as np
import pandas as pd
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_HEADERS = {"User-Agent": _UA}

# 东财限流标记（全局共享）
_EM_BANNED_UNTIL = 0.0
_EM_LOCK = threading.Lock()

# 全市场股票池内存缓存
_UNIVERSE_CACHE: dict[str, object] = {"df": None, "ts": 0.0}
_UNIVERSE_LOCK = threading.Lock()


_SESSION_LOCAL = threading.local()


def _thread_session() -> requests.Session:
    """线程级 Session 复用连接（keep-alive），批量拉日线提速关键"""
    s = getattr(_SESSION_LOCAL, "sess", None)
    if s is None:
        s = requests.Session()
        s.headers.update(_HEADERS)
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=64, pool_maxsize=64, max_retries=0
        )
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _SESSION_LOCAL.sess = s
    return s


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(_HEADERS)
    return s


def _validate_spot_data(df: pd.DataFrame) -> pd.DataFrame:
    """验证并标记数据质量问题
    
    检查：
    1. 必要字段是否存在
    2. 价格一致性（确保 price = prev_close * (1 + change_pct/100) 近似成立）
    3. 数据完整性
    
    返回：
    - 添加 price_quality 列：'consistent' 或 'inconsistent'
    - 添加 data_quality 列：'complete' 或 'incomplete'
    """
    # 1. 检查必要字段是否存在
    required_fields = ["price", "prev_close", "open", "high", "low", "volume", "amount"]
    for field in required_fields:
        if field not in df.columns:
            df[field] = 0.0
    
    # 2. 检查价格一致性（确保 price = prev_close * (1 + change_pct/100) 近似成立）
    df["price_quality"] = "consistent"
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["prev_close"] = pd.to_numeric(df["prev_close"], errors="coerce")
    df["change_pct"] = pd.to_numeric(df["change_pct"], errors="coerce")
    
    # 标记不一致的行（仅在价格与昨收均为正、且涨跌幅已知时比较）
    # 容差说明：行情源 change_pct 通常只保留 2 位小数，与 price/prev_close 计算值
    # 存在四舍五入误差（实测最大约 0.005 个百分点），故容差取 0.01 个百分点。
    valid = (df["prev_close"] > 0) & (df["price"] > 0) & df["change_pct"].notna()
    calc_pct = (df["price"] / df["prev_close"].where(df["prev_close"] > 0) - 1) * 100
    inconsistent_mask = valid & ((calc_pct - df["change_pct"]).abs() > 0.01)
    df.loc[inconsistent_mask, "price_quality"] = "inconsistent"
    
    # 3. 检查数据完整性
    df["data_quality"] = "complete"
    df["data_quality"] = df.apply(
        lambda row: "incomplete" if pd.isna(row["price"]) or pd.isna(row["prev_close"]) else "complete", 
        axis=1
    )
    
    return df


# ==========================================================
# SQLite 缓存
# ==========================================================
_DB_INIT_LOCK = threading.Lock()
_DB_INITED = False


def _db_path(cfg: dict | None = None) -> str:
    p = "results/cache.db"
    if cfg:
        p = cfg.get("data", {}).get("db_path", p)
    if not os.path.isabs(p):
        p = os.path.join(BASE, p)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _get_conn(cfg: dict | None = None) -> sqlite3.Connection:
    global _DB_INITED
    conn = sqlite3.connect(_db_path(cfg), timeout=10, check_same_thread=False)
    with _DB_INIT_LOCK:
        if not _DB_INITED:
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
            conn.execute(
                """CREATE TABLE IF NOT EXISTS meta (
                       key TEXT PRIMARY KEY,
                       value TEXT,
                       updated REAL
                   )"""
            )
            # 不再建 idx_code：主键 (code,date) 的自动索引已能覆盖
            # `WHERE code IN (...)` 与 `WHERE code=? ORDER BY date`，
            # 额外索引白占 41MB 并拖慢写入（已实测并删除）。
            conn.commit()
            _DB_INITED = True
    return conn


def cache_get_hist(code: str, ttl: int, cfg: dict | None = None) -> pd.DataFrame | None:
    """从 SQLite 读日线缓存；超过 ttl 秒视为过期。"""
    try:
        conn = _get_conn(cfg)
        cur = conn.execute(
            "SELECT date, open, high, low, close, volume, amount, updated "
            "FROM kline WHERE code=? ORDER BY date",
            (code,),
        )
        rows = cur.fetchall()
        conn.close()
        if not rows:
            return None
        newest = max(r[7] or 0 for r in rows)
        if time.time() - newest > ttl:
            return None
        df = pd.DataFrame(
            rows,
            columns=["date", "open", "high", "low", "close", "volume", "amount", "updated"],
        )
        df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception as e:
        if os.environ.get("AW_DEBUG"):
            print(f"[cache_get_hist] {code}: {type(e).__name__}: {e}")
        return None


def cache_get_hist_batch(codes: list[str], cfg: dict | None = None,
                         recent: int | None = None) -> dict[str, pd.DataFrame]:
    """批量读多只股票的日线缓存。

    性能说明（实测）：
      - `WHERE code IN (...) ORDER BY code, date`：全表扫描 + 全量排序，
        数百只就卡数十秒 —— 禁用。
      - 逐 code 走索引：1421 只约 21s（Python 循环 1421 次 execute 开销）。
      - `WHERE code IN (...) ` 不带 ORDER：主键 (code,date) 天然有序，
        配合 Python 侧分组即可 —— 当前方案。

    recent: 只取每只股票最近 N 根日线。库内单只可能有 2700+ 根历史，
        而生产扫描只用尾部 ~260 根，不限制会把读取量放大 10 倍
        （实测 74 只：不限 32.2s，限制后 2.6s）。
    """
    out: dict[str, pd.DataFrame] = {}
    if not codes:
        return out
    keys = [str(c).zfill(6) for c in codes]
    try:
        conn = _get_conn(cfg)
        ph = ",".join("?" * len(keys))
        if recent and recent > 0:
            # 每只股票各自取最近 recent 根的「起始日期」，再按 (code, date) 逐个过滤。
            # 不能用全局最小日期做下界：老股第 320 根在 2023 年、新股在 2025 年，
            # 取 min 会退化成读全量历史（实测 500 只读入 45 万行而非 16 万行）。
            starts = conn.execute(
                f"""SELECT code, MIN(date) FROM (
                        SELECT code, date,
                               ROW_NUMBER() OVER (PARTITION BY code ORDER BY date DESC) rn
                        FROM kline WHERE code IN ({ph})
                    ) WHERE rn <= ?
                    GROUP BY code""",
                keys + [recent],
            ).fetchall()
            start_map = dict(starts)
            # 兜底下界：所有起始日期里的最小值，先粗筛一次减少传输
            global_cut = min(start_map.values(), default=None) if start_map else None
            sql = (f"SELECT code, date, open, high, low, close, volume, amount "
                   f"FROM kline WHERE code IN ({ph})")
            params = list(keys)
            if global_cut:
                sql += " AND date >= ?"
                params.append(global_cut)
            rows = [r for r in conn.execute(sql, params).fetchall()
                    if r[1] >= start_map.get(r[0], "")]
        else:
            cur = conn.execute(
                f"SELECT code, date, open, high, low, close, volume, amount "
                f"FROM kline WHERE code IN ({ph})",
                keys,
            )
            rows = cur.fetchall()
        conn.close()
        if not rows:
            return out
        df = pd.DataFrame(
            rows,
            columns=["code", "date", "open", "high", "low", "close", "volume", "amount"],
        )
        df["date"] = pd.to_datetime(df["date"])
        # 主键 (code,date) 天然按 code 相邻、date 升序返回 → 直接分组，无需再排序
        for code, g in df.groupby("code", sort=False):
            out[str(code)] = g.drop(columns=["code"]).reset_index(drop=True)
    except Exception as e:
        if os.environ.get("AW_DEBUG"):
            print(f"[cache_get_hist_batch] {type(e).__name__}: {e}")
    return out


def cache_put_hist(code: str, df: pd.DataFrame, cfg: dict | None = None) -> None:
    """写入日线缓存（整段覆盖该 code）。"""
    if df is None or df.empty:
        return
    try:
        conn = _get_conn(cfg)
        now = time.time()
        payload = [
            (
                code,
                pd.to_datetime(r.date).strftime("%Y-%m-%d"),
                float(r.open) if pd.notna(r.open) else None,
                float(r.high) if pd.notna(r.high) else None,
                float(r.low) if pd.notna(r.low) else None,
                float(r.close) if pd.notna(r.close) else None,
                float(r.volume) if pd.notna(r.volume) else None,
                float(r.amount) if pd.notna(r.amount) else None,
                now,
            )
            for r in df.itertuples(index=False)
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO kline (code,date,open,high,low,close,volume,amount,updated) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            payload,
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


# ==========================================================
# 工具
# ==========================================================
def to_market_symbol(code: str) -> str:
    """6位代码 -> 带市场前缀（sh/sz/bj）"""
    code = str(code).zfill(6)
    if code.startswith(("60", "68", "90", "51", "58", "50", "56", "11")):
        return "sh" + code
    if code.startswith(("00", "30", "20", "15", "16", "12", "39")):
        return "sz" + code
    if code.startswith(("8", "43", "83", "87", "92")):
        return "bj" + code
    return "sh" + code


def _f(x, default=0.0) -> float:
    try:
        v = float(x)
        if v != v:  # NaN
            return default
        return v
    except Exception:
        return default


# ==========================================================
# 实时行情 · 腾讯源
# ==========================================================
_TENCENT_URL = "https://qt.gtimg.cn/q={symbols}"


def fetch_spot_tencent(codes: Iterable[str], cfg: dict | None = None) -> pd.DataFrame:
    """腾讯行情：最低延迟；分批并发请求（8 线程 → 全市场约 3s）"""
    dcfg = (cfg or {}).get("data", {})
    timeout = dcfg.get("timeout", 8)
    batch = dcfg.get("batch_size", 60)
    workers = max(1, dcfg.get("workers", 8))

    codes = [str(c).zfill(6) for c in codes]
    batches = [codes[i : i + batch] for i in range(0, len(codes), batch)]

    def one(chunk: list[str]) -> list[dict]:
        syms = ",".join(to_market_symbol(c) for c in chunk)
        rows: list[dict] = []
        try:
            r = _thread_session().get(_TENCENT_URL.format(symbols=syms), timeout=timeout)
            r.encoding = "gbk"
            for line in r.text.split(";"):
                line = line.strip()
                if not line or "=" not in line:
                    continue
                m = re.search(r'v_(\w+)="(.*)"', line)
                if not m:
                    continue
                f = m.group(2).split("~")
                if len(f) < 46:
                    continue
                # 腾讯字段：1名称 2代码 3现价 4昨收 5今开 6成交量(手)
                # 31涨跌 32涨跌% 33最高 34最低 36成交量 37成交额(万元) 38换手率 43振幅 44流通市值(亿) 45总市值(亿)
                price = _f(f[3])
                prev = _f(f[4])
                if price <= 0 or prev <= 0:
                    continue
                amt_wan = _f(f[37])
                rows.append(
                    {
                        "code": str(f[2]).zfill(6),
                        "name": f[1],
                        "price": price,
                        "prev_close": prev,
                        "open": _f(f[5]),
                        "high": _f(f[33]),
                        "low": _f(f[34]),
                        "change_pct": _f(f[32]),
                        "amount": amt_wan * 1e4,
                        "volume": _f(f[36]) * 100,
                        "turnover": _f(f[38]),
                        "amplitude": _f(f[43]),
                        "float_mv": _f(f[44]) * 1e8,
                        "total_mv": _f(f[45]) * 1e8,
                        "speed": _f(f[32]),
                        "volume_ratio": 0.0,
                        "pe_ttm": _f(f[39]) if len(f) > 39 else 0.0,
                        "pb": _f(f[46]) if len(f) > 46 else 0.0,
                        "time": f[30] if len(f) > 30 else "",
                    }
                )
        except Exception:
            return []
        return rows

    out: list[dict] = []
    if not batches:
        return pd.DataFrame()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(one, batches):
            out.extend(part)
    return pd.DataFrame(out)


# ==========================================================
# 实时行情 · 新浪源
# ==========================================================
_SINA_URL = "https://hq.sinajs.cn/list={symbols}"


def fetch_spot_sina(codes: Iterable[str], cfg: dict | None = None) -> pd.DataFrame:
    timeout = (cfg or {}).get("data", {}).get("timeout", 8)
    batch = (cfg or {}).get("data", {}).get("batch_size", 60)
    codes = [str(c).zfill(6) for c in codes]
    out: list[dict] = []
    sess = _session()
    sess.headers["Referer"] = "https://finance.sina.com.cn"

    for i in range(0, len(codes), batch):
        chunk = codes[i : i + batch]
        syms = ",".join(to_market_symbol(c) for c in chunk)
        try:
            r = sess.get(_SINA_URL.format(symbols=syms), timeout=timeout)
            r.encoding = "gbk"
            for line in r.text.split(";"):
                m = re.search(r'hq_str_(\w+)="(.*)"', line.strip())
                if not m:
                    continue
                f = m.group(2).split(",")
                if len(f) < 32:
                    continue
                price = _f(f[3])
                prev = _f(f[2])
                if price <= 0 or prev <= 0:
                    continue
                vol = _f(f[8])
                amt = _f(f[9])
                out.append(
                    {
                        "code": m.group(1)[2:],
                        "name": f[0],
                        "price": price,
                        "prev_close": prev,
                        "open": _f(f[1]),
                        "high": _f(f[4]),
                        "low": _f(f[5]),
                        "change_pct": (price / prev - 1) * 100,
                        "volume": vol,
                        "amount": amt,
                        "turnover": 0.0,
                        "amplitude": (_f(f[4]) - _f(f[5])) / prev * 100 if prev else 0.0,
                        "float_mv": 0.0,
                        "total_mv": 0.0,
                        "time": f"{f[30]} {f[31]}" if len(f) > 31 else "",
                    }
                )
        except Exception:
            continue
    return pd.DataFrame(out)


# ==========================================================
# 实时行情 · 东方财富源（带限流冷却）
# ==========================================================
def fetch_spot_eastmoney(cfg: dict | None = None) -> pd.DataFrame:
    global _EM_BANNED_UNTIL
    with _EM_LOCK:
        if time.time() < _EM_BANNED_UNTIL:
            return pd.DataFrame()
    try:
        import akshare as ak

        df = ak.stock_zh_a_spot_em()
        rename = {
            "代码": "code", "名称": "name", "最新价": "price", "涨跌幅": "change_pct",
            "涨速": "speed", "量比": "volume_ratio", "换手率": "turnover",
            "流通市值": "float_mv", "成交额": "amount", "成交量": "volume",
            "最高": "high", "最低": "low", "今开": "open", "昨收": "prev_close",
            "振幅": "amplitude", "总市值": "total_mv",
        }
        df = df.rename(columns=rename)
        return df
    except Exception as e:
        if "限流" in str(e) or "RateLimit" in type(e).__name__:
            with _EM_LOCK:
                _EM_BANNED_UNTIL = time.time() + (cfg or {}).get("data", {}).get("em_cooldown", 1800)
        return pd.DataFrame()


# ==========================================================
# 统一入口
# ==========================================================
def fetch_universe(cfg: dict, force: bool = False) -> list[str]:
    """获取全市场 A 股代码列表（带内存缓存 TTL）"""
    ttl = cfg.get("data", {}).get("universe_ttl", 600)
    with _UNIVERSE_LOCK:
        cached = _UNIVERSE_CACHE.get("df")
        if cached is not None and not force and time.time() - float(_UNIVERSE_CACHE["ts"]) < ttl:
            return list(cached)

    codes: list[str] = []
    # 方案1：东财全量列表
    em = fetch_spot_eastmoney(cfg)
    if not em.empty and "code" in em:
        codes = [str(c) for c in em["code"].tolist()]
    # 方案2：新浪分页节点接口（无东财时）
    if not codes:
        codes = _list_codes_sina(cfg)
    # 方案3：内置兜底（主要指数成分 + 常见票）
    if not codes:
        codes = _fallback_codes()

    codes = [c for c in dict.fromkeys(codes) if len(c) == 6 and c.isdigit()]
    with _UNIVERSE_LOCK:
        _UNIVERSE_CACHE["df"] = codes
        _UNIVERSE_CACHE["ts"] = time.time()
    return codes


def _list_codes_sina(cfg: dict) -> list[str]:
    """用新浪行情节点接口枚举市场代码（多节点拼）"""
    timeout = cfg.get("data", {}).get("timeout", 8)
    sess = _session()
    sess.headers["Referer"] = "https://finance.sina.com.cn"
    found: set[str] = set()
    # 新浪 Market_Center 分页接口，按板块+排序翻页
    url = (
        "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "Market_Center.getHQNodeData"
    )
    for node in ("hs_a",):
        for page in range(1, 60):
            params = {
                "page": page, "num": 100, "sort": "symbol", "asc": 1,
                "node": node, "symbol": "", "_s_r_a": "page",
            }
            try:
                r = sess.get(url, params=params, timeout=timeout)
                txt = r.text.strip()
                if not txt or txt in ("null", "[]"):
                    break
                syms = re.findall(r'"symbol":"(?:sh|sz|bj)?(\d{6})"', txt)
                if not syms:
                    break
                found.update(syms)
            except Exception:
                break
    return sorted(found)


def _fallback_codes() -> list[str]:
    """兜底股票池：沪深主板/创业板高流动性样本（用于离线或全源不可用时）"""
    return _FALLBACK.strip().split()


_FALLBACK = """
600519 601318 600036 601166 600030 600887 601888 600276 600309 601899
600048 601288 601988 601939 601398 600016 600000 601628 601601 601818
000001 000002 000063 000100 000333 000338 000425 000568 000651 000725
000768 000776 000858 000895 002001 002027 002049 002074 002142 002230
002236 002241 002304 002352 002415 002460 002466 002475 002493 002594
300003 300015 300033 300059 300122 300124 300142 300274 300308 300316
300347 300408 300413 300433 300450 300454 300496 300498 300502 300529
600009 600011 600018 600019 600025 600028 600031 600038 600066 600085
600089 600104 600111 600115 600118 600150 600160 600176 600183 600188
600196 600208 600219 600233 600236 600258 600271 600297 600299 600300
"""


def fetch_spot(cfg: dict, codes: list[str] | None = None) -> pd.DataFrame:
    """按配置的源优先级降级获取实时行情，返回统一 schema。"""
    srcs = cfg.get("data", {}).get("sources", ["tencent", "sina", "eastmoney"])
    if codes is None:
        codes = fetch_universe(cfg)

    frames: list[pd.DataFrame] = []
    used: list[str] = []
    for src in srcs:
        if src == "eastmoney":
            df = fetch_spot_eastmoney(cfg)
            if not df.empty:
                frames.append(df[_SPOT_COLS & set(df.columns)].copy() if False else df.copy())
                used.append(src)
                break
            continue
        fn = fetch_spot_tencent if src == "tencent" else fetch_spot_sina
        df = fn(codes, cfg)
        if not df.empty:
            frames.append(df)
            used.append(src)
            break

    if not frames:
        return pd.DataFrame(columns=_SPOT_SCHEMA)

    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    df = _normalize_spot(df)
    df.attrs["source"] = used[0] if used else "none"
    
    # === 新增：数据质量检查 ===
    df = _validate_spot_data(df)
    
    return df


_SPOT_SCHEMA = [
    "code", "name", "price", "prev_close", "open", "high", "low",
    "change_pct", "volume", "amount", "turnover", "amplitude",
    "float_mv", "total_mv", "speed", "volume_ratio",
    "pe_ttm", "pb",
]
_SPOT_COLS = set(_SPOT_SCHEMA)


def _normalize_spot(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in _SPOT_SCHEMA:
        if c not in df.columns:
            df[c] = 0.0
    # 数值化
    for c in _SPOT_SCHEMA:
        if c in ("code", "name"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["name"] = df["name"].astype(str).str.replace(r"\s+", "", regex=True)
    df = df.dropna(subset=["price", "prev_close"])
    df = df[df["price"] > 0]
    df = df.drop_duplicates(subset=["code"], keep="first").reset_index(drop=True)
    return df[_SPOT_SCHEMA]


# ==========================================================
# 历史日线
# ==========================================================
def _try_vipdoc(code: str) -> pd.DataFrame:
    """本地通达信日线（最深，可回测 11 年）"""
    try:
        from data.tdx_local import read_code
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


def fetch_hist(code: str, days: int = 120, cfg: dict | None = None) -> pd.DataFrame:
    """日线（优先缓存 -> 腾讯 -> 东财）。

    增量策略（对标幻方收盘落库 + 盘中增量）：
      - 盘中：若缓存最后一根日期 == 今日（或为最近交易日），直接返回缓存，
        由 screener 用实时价覆盖最后一根，不再请求网络。
      - 缓存缺失/过期：拉一次网络并写库。
    """
    code = str(code).zfill(6)

    # ---- 本地通达信 vipdoc 优先（最深、最准，用户持续更新）----
    if (cfg or {}).get("data", {}).get("vipdoc_first", True):
        v = _try_vipdoc(code)
        if not v.empty and len(v) >= 60:
            return v

    ttl = (cfg or {}).get("data", {}).get("hist_ttl", 3600)
    # 缓存长期有效（kline 库是日线，盘中不需要重拉）
    cached_full = cache_get_hist(code, ttl=10**9, cfg=cfg)
    if cached_full is not None and len(cached_full) >= 30:
        last_date = pd.to_datetime(cached_full["date"].iloc[-1]).date()
        today = datetime.now().date()
        # 缓存已含今日或今日非交易日 -> 直接用缓存（盘中零网络）
        if last_date >= today or today.weekday() >= 5:
            return cached_full
        # 缓存仅差今日一根 -> 也直接用缓存，由实时价补齐（避免盘中拉网络）
        if (today - last_date).days <= 4:
            return cached_full
    return _fetch_hist_net(code, days, cfg)


def _fetch_hist_net(code: str, days: int = 120, cfg: dict | None = None) -> pd.DataFrame:
    ttl = (cfg or {}).get("data", {}).get("hist_ttl", 3600)
    cached = cache_get_hist(code, ttl, cfg)
    if cached is not None and len(cached) >= 30:
        return cached

    def _try_tx() -> pd.DataFrame:
        """腾讯 kline 接口：极低延迟（单股 ~50ms），日线首选"""
        try:
            sym = to_market_symbol(code)
            url = (
                "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
                f"?param={sym},day,,,{days + 60}"
            )
            r = _thread_session().get(
                url, timeout=(cfg or {}).get("data", {}).get("timeout", 8)
            )
            j = r.json()
            data = j.get("data", {})
            if isinstance(data, dict):
                node = data.get(sym, {}) or {}
            else:
                node = {}
            rows = node.get("qfqday") or node.get("day") or []
            if not rows:
                return pd.DataFrame()
            recs = []
            for row in rows:
                # 腾讯 day 行: [date, open, close, high, low, volume(手)]
                recs.append(
                    {
                        "date": pd.to_datetime(row[0]),
                        "open": _f(row[1]), "close": _f(row[2]),
                        "high": _f(row[3]), "low": _f(row[4]),
                        "volume": _f(row[5]) * 100,
                        "amount": _f(row[6]) if len(row) > 6 else 0.0,
                    }
                )
            return pd.DataFrame(recs)
        except Exception:
            return pd.DataFrame()

    # 顺序：本地 vipdoc（最深）-> 腾讯（快）。东财已弃用：akshare 并发限流严重。
    for fn in (lambda: _try_vipdoc(code), _try_tx):
        df = fn()
        if df is not None and not df.empty:
            df = df.sort_values("date").reset_index(drop=True)
            # 只保留近 260 根（足够 MA120 + 爬升）；vipdoc 会返回全量 11 年（2000+ 根），
            # 全量写缓存会拖慢并发拉取与后续读取。腾讯本身只返回 180 根，不受影响。
            if len(df) > 260:
                df = df.tail(260).reset_index(drop=True)
            cache_put_hist(code, df, cfg)
            return df

    if cached is not None:
        return cached
    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])


def fetch_hist_batch(codes: list[str], cfg: dict | None = None, days: int = 120) -> dict[str, pd.DataFrame]:
    """并发批量拉日线：先一次性批量读缓存，仅缺失者并发走网络。"""
    workers = cfg.get("data", {}).get("workers", 8)
    codes = [str(c).zfill(6) for c in (codes or [])]
    if not codes:
        return {}

    # 生产只用最近 260 根，限制读取量避免库变大后拖慢扫描
    out = cache_get_hist_batch(codes, cfg, recent=max(days + 60, 260))
    today = datetime.now().date()
    missing: list[str] = []
    for c in codes:
        df = out.get(c)
        if df is None or len(df) < 30:
            missing.append(c)
            continue
        last_date = pd.to_datetime(df["date"].iloc[-1]).date()
        # 缓存太旧（超过 4 个自然日）才补拉
        if last_date < today and (today - last_date).days > 4 and today.weekday() < 5:
            missing.append(c)

    if not missing:
        return out

    def work(c: str):
        return c, _fetch_hist_net(c, days, cfg)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for code, df in ex.map(work, missing):
            if df is not None and not df.empty:
                out[code] = df
    return out


def warm_cache(codes: list[str], cfg: dict | None = None, days: int = 120, log=print) -> int:
    """预热：把股票代码的日线全量落进 SQLite（收盘后跑一次即可）"""
    workers = cfg.get("data", {}).get("workers", 8)
    done = 0
    todo = []
    for c in codes:
        if cache_get_hist(str(c).zfill(6), ttl=10 ** 9, cfg=cfg) is None:
            todo.append(c)
    log(f"预热：需拉取 {len(todo)} / {len(codes)} 只")

    def work(c: str):
        return c, _fetch_hist_net(str(c).zfill(6), days, cfg)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for code, df in ex.map(work, todo):
            if df is not None and not df.empty:
                done += 1
    return done
