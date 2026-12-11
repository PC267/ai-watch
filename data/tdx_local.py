"""通达信本地数据解析器（vipdoc）

实测二进制结构（本机 vipdoc 数据验证）：

  .day  日线      32 字节/条，格式 <IIIIIfII
    date(int32 YYYYMMDD) open(int*100) high low close
    amount(float32 元) volume(int32 股) reserved

  .lc5  5分钟     32 字节/条，格式 <HHfffffII
    date(uint16 Excel序列日) time(uint16 当日分钟数) 
    open(float) high low close (float32)
    amount(float32 元) volume(uint32 股) reserved

Excel 序列日：从 1899-12-30 起的天数
time：从 0:00 起的分钟数（575 = 9:35）

目录：
  vipdoc/sh/lday/sh600519.day
  vipdoc/sh/fzline/sh600519.lc5
"""
from __future__ import annotations

import os
import struct

import numpy as np
import pandas as pd

VIPDOC = os.environ.get("TDX_VIPDOC", "/vol1/1000/docker/TDX-Data/vipdoc")
MARKETS = ("sh", "sz", "bj")

_DAY = struct.Struct("<IIIIIfII")
_MIN = struct.Struct("<HHfffffII")
_EXCEL_EPOCH = pd.Timestamp("1899-12-30")


def read_tdx_file(path: str, kind: str = "day") -> pd.DataFrame:
    """读取单个 .day / .lc5 文件

    kind: 'day' | 'min'
    返回 DataFrame[dt, open, high, low, close, volume, amount]
    """
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path, "rb") as f:
        buf = f.read()
    n = len(buf) // 32
    if n <= 0:
        return pd.DataFrame()

    rows = []
    if kind == "day":
        for i in range(n):
            d, o, h, l, c, a, v, _ = _DAY.unpack_from(buf, i * 32)
            if d < 19900101:
                continue
            try:
                dt = pd.Timestamp(year=d // 10000, month=(d // 100) % 100, day=d % 100)
            except Exception:
                continue
            rows.append((dt, o / 100.0, h / 100.0, l / 100.0, c / 100.0, float(a), float(v)))
    else:
        for i in range(n):
            d, t, o, h, l, c, a, v, _ = _MIN.unpack_from(buf, i * 32)
            if d <= 0:
                continue
            try:
                base = _EXCEL_EPOCH + pd.Timedelta(days=int(d))
            except Exception:
                continue
            hh, mm = int(t) // 60, int(t) % 60
            if hh > 23:
                hh, mm = 15, 0
            dt = base.normalize() + pd.Timedelta(hours=hh, minutes=mm)
            rows.append((dt, float(o), float(h), float(l), float(c), float(a), float(v)))

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["dt", "open", "high", "low", "close", "amount", "volume"])
    df = df.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    return df


def market_of(code: str) -> str:
    """按代码前缀判定市场（避免 sh000001 上证指数 与 sz000001 平安银行 冲突）"""
    c = str(code).zfill(6)
    if c[0] in "569":
        return "sh"
    if c[0] in "0123":
        return "sz"
    if c[0] in "48":
        return "bj"
    return "sh"


def find_file(code: str, kind: str = "day") -> str | None:
    c = str(code).zfill(6)
    sub = "lday" if kind == "day" else "fzline"
    ext = "day" if kind == "day" else "lc5"
    # 先按代码前缀定位市场，找不到再全市场兜底
    prefer = [market_of(c)] + [m for m in MARKETS if m != market_of(c)]
    for mk in prefer:
        p = os.path.join(VIPDOC, mk, sub, f"{mk}{c}.{ext}")
        if os.path.exists(p):
            return p
    return None


def read_code(code: str, kind: str = "day") -> pd.DataFrame:
    p = find_file(code, kind)
    return read_tdx_file(p, kind) if p else pd.DataFrame()


def read_codes(codes, kind: str = "day", log=None) -> dict[str, pd.DataFrame]:
    out = {}
    miss = 0
    for c in codes:
        df = read_code(c, kind)
        if df.empty:
            miss += 1
            continue
        out[str(c).zfill(6)] = df
    if log and miss:
        log(f"    vipdoc 缺失 {miss} 只")
    return out


# ==========================================================
# 股票代码过滤（vipdoc 的 lday 目录同时存个股与指数）
# ==========================================================
# A 股正常个股代码前缀：
#   沪市  600 主板 / 601 主板 / 603 主板 / 605 主板 / 688 科创板
#   深市  000 主板 / 001 主板 / 002 中小板 / 003 主板 / 300 创业板 / 301 创业板
#   北交所 4xx / 8xx
_STOCK_PREFIX3 = ("600", "601", "603", "605", "688",
                  "000", "001", "002", "003", "300", "301")
_BJ_PREFIX1 = ("4", "8")


def is_stock(code: str, market: str | None = None) -> bool:
    """判断是否为 A 股个股代码（排除指数、基金、债券等）

    vipdoc/sh/lday 里混有 000300(沪深300)、000001(上证指数)、000991(全指医药)
    等指数文件；这些若被当成个股参与回测，会把基准收益抬到荒谬水平
    （实测曾出现 2016 年基准 +12.8%、2017 年 +20.9%）。

    关键：sh000001 = 上证指数，sz000001 = 平安银行，代码完全相同，
    只靠前缀无法区分 —— 必须给 market。传了 market 才做精确判定：
      · sh 市场只接受 6 开头（600/601/603/605/688），000xxx 一律是指数
      · sz 市场接受 000/001/002/003/300/301
      · bj 市场接受 4/8 开头
    不给 market 时按前缀粗判（宽松，可能放过 sh000xxx 指数）。
    """
    c = str(code).zfill(6)
    if len(c) != 6 or not c.isdigit():
        return False
    if market is None:
        return c[:3] in _STOCK_PREFIX3 or c[0] in _BJ_PREFIX1
    m = market.lower()
    if m == "sh":
        return c.startswith(("600", "601", "603", "605", "688"))
    if m == "sz":
        return c.startswith(("000", "001", "002", "003", "300", "301"))
    if m == "bj":
        return c[0] in _BJ_PREFIX1
    return False


def list_codes(market: str = "sh", kind: str = "day",
               stocks_only: bool = False) -> list[str]:
    """列出某市场的代码。

    stocks_only=False（默认）返回目录下全部代码，保持向后兼容；
    stocks_only=True 只返回个股，剔除指数/基金/债券。
    """
    sub = "lday" if kind == "day" else "fzline"
    ext = "day" if kind == "day" else "lc5"
    p = os.path.join(VIPDOC, market, sub)
    if not os.path.isdir(p):
        return []
    out = []
    for fn in os.listdir(p):
        if fn.endswith("." + ext):
            out.append(fn[2:8])
    codes = sorted(set(out))
    if stocks_only:
        # 传 market 才能剔除 sh000300/sh000001 这类与个股同前缀的指数
        codes = [c for c in codes if is_stock(c, market)]
    return codes


def all_codes(kind: str = "day", stocks_only: bool = True) -> list[str]:
    """全市场代码清单。

    stocks_only 默认 True —— 已剔除指数等非个股代码。
    需要原始全量清单时显式传 stocks_only=False。
    """
    out = []
    for mk in MARKETS:
        out.extend(list_codes(mk, kind, stocks_only=stocks_only))
    return sorted(set(out))


def coverage(code: str, kind: str = "min") -> tuple:
    df = read_code(code, kind)
    if df.empty:
        return (None, None, 0)
    return (df["dt"].iloc[0], df["dt"].iloc[-1], len(df))


def to_daily(df_min: pd.DataFrame) -> pd.DataFrame:
    """分钟线聚合为日线"""
    if df_min is None or df_min.empty:
        return pd.DataFrame()
    d = df_min.copy()
    d["date"] = d["dt"].dt.normalize()
    g = d.groupby("date")
    out = pd.DataFrame({
        "date": list(g.groups.keys()),
        "open": g["open"].first().to_numpy(),
        "close": g["close"].last().to_numpy(),
        "high": g["high"].max().to_numpy(),
        "low": g["low"].min().to_numpy(),
        "volume": g["volume"].sum().to_numpy(),
        "amount": g["amount"].sum().to_numpy(),
    })
    return out.sort_values("date").reset_index(drop=True)
