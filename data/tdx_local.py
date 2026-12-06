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


def list_codes(market: str = "sh", kind: str = "day") -> list[str]:
    sub = "lday" if kind == "day" else "fzline"
    ext = "day" if kind == "day" else "lc5"
    p = os.path.join(VIPDOC, market, sub)
    if not os.path.isdir(p):
        return []
    out = []
    for fn in os.listdir(p):
        if fn.endswith("." + ext):
            out.append(fn[2:8])
    return sorted(set(out))


def all_codes(kind: str = "day") -> list[str]:
    out = []
    for mk in MARKETS:
        out.extend(list_codes(mk, kind))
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
