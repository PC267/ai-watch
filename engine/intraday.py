"""方向2 生产模块 · 日内反向因子

实证结论（TdxAiData，345 交易日 / 24,045 样本）：
  strength = close / vwap - 1（收盘价相对当日成交均价）
  反向使用（取当日最低 20%）→ 胜率 51.8% / 均收益 +0.309% / 盈亏比 1.34

  即：日内被砸下来（收盘远低于均价、下午走弱、尾盘跳水）的票，次日反弹概率更高。
  与日线、龙虎榜、截面等所有路线结论一致：A 股该样本期是均值回复市场。

数据源：TdxAiData（通达信量化后台，Linux 原生）
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _suffix(code: str) -> str:
    c = str(code).zfill(6)
    if c[0] == "6":
        return "SH"
    if c[0] in "023":
        return "SZ"
    return "BJ"


def fetch_min5_batch(codes: list[str], start: str = "", end: str = "",
                     log=print) -> dict[str, pd.DataFrame]:
    """批量取 5 分钟 K 线

    数据源优先级：
      1. 本地通达信 vipdoc（最深，333+ 交易日）  ← 分析与回测主源
      2. TdxAiData（通达信后台，243 交易日）
      3. 新浪免费（105 交易日，兜底）
    """
    if not codes:
        return {}
    codes = [str(c).zfill(6) for c in codes]

    # ---- 1) 本地 vipdoc ----
    try:
        from data.tdx_local import read_code
        out = {}
        for c in codes:
            df = read_code(c, "min")
            if not df.empty and len(df) >= 50:
                out[c] = df[["dt", "open", "high", "low", "close", "volume", "amount"]].copy()
                out[c]["date"] = out[c]["dt"].dt.date
                out[c] = out[c].reset_index(drop=True)
        if out:
            if log:
                log(f"  日内因子：本地 vipdoc 命中 {len(out)}/{len(codes)}")
            return out
    except Exception as e:
        if log:
            log(f"  vipdoc 不可用: {type(e).__name__}")

    # ---- 2) TdxAiData ----
    try:
        from tdxaidata import tqs
        syms = [f"{c}.{_suffix(c)}" for c in codes]
        s_ = start or "20260101"
        e_ = end or "20261231"
        d = tqs.get_market_data(
            field_list=["Open", "High", "Low", "Close", "Volume", "Amount"],
            stock_list=syms, period="5m", start_time=s_, end_time=e_,
        )
        if d and "Close" in d and not d["Close"].empty:
            cl = d["Close"]
            out = {}
            for sym in syms:
                code = sym.split(".")[0]
                if sym not in cl.columns:
                    continue
                srs = cl[sym].dropna()
                if len(srs) < 50:
                    continue
                df = pd.DataFrame({"dt": pd.to_datetime(srs.index),
                                   "close": srs.to_numpy(dtype=float)})
                for f, k in (("Open", "open"), ("High", "high"),
                             ("Low", "low"), ("Volume", "volume"), ("Amount", "amount")):
                    if f in d and sym in d[f].columns:
                        df[k] = d[f][sym].reindex(srs.index).to_numpy(dtype=float)
                df["date"] = df["dt"].dt.date
                out[code] = df.reset_index(drop=True)
            if out:
                if log:
                    log(f"  日内因子：TdxAiData 命中 {len(out)}/{len(codes)}")
                return out
    except Exception:
        pass

    # ---- 3) 新浪兜底 ----
    import requests
    out = {}
    for c in codes[:60]:
        sym = ("sh" if c[0] == "6" else ("sz" if c[0] in "023" else "bj")) + c
        url = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
               f"CN_MarketData.getKLineData?symbol={sym}&scale=5&ma=no&datalen=5000")
        try:
            r = requests.get(url, timeout=10,
                             headers={"User-Agent": "Mozilla/5.0",
                                      "Referer": "https://finance.sina.com.cn"})
            arr = requests.models.complexjson.loads(r.text.strip() or "[]")
            if not arr:
                continue
            df = pd.DataFrame(arr).rename(columns={"day": "dt"})
            for k in ("open", "high", "low", "close", "volume"):
                df[k] = pd.to_numeric(df[k], errors="coerce")
            df["amount"] = df["volume"] * df["close"]
            df["dt"] = pd.to_datetime(df["dt"])
            df["date"] = df["dt"].dt.date
            out[c] = df.sort_values("dt").reset_index(drop=True)
        except Exception:
            continue
    if log:
        log(f"  日内因子：新浪兜底 {len(out)} 只")
    return out


def strength_last(df: pd.DataFrame) -> float:
    """当日收盘强度 = close / vwap - 1（%）

    vwap 用成交额/成交量算；无量额时用收盘量加权的近似
    """
    if df is None or df.empty:
        return np.nan
    last_date = df["date"].iloc[-1]
    g = df[df["date"] == last_date]
    if len(g) < 5:
        return np.nan
    c = g["close"].to_numpy(dtype=float)
    v = g["volume"].to_numpy(dtype=float)
    a = g["amount"].to_numpy(dtype=float)
    close = c[-1]
    if not np.isfinite(close) or close <= 0:
        return np.nan
    # 单位自适应：vipdoc 的 amount=元、volume=股（am/vol≈price）；
    # TdxAiData/新浪的 amount 可能以万元计，用 am/vol 与 close 的量级判断
    if np.isfinite(a).all() and np.nansum(a) > 0 and np.nansum(v) > 0:
        ratio = float(np.nansum(a) / np.nansum(v))
        if ratio < close * 0.05:          # 相差 20 倍以上，判定为万元单位
            ratio *= 1e4
        elif ratio > close * 20:          # 判定为元/万股之类，归一
            ratio /= 1e4
        vwap = ratio
    elif np.nansum(v) > 0:
        vwap = float(np.average(c, weights=np.nan_to_num(v)))
    else:
        return np.nan
    if vwap <= 0:
        return np.nan
    return (close / vwap - 1) * 100


def intraday_features(codes: list[str], log=print) -> pd.DataFrame:
    """批量计算日内因子，返回 DataFrame[code, strength, pos, pm_ret, amp, volatility]"""
    dfs = fetch_min5_batch(codes, log=log)
    rows = []
    for code, df in dfs.items():
        try:
            last_date = df["date"].iloc[-1]
            g = df[df["date"] == last_date].sort_values("dt")
            if len(g) < 10:
                continue
            c = g["close"].to_numpy(dtype=float)
            hi = g["high"].to_numpy(dtype=float) if "high" in g else c
            lo = g["low"].to_numpy(dtype=float) if "low" in g else c
            s = strength_last(df)
            pos = ((c[-1] - np.nanmin(lo)) / (np.nanmax(hi) - np.nanmin(lo))
                   if np.nanmax(hi) > np.nanmin(lo) else 0.5)
            mid = len(c) // 2
            pm = (c[-1] / c[mid - 1] - 1) * 100 if mid > 0 and c[mid - 1] > 0 else np.nan
            mret = np.diff(c) / np.maximum(c[:-1], 1e-9) * 100
            vol_ = float(np.nanstd(mret)) if len(mret) else np.nan
            amp = ((np.nanmax(hi) - np.nanmin(lo)) / g["open"].iloc[0] * 100
                   if g["open"].iloc[0] > 0 else np.nan)
            rows.append({"code": code, "strength": s, "pos": pos,
                         "pm_ret": pm, "amp": amp, "volatility": vol_})
        except Exception:
            continue
    return pd.DataFrame(rows)


def inverse_score(feat: pd.DataFrame) -> pd.DataFrame:
    """截面标准化 + 反向打分（0~5，越高表示日内越弱、次日反弹预期越强）"""
    if feat is None or feat.empty:
        return feat
    d = feat.copy()
    cols = [c for c in ("strength", "pos", "pm_ret", "volatility", "amp") if c in d.columns]
    total = pd.Series(0.0, index=d.index)
    wsum = 0.0
    w = {"strength": 0.40, "pos": 0.20, "pm_ret": 0.20, "volatility": 0.10, "amp": 0.10}
    for c in cols:
        r = d[c].rank(pct=True, na_option="keep").fillna(0.5)
        r = 1.0 - r          # 反向
        total = total + r * w.get(c, 0.1)
        wsum += w.get(c, 0.1)
    if wsum > 0:
        d["intraday_score"] = (total / wsum * 5).round(2)
    else:
        d["intraday_score"] = 2.5
    return d


def tag(strength_val: float, pct: float) -> tuple[str, str]:
    """日内状态标签"""
    if pct <= 0.20:
        return "日内弱势", "▼"
    if pct >= 0.80:
        return "日内强势", "▲"
    return "日内中性", "·"
