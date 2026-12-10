"""AI 盯盘 · 因子计算层

对标幻方因子面板的六维拆解：
  capital  资金（量能/资金流入强度）
  daily    日线（当日K线质量）
  cycle    周期（所处位置/趋势阶段）
  theme    题材（板块联动/人气）
  pattern  形态（K线组合/结构）
  ma       均线（多头排列/粘合/发散）

每个因子输出 0~5 分，并给出可读的理由片段。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


# ==========================================================
# 基础工具
# ==========================================================
def add_ma(df: pd.DataFrame, periods=(5, 10, 20, 30, 60, 120)) -> pd.DataFrame:
    d = df.copy()
    c = d["close"]
    for p in periods:
        d[f"ma{p}"] = c.rolling(p, min_periods=p).mean() if len(d) >= p else np.nan
    return d


_IND_CACHE: dict[tuple, pd.DataFrame] = {}
_IND_CACHE_MAX = 4000
_IND_DISK_DIR = None  # 延迟初始化
_IND_KEEP_DAYS = 2     # 磁盘缓存只保留最近 N 个交易日（key 含日期，跨日即失效）
_IND_PRUNED = False    # 每进程只清理一次


def _ind_disk_dir() -> str:
    global _IND_DISK_DIR
    if _IND_DISK_DIR is None:
        import os
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _IND_DISK_DIR = os.path.join(base, "results", "ind_cache")
        os.makedirs(_IND_DISK_DIR, exist_ok=True)
    return _IND_DISK_DIR


def prune_ind_cache(keep_days: int = _IND_KEEP_DAYS, force: bool = False) -> int:
    """清理磁盘指标缓存：只保留最近 keep_days 个交易日对应的 parquet。

    缓存 key 形如 `代码|YYYY-MM-DD|行数`，key 里带日期，所以跨日的缓存永远不会
    再被命中 —— 不清理就是纯占空间（实测曾累积 4978 个 / 625MB）。

    返回删除的文件数。每进程默认只跑一次；force=True 强制重跑。
    """
    global _IND_PRUNED
    import os
    if _IND_PRUNED and not force:
        return 0
    _IND_PRUNED = True
    d = _ind_disk_dir()
    try:
        files = [f for f in os.listdir(d) if f.endswith(".parquet")]
    except Exception:
        return 0
    if not files:
        return 0

    # 从文件名解析日期：{code}_{YYYY-MM-DD}_{rows}.parquet
    dated: dict[str, list[str]] = {}
    for f in files:
        parts = f.rsplit(".", 1)[0].split("_")
        if len(parts) >= 3:
            dated.setdefault(parts[1], []).append(f)
        else:
            dated.setdefault("", []).append(f)   # 无日期的一并清掉

    keep = set(sorted(k for k in dated if k)[-keep_days:]) if dated else set()
    removed = 0
    for date_key, names in dated.items():
        if date_key in keep:
            continue
        for f in names:
            try:
                os.remove(os.path.join(d, f))
                removed += 1
            except Exception:
                pass
    if removed:
        try:
            import logging
            logging.getLogger(__name__).info(
                f"prune_ind_cache: 保留 {sorted(keep)}，删除 {removed} 个过期 parquet")
        except Exception:
            pass
    return removed


def _disk_path(key: str) -> str:
    import os
    safe = key.replace("|", "_").replace("/", "_")
    return os.path.join(_ind_disk_dir(), safe + ".parquet")


def add_indicators(df: pd.DataFrame, cache_key: str | None = None) -> pd.DataFrame:
    """一次性算完所需全部技术指标。

    cache_key 给定时按 key 缓存（盘中同一交易日只需算一次）。
    """
    if cache_key is not None:
        hit = _IND_CACHE.get(cache_key)
        if hit is not None:
            return hit
        dp = _disk_path(cache_key)
        import os
        if os.path.exists(dp):
            try:
                hit = pd.read_parquet(dp)
                _IND_CACHE[cache_key] = hit
                return hit
            except Exception:
                pass
    out = _add_indicators_impl(df)
    if cache_key is not None:
        if len(_IND_CACHE) > _IND_CACHE_MAX:
            _IND_CACHE.clear()
        _IND_CACHE[cache_key] = out.copy()
        prune_ind_cache()          # 首次写入时清掉过期日期，避免无限膨胀
        try:
            out.to_parquet(_disk_path(cache_key))
        except Exception:
            pass
    return out


def _add_indicators_impl(df: pd.DataFrame) -> pd.DataFrame:
    d = add_ma(df)
    c = d["close"]
    v = d["volume"]

    d["pct"] = c.pct_change() * 100
    d["ma5_v"] = v.rolling(5).mean()
    d["ma10_v"] = v.rolling(10).mean()
    d["vol_ratio"] = v / d["ma5_v"].replace(0, np.nan)
    d["amount_avg5"] = d["amount"].rolling(5).mean() if "amount" in d else np.nan

    # 高低点
    d["hh20"] = d["high"].rolling(20).max()
    d["ll20"] = d["low"].rolling(20).min()
    d["hh10"] = d["high"].rolling(10).max()
    d["hh60"] = d["high"].rolling(60).max()

    # 波动率 / 振幅
    d["amp"] = (d["high"] - d["low"]) / c.shift(1).replace(0, np.nan) * 100
    d["ret20"] = c.pct_change(20) * 100
    d["ret5"] = c.pct_change(5) * 100
    d["ret60"] = c.pct_change(60) * 100
    d["volatility20"] = d["pct"].rolling(20).std()

    # MA 斜率
    d["ma20_slope"] = d["ma20"].pct_change(5) * 100 if "ma20" in d else np.nan
    d["ma60_slope"] = d["ma60"].pct_change(10) * 100 if "ma60" in d else np.nan

    # ATR 归一化
    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - c.shift(1)).abs(),
            (d["low"] - c.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    d["atr_pct"] = d["atr14"] / c * 100

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["dif"] = ema12 - ema26
    d["dea"] = d["dif"].ewm(span=9, adjust=False).mean()
    d["macd"] = (d["dif"] - d["dea"]) * 2

    # RSI
    diff = c.diff()
    up = diff.clip(lower=0).rolling(14).mean()
    dn = (-diff.clip(upper=0)).rolling(14).mean()
    d["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))

    return d


def _clip(x: float, lo: float = 0.0, hi: float = 5.0) -> float:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    return float(max(lo, min(hi, x)))


def _num(x, default=0.0) -> float:
    try:
        v = float(x)
        return default if v != v else v
    except Exception:
        return default


# ==========================================================
# 1. 资金因子
# ==========================================================
def factor_capital(spot_row: dict, hist: pd.DataFrame) -> tuple[float, str]:
    """资金：量比 / 换手 / 成交额放大 / 持续性"""
    score = 0.0
    notes = []

    vr = _num(spot_row.get("vol_ratio_now", spot_row.get("volume_ratio", 0)))
    amt = _num(spot_row.get("amount"))
    turnover = _num(spot_row.get("turnover"))
    float_mv = _num(spot_row.get("float_mv"), 1)

    if not hist.empty and len(hist) >= 6 and "amount" in hist.columns and _num(hist["amount"].iloc[-2]) > 0:
        hist_vr = _num(hist["volume"].iloc[-1]) / max(_num(hist["volume"].iloc[-6:-1].mean()), 1)
    else:
        hist_vr = vr if vr else 1.0

    eff_vr = max(vr if vr > 0 else 0, hist_vr)

    # 量比打分
    if eff_vr >= 3.0:
        score += 2.0
        notes.append(f"量比{eff_vr:.1f}放量")
    elif eff_vr >= 2.0:
        score += 1.6
        notes.append(f"量比{eff_vr:.1f}")
    elif eff_vr >= 1.5:
        score += 1.2
        notes.append(f"量比{eff_vr:.1f}")
    elif eff_vr >= 1.0:
        score += 0.6
    else:
        notes.append("缩量")

    # 换手打分（温和换手最佳）
    if 2.0 <= turnover <= 8.0:
        score += 1.5
        notes.append(f"换手{turnover:.1f}%温和")
    elif 1.0 <= turnover < 2.0 or 8.0 < turnover <= 15.0:
        score += 1.0
        notes.append(f"换手{turnover:.1f}%")
    elif turnover > 15.0:
        score += 0.3
        notes.append(f"换手{turnover:.1f}%过高")
    elif turnover > 0:
        score += 0.4

    # 成交额绝对强度
    if amt >= 1e9:
        score += 1.0
        notes.append(f"成交额{amt/1e8:.1f}亿")
    elif amt >= 5e8:
        score += 0.8
        notes.append(f"成交额{amt/1e8:.0f}亿")
    elif amt >= 2e8:
        score += 0.5
    elif amt >= 5e7:
        score += 0.25

    # 量能持续性：近5日放量天数
    if len(hist) >= 8 and "volume" in hist:
        v = hist["volume"]
        m5 = v.rolling(5).mean()
        cnt = int((v.iloc[-5:] > m5.iloc[-5:]).sum())
        score += cnt * 0.1
        if cnt >= 3:
            notes.append(f"近5日放量{cnt}天")

    # 大市值略降权（不易拉升）
    if float_mv > 3e11:
        score -= 0.5
    elif float_mv < 5e9:
        score += 0.2

    return _clip(score), "；".join(notes[:3])


# ==========================================================
# 2. 日线因子
# ==========================================================
def factor_daily(spot_row: dict, ind: pd.DataFrame) -> tuple[float, str]:
    """日线：当日K线实体/收盘位置/MACD/RSI 健康度"""
    if ind.empty:
        return 0.0, ""
    score = 0.0
    notes = []
    last = ind.iloc[-1]
    chg = _num(spot_row.get("change_pct", last.get("pct", 0)))

    # 涨幅区间
    if 1.5 <= chg <= 6.0:
        score += 1.5
        notes.append(f"涨{chg:.1f}%健康")
    elif 0.5 <= chg < 1.5:
        score += 1.0
    elif 6.0 < chg <= 9.8:
        score += 1.0
        notes.append(f"涨{chg:.1f}%偏强")
    elif 0 <= chg < 0.5:
        score += 0.5

    # 收盘价在当日区间位置
    hi, lo, price = _num(spot_row.get("high")), _num(spot_row.get("low")), _num(spot_row.get("price"))
    if hi > lo and price > 0:
        pos = (price - lo) / (hi - lo)
        score += pos * 1.2
        if pos > 0.85:
            notes.append("收于高位")
        elif pos < 0.3:
            notes.append("收于低位")

    # MACD
    dif, dea, macd = _num(last.get("dif")), _num(last.get("dea")), _num(last.get("macd"))
    if macd > 0 and dif > dea and dif > 0:
        score += 1.0
        notes.append("MACD红柱")
    elif macd > 0:
        score += 0.6
    elif dif > dea:
        score += 0.4

    # RSI 健康区间
    rsi = _num(last.get("rsi14"), 50)
    if 45 <= rsi <= 70:
        score += 0.8
        notes.append(f"RSI{rsi:.0f}")
    elif 70 < rsi <= 82:
        score += 0.4
    elif rsi > 85:
        score -= 0.3
        notes.append("RSI超买")

    # 波动适中
    atr = _num(last.get("atr_pct"), 3)
    if 1.5 <= atr <= 6.0:
        score += 0.5

    return _clip(score), "；".join(notes[:3])


# ==========================================================
# 3. 周期因子
# ==========================================================
def factor_cycle(ind: pd.DataFrame) -> tuple[float, str]:
    """周期：距60日高点位置、阶段、20日涨幅"""
    if ind.empty or len(ind) < 25:
        return 0.0, ""
    score = 0.0
    notes = []
    last = ind.iloc[-1]
    price = _num(last.get("close"))

    hh60 = _num(last.get("hh60"), price)
    if hh60 > 0:
        pos = price / hh60
        if pos >= 0.98:
            score += 1.6
            notes.append("创新高附近")
        elif pos >= 0.92:
            score += 1.2
            notes.append(f"距高点{(1-pos)*100:.1f}%")
        elif pos >= 0.85:
            score += 0.8
        elif pos < 0.7:
            score += 0.2
            notes.append("深跌位")

    ret20 = _num(last.get("ret20"))
    if 3 <= ret20 <= 25:
        score += 1.2
        notes.append(f"20日涨{ret20:.0f}%")
    elif 25 < ret20 <= 45:
        score += 0.7
    elif -5 <= ret20 < 3:
        score += 0.6
    elif ret20 < -15:
        score += 0.1

    # 站上均线计数
    cnt = 0
    for p in (5, 10, 20, 60):
        ma = _num(last.get(f"ma{p}"), 0)
        if ma > 0 and price > ma:
            cnt += 1
    score += cnt * 0.35
    if cnt >= 4:
        notes.append("站上4线")
    elif cnt <= 1:
        notes.append("破位")

    return _clip(score), "；".join(notes[:3])


# ==========================================================
# 4. 题材因子
# ==========================================================
def factor_theme(spot_row: dict, board_stats: dict) -> tuple[float, str]:
    """题材：所属板块联动强度、板块内涨幅排名"""
    score = 0.0
    notes = []

    board = spot_row.get("board", "")
    if board and board_stats and board in board_stats:
        st = board_stats[board]
        up_cnt = st.get("up", 0)
        total = st.get("total", 1)
        avg_chg = st.get("avg_chg", 0)
        ratio = up_cnt / max(total, 1)
        if ratio >= 0.8 and avg_chg >= 2:
            score += 2.5
            notes.append(f"{board}板块强(涨{up_cnt}/{total})")
        elif ratio >= 0.6:
            score += 1.8
            notes.append(f"{board}板块联动")
        elif ratio >= 0.4:
            score += 1.0
        else:
            score += 0.3
            notes.append(f"{board}板块弱")
        if avg_chg >= 3:
            score += 1.2
        elif avg_chg >= 1.5:
            score += 0.8
        elif avg_chg >= 0.5:
            score += 0.4
    else:
        score += 1.0  # 无板块信息给中性分

    # 涨幅在全市场前列 = 人气
    pct_rank = _num(spot_row.get("pct_rank"), 0.5)
    score += (1.0 - pct_rank) * 1.5
    if pct_rank < 0.05:
        notes.append("涨幅居前5%")

    return _clip(score), "；".join(notes[:3])


# ==========================================================
# 5. 形态因子
# ==========================================================
def factor_pattern(ind: pd.DataFrame) -> tuple[float, str]:
    """形态：缩量回调、下影承接、突破前高、连阳"""
    if ind.empty or len(ind) < 21:
        return 0.0, ""
    score = 0.0
    notes = []
    last = ind.iloc[-1]
    prev = ind.iloc[-2]

    o, h, l, c = (_num(last.get(k)) for k in ("open", "high", "low", "close"))
    po, pc = _num(prev.get("open")), _num(prev.get("close"))

    # 下影线承接
    body = abs(c - o)
    rng = max(h - l, 1e-6)
    lower_shadow = min(o, c) - l
    if lower_shadow / rng > 0.35 and lower_shadow > body * 0.8:
        score += 1.2
        notes.append(f"下影{lower_shadow/rng*100:.0f}%承接")

    # 阳包阴 / 反包
    if c > o and po > pc and c > po and o < pc:
        score += 1.3
        notes.append("阳包阴")
    elif c > o and c > _num(prev.get("high", 0)):
        score += 0.8
        notes.append("上破昨高")

    # 连阳
    pct = ind["pct"].iloc[-4:]
    ups = int((pct > 0).sum())
    if ups >= 3:
        score += 1.0
        notes.append(f"近{ups}阳")

    # 距20日/10日高点的突破状态
    hh20 = _num(last.get("hh20"), c)
    hh10 = _num(last.get("hh10"), c)
    if hh20 > 0 and c >= hh20 * 0.995:
        score += 1.5
        notes.append("破20日高")
    elif hh10 > 0 and c >= hh10 * 0.995:
        score += 1.0
        notes.append("破10日高")

    # 缩量小阴整理（健康回调）
    vr = _num(last.get("vol_ratio"), 1)
    if c < o and vr < 0.8 and _num(last.get("pct")) > -4:
        score += 0.6
        notes.append("缩量小阴")

    return _clip(score), "；".join(notes[:3])


# ==========================================================
# 6. 均线因子
# ==========================================================
def factor_ma(ind: pd.DataFrame) -> tuple[float, str]:
    """均线：多头排列、粘合、斜率、金叉"""
    if ind.empty or len(ind) < 21:
        return 0.0, ""
    score = 0.0
    notes = []
    last = ind.iloc[-1]
    c = _num(last.get("close"))
    ma5, ma10 = _num(last.get("ma5")), _num(last.get("ma10"))
    ma20, ma30 = _num(last.get("ma20")), _num(last.get("ma30"))
    ma60 = _num(last.get("ma60"))

    # 多头排列
    if ma5 > ma10 > ma20 > 0:
        score += 1.5
        notes.append("MA5>10>20")
        if ma20 > ma60 > 0:
            score += 0.6
            notes.append("多头排列")

    # 站上 MA60
    if ma60 > 0 and c > ma60:
        score += 0.7

    # 均线粘合度
    mas = [m for m in (ma5, ma10, ma20, ma30) if m > 0]
    if len(mas) == 4:
        spread = (max(mas) - min(mas)) / min(mas) * 100
        if spread <= 5.0:
            score += 1.4
            notes.append(f"四线粘合{spread:.1f}%")
        elif spread <= 9.0:
            score += 0.9
            notes.append(f"四线收敛{spread:.1f}%")

    # 斜率
    s20 = _num(last.get("ma20_slope"))
    s60 = _num(last.get("ma60_slope"))
    if s20 > 1.0:
        score += 0.7
        notes.append(f"MA20斜率{s20:.1f}%")
    elif s20 > 0:
        score += 0.4
    if s60 > 0:
        score += 0.4

    # 金叉（近3日 MA5 上穿 MA10）
    if len(ind) >= 18 and "ma5" in ind and "ma10" in ind:
        tail = ind.tail(4)
        cross = False
        for i in range(1, len(tail)):
            if (
                _num(tail.iloc[i].get("ma5")) > _num(tail.iloc[i].get("ma10"))
                and _num(tail.iloc[i - 1].get("ma5")) <= _num(tail.iloc[i - 1].get("ma10"))
            ):
                cross = True
        if cross:
            score += 0.8
            notes.append("MA5上穿MA10")

    return _clip(score), "；".join(notes[:3])


# ==========================================================
# 综合打分
# ==========================================================
FACTOR_KEYS = ("capital", "daily", "cycle", "theme", "pattern", "ma")
FACTOR_CN = {
    "capital": "资金", "daily": "日线", "cycle": "周期",
    "theme": "题材", "pattern": "形态", "ma": "均线",
}


def compute_factors(spot_row: dict, ind: pd.DataFrame, board_stats: dict, weights: dict,
                    max_score: float = 5.0) -> dict:
    """六维因子 + 加权总分"""
    cap_s, cap_n = factor_capital(spot_row, ind)
    day_s, day_n = factor_daily(spot_row, ind)
    cyc_s, cyc_n = factor_cycle(ind)
    thm_s, thm_n = factor_theme(spot_row, board_stats)
    pat_s, pat_n = factor_pattern(ind)
    ma_s, ma_n = factor_ma(ind)

    raw = {
        "capital": cap_s, "daily": day_s, "cycle": cyc_s,
        "theme": thm_s, "pattern": pat_s, "ma": ma_s,
    }
    notes = {
        "capital": cap_n, "daily": day_n, "cycle": cyc_n,
        "theme": thm_n, "pattern": pat_n, "ma": ma_n,
    }

    total = 0.0
    wsum = 0.0
    for k in FACTOR_KEYS:
        w = _num(weights.get(k), 1.0 / 6)
        total += raw[k] * w
        wsum += w
    if wsum > 0:
        total = total / wsum

    # 归一化到 0~10 展示（幻方面板是 x/5，此处保留 5 分制）
    return {"scores": raw, "notes": notes, "total": round(min(total, max_score), 2)}
