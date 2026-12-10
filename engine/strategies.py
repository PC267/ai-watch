"""AI 盯盘 · 六策略引擎

对照工作台截图中的六个策略卡：
  ① N字反转    ② 倍量过左峰   ③ 均线粘合
  ④ 箱体突破    ⑤ 老鸭头       ⑥ 强势趋势

每个策略接收 (spot_row, ind) 返回命中详情 dict | None。
命中详情包含: strategy/id/name/tag、命中原因 reason、细分形态标签 shape。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd



def _cols(ind: pd.DataFrame) -> dict:
    """一次性把策略需要的列取成 numpy 数组（策略内共用，避免反复 iloc/getitem）"""
    cached = ind.attrs.get("_aw_cols")
    if isinstance(cached, dict) and cached.get("_n") == len(ind):
        return cached
    need = ("close", "high", "low", "open", "volume", "amount", "pct",
            "ma5", "ma10", "ma20", "ma30", "ma60", "ma120",
            "vol_ratio", "ma60_slope", "ma20_slope", "dif", "dea", "macd",
            "atr_pct", "atr14", "rsi14", "amp", "ret5", "ret20", "ret60",
            "hh10", "hh20", "hh60", "ll20", "volatility20")
    d: dict = {"_n": len(ind)}
    for c in need:
        if c in ind.columns:
            d[c] = ind[c].to_numpy(dtype=float, copy=False)
    ind.attrs["_aw_cols"] = d
    return d


def _last(cols: dict, name: str, d=0.0) -> float:
    arr = cols.get(name)
    if arr is None or len(arr) == 0:
        return d
    return _n(arr[-1], d)


def _at(cols: dict, name: str, i: int, d=0.0) -> float:
    arr = cols.get(name)
    if arr is None or i >= len(arr) or i < -len(arr):
        return d
    return _n(arr[i], d)


def _last_raw(cols: dict, name: str):
    """取列末值原始 float；列缺失返回 None，值为 NaN 时原样返回 NaN。
    用于必须区分「数据缺失」与「合法默认值」的校验点。"""
    arr = cols.get(name)
    if arr is None or len(arr) == 0:
        return None
    try:
        return float(arr[-1])
    except Exception:
        return None


def _n(x, d=0.0) -> float:
    """强制转成 Python 标量 float（pandas3 下 Series/array 也能安全取值）"""
    try:
        if hasattr(x, "item") and getattr(x, "ndim", 0) == 0:
            x = x.item()
        elif hasattr(x, "iloc"):
            x = x.iloc[-1] if len(x) else d
        v = float(x)
        return d if v != v else v
    except Exception:
        return d


# ==========================================================
# ① N 字反转：上涨 → 回调 → 再起
# ==========================================================
def s_n_reversal(row: dict, ind: pd.DataFrame, p: dict) -> dict | None:
    if ind.empty or len(ind) < max(p.get("trend_ma", 60), 25) + 2:
        return None
    co = _cols(ind)
    c = _last(co, "close")
    price = _n(row.get("price"))
    tma = _last(co, f"ma{p.get('trend_ma', 60)}")
    pma = _last(co, f"ma{p.get('pullback_ma', 20)}")
    if price <= 0:
        price = c
    if tma <= 0 or pma <= 0:
        return None

    # 条件1：长趋势向上
    trend_slope = _last(co, "ma60_slope")
    if not (price > tma and trend_slope > -0.5):
        return None

    # 条件2：近期有回调（近 10 日最高点回撤 2% ~ max_pullback_pct+8，默认 2~15）
    hi_arr = co.get("high")
    recent_high = float(np.nanmax(hi_arr[-10:])) if hi_arr is not None and len(hi_arr) >= 10 else 0.0
    if recent_high <= 0:
        return None
    pullback = (recent_high - price) / recent_high * 100   # 与 touch 统一用 price（实时/收盘一致）
    max_pb = p.get("max_pullback_pct", 7.0)
    if not (2.0 <= pullback <= max_pb + 8):
        return None

    # 条件3：回踩到 20 日线附近（含向上容差）
    touch = abs(price - pma) / pma * 100
    near_ma = touch <= p.get("touch_pct", 2.5) + 1.5

    # 条件4：回调量能受限（实际阈值为 vol_shrink + 0.5，默认 1.35）
    # 回测：直接取 vol_shrink(0.85) 会使信号量归零（100只×200日 从 355 条降到 0），
    # 故 +0.5 容差属必要宽松，语义是"下跌不放量"而非"缩量"。配置名保留以兼容。
    vr = _last(co, "vol_ratio", 1.0)
    vol_shrink = vr <= p.get("vol_shrink", 0.85) + 0.5

    # 条件5：当日转强（红盘或收在高位）
    chg = _n(row.get("change_pct"))
    turned_up = chg > -0.5

    if not (near_ma and vol_shrink and turned_up):
        return None

    strength = 0
    if 1.5 <= pullback <= max_pb:
        strength += 1
    if touch <= 1.5:
        strength += 1
    if chg > 1.0:
        strength += 1

    return {
        "id": "n_reversal",
        "reason": f"MA60向上·回踩20日线{touch:.1f}%·回调{pullback:.1f}%",
        "shape": "1/1/0" if strength >= 2 else "1/0/1",
        "extra": {"pullback": round(pullback, 2), "touch": round(touch, 2)},
    }


# ==========================================================
# ② 倍量过左峰
# ==========================================================
def s_double_peak(row: dict, ind: pd.DataFrame, p: dict) -> dict | None:
    lb = p.get("lookback", 10)
    if ind.empty or len(ind) < lb + 6:
        return None
    co = _cols(ind)
    c = _last(co, "close")
    price = _n(row.get("price"), c)
    if price <= 0:
        price = c

    # 左峰 = 前 N 日（不含今日）的最高价
    hi_arr = co.get("high")
    if hi_arr is None or len(hi_arr) < lb + 1:
        return None
    # 左峰窗口全 NaN（停牌/数据缺失）时 nanmax 返回 nan，`nan <= 0` 为 False 会穿透
    left_peak = float(np.nanmax(hi_arr[-(lb + 1):-1]))
    if not np.isfinite(left_peak) or left_peak <= 0:
        return None

    # 量能倍数
    vr = _last(co, "vol_ratio", 0)
    if vr <= 0:
        vr = _n(row.get("vol_ratio_now"), 0)
    need = p.get("vol_ratio", 2.0)
    if vr < need:
        return None

    # 突破左峰
    brk_pct = p.get("break_pct", 0.5)
    if price < left_peak * (1 + brk_pct / 100):
        return None

    # 昨日尚未突破（今日才是过峰动作），允许 1~2 日在峰上
    # prev_c 缺失时 _at 返回 0.0，`0 < x` 恒 True → 恒判为 fresh，会导致连续多日重复出信号
    prev_c = _at(co, "close", -2)
    if not np.isfinite(prev_c) or prev_c <= 0:
        return None
    fresh = prev_c < left_peak * 1.002
    if not fresh and _at(co, "high", -3) > left_peak * 1.01:
        return None

    upside = (price - left_peak) / left_peak * 100
    return {
        "id": "double_peak",
        "reason": f"倍量{vr:.1f}过左峰·突破{upside:.1f}%",
        "shape": "1/0/2",
        "extra": {"left_peak": round(left_peak, 2), "upside": round(upside, 2)},
    }


# ==========================================================
# ③ 均线粘合
# ==========================================================
def s_ma_squeeze(row: dict, ind: pd.DataFrame, p: dict) -> dict | None:
    mas_p = p.get("ma_list", [5, 10, 20, 30])
    if ind.empty or len(ind) < max(max(mas_p), p.get("require_above", 60)) + 2:
        return None
    co = _cols(ind)
    price = _n(row.get("price"), _last(co, "close"))

    vals = [(_last(co, f"ma{m}"), m) for m in mas_p]
    vals = [(v, m) for v, m in vals if v > 0]
    if len(vals) < len(mas_p):
        return None
    arr = [v for v, _ in vals]
    spread = (max(arr) - min(arr)) / min(arr) * 100
    if spread > p.get("squeeze_pct", 5.0):
        return None

    # 站上 MA60
    need_ma = p.get("require_above", 60)
    m_req = _last(co, f"ma{need_ma}")
    if m_req <= 0 or price < m_req * 0.995:
        return None

    # 连涨
    pct_arr = co.get("pct")
    pct3 = pct_arr[-3:] if pct_arr is not None else np.array([])
    if int(np.nansum(pct3 > 0)) < 2:
        return None

    # 日内振幅限制
    amp = _last(co, "amp", 0)
    if amp > p.get("max_intraday", 5.0) * 2.5:
        return None

    # 金叉在近期（numpy 向量化）
    w = p.get("cross_within", 3) + 2
    a5 = ind["ma5"].to_numpy(dtype=float, copy=False)[-w:]
    a10 = ind["ma10"].to_numpy(dtype=float, copy=False)[-w:]
    ok = np.isfinite(a5) & np.isfinite(a10)
    cross_ok = bool(np.any(ok[1:] & (a5[1:] > a10[1:]) & (a5[:-1] <= a10[:-1])))
    # 未金叉但价格已在粘合区上方也计入
    if not cross_ok and price < max(arr) * 1.01:
        return None

    return {
        "id": "ma_squeeze",
        "reason": f"四线粘合{spread:.1f}%·站上MA{need_ma}"
                  + ("·金叉" if cross_ok else "·待发散"),
        "shape": "1/1/1",
        "extra": {"spread": round(spread, 2)},
    }


# ==========================================================
# ④ 箱体突破
# ==========================================================
def s_box_break(row: dict, ind: pd.DataFrame, p: dict) -> dict | None:
    bd = p.get("box_days", 20)
    if ind.empty or len(ind) < bd + 3:
        return None
    co = _cols(ind)
    price = _n(row.get("price"), _last(co, "close"))

    hi_arr, lo_arr = co.get("high"), co.get("low")
    cl_arr = co.get("close")
    if hi_arr is None or lo_arr is None or len(hi_arr) < bd + 2:
        return None
    box_hi = hi_arr[-(bd + 1):-1]
    box_lo = lo_arr[-(bd + 1):-1]
    box_cl = cl_arr[-(bd + 1):-1]
    # 箱体窗口全 NaN 时 nanmax/nanmin 返回 nan，`nan <= 0` 为 False 会穿透
    box_high = float(np.nanmax(box_hi))
    box_low = float(np.nanmin(box_lo))
    if not (np.isfinite(box_high) and np.isfinite(box_low)):
        return None
    if box_low <= 0 or box_high <= 0:
        return None
    rng = (box_high - box_low) / box_low * 100
    if rng > p.get("max_range_pct", 30.0):
        return None
    # 箱体要够"横"：箱内收盘标准差小
    box_cv = float(np.nanstd(box_cl) / max(abs(np.nanmean(box_cl)), 1e-6)) * 100
    if box_cv > p.get("max_box_cv", 9.0):
        return None

    # 放量出箱
    vr = _last(co, "vol_ratio", 0) or _n(row.get("vol_ratio_now"), 0)
    if vr < p.get("vol_ratio", 1.5):
        return None

    brk = p.get("break_pct", 0.3)
    if price < box_high * (1 + brk / 100):
        return None

    # 今日才出箱（2 日内），避免重复触发
    # prev_c 缺失时 _at 返回 0.0，`0 >= x` 恒 False → 不拦截，同样会重复触发
    prev_c = _at(co, "close", -2)
    if not np.isfinite(prev_c) or prev_c <= 0:
        return None
    if prev_c >= box_high * 1.005:
        return None

    return {
        "id": "box_break",
        "reason": f"箱体{rng:.0f}%振荡{bd}日·放量{vr:.1f}出箱",
        "shape": "1/1/2",
        "extra": {"box_high": round(box_high, 2), "range": round(rng, 2)},
    }


# ==========================================================
# ⑤ 老鸭头（经典形态：鸭头拉升 → 鸭鼻孔（MA5/MA10 死叉回踩）→ 鸭嘴张开）
# ==========================================================
def s_duck_head(row: dict, ind: pd.DataFrame, p: dict) -> dict | None:
    sma = p.get("support_ma", 60)
    if ind.empty or len(ind) < sma + 25:
        return None
    last = ind.iloc[-1]
    price = _n(row.get("price"), _n(last.get("close")))
    support = _n(last.get(f"ma{sma}"))
    ma5 = _n(last.get("ma5"))
    ma10 = _n(last.get("ma10"))
    ma20 = _n(last.get("ma20"))
    if support <= 0 or ma5 <= 0 or ma10 <= 0 or ma20 <= 0 or price <= 0:
        return None

    cs = ind["close"]
    m5s = ind["ma5"] if "ma5" in ind else cs.rolling(5).mean()
    m10s = ind["ma10"] if "ma10" in ind else cs.rolling(10).mean()
    m20s = ind["ma20"] if "ma20" in ind else cs.rolling(20).mean()

    # --- 1) 鸭头：前期 MA20 明显抬升（向量化取值） ---
    if len(ind) < 35:
        return None
    m20_arr = ind["ma20"].to_numpy(dtype=float, copy=False)[-35:]
    m20_arr = m20_arr[np.isfinite(m20_arr)]
    if m20_arr.size < 20:
        return None
    m20_start = float(m20_arr[0])
    m20_peak = float(m20_arr.max())
    if m20_start <= 0 or m20_peak <= 0:
        return None
    ma20_rise = (m20_peak - m20_start) / m20_start * 100      # 鸭头阶段 MA20 抬升幅度
    if ma20_rise < p.get("surge_pct", 5.0):
        return None

    # --- 2) 鸭鼻孔：MA5 曾在近期下穿 MA10（numpy 向量化，性能关键） ---
    n_win = 16
    a5 = ind["ma5"].to_numpy(dtype=float, copy=False)[-n_win:]
    a10 = ind["ma10"].to_numpy(dtype=float, copy=False)[-n_win:]
    valid = np.isfinite(a5) & np.isfinite(a10)
    prev_above = np.zeros_like(valid)
    prev_above[1:] = (a5[:-1] >= a10[:-1]) & valid[:-1]
    cross = valid & (a5 < a10) & prev_above
    idxs = np.nonzero(cross)[0]
    if idxs.size == 0:
        return None
    days_since_hole = int(len(a5) - 1 - idxs[-1])
    if days_since_hole > p.get("pullback_days", 12):
        return None

    # --- 3) 回调不破支撑：收盘不破 MA60（长趋势未坏），且回撤可控 ---
    if price < support * 0.98:
        return None
    pk = ind["close"].to_numpy(dtype=float, copy=False)[-25:]
    peak_close = float(np.nanmax(pk)) if pk.size else 0.0
    cur_dd = (peak_close - price) / peak_close * 100 if peak_close > 0 else 99
    if not (0.5 <= cur_dd <= p.get("max_pullback", 15.0)):
        return None

    # --- 4) 鸭鼻孔收窄后重新张开：MA5 今日上翘 / 站上 MA5 或 MA10 ---
    _m5arr = m5s.to_numpy(dtype=float, copy=False)
    m5_now = _n(_m5arr[-1])
    m5_prev = _n(_m5arr[-2])
    m5_up = m5_now > m5_prev
    above = price > min(m5_now, ma10)
    if not (m5_up and above):
        return None

    # --- 5) MACD 在零轴附近上方（回踩不破，趋势还在） ---
    # 原代码只取了 dif/macd 从未使用，条件形同虚设；此处补上实现。
    dif = _n(last.get("dif"))
    if "dif" in ind.columns:
        dif_floor = p.get("macd_dif_floor", -1e9)   # 默认不拦截，配置后才生效
        if not np.isfinite(dif) or dif < dif_floor:
            return None

    gap = abs(m5_now - ma10) / max(price, 1) * 100
    if m5_now > ma10 and m5_up and gap < 1.5:
        stage = "鸭嘴张开"
    elif m5_now < ma10 and gap < 2.0:
        stage = "鸭鼻孔"
    else:
        stage = "鸭头初成"

    return {
        "id": "duck_head",
        "reason": f"{stage}·鸭头MA20抬升{ma20_rise:.0f}%·回调{cur_dd:.1f}%·守MA{sma}",
        "shape": "1/0/1",
        "extra": {
            "surge": round(ma20_rise, 2),
            "drawdown": round(cur_dd, 2),
            "days_since_hole": int(days_since_hole),
        },
    }


# ==========================================================
# ⑥ 强势趋势
# ==========================================================
def s_strong_trend(row: dict, ind: pd.DataFrame, p: dict) -> dict | None:
    mas_p = p.get("ma_list", [5, 10, 20, 60])
    if ind.empty or len(ind) < max(mas_p) + 10:
        return None
    last = ind.iloc[-1]
    price = _n(row.get("price"), _n(last.get("close")))

    vals = [_n(last.get(f"ma{m}")) for m in mas_p]
    if any(v <= 0 for v in vals):
        return None
    # 严格多头排列
    for i in range(len(vals) - 1):
        if vals[i] <= vals[i + 1]:
            return None

    # 均线上行
    s20 = _n(last.get("ma20_slope"))
    s60 = _n(last.get("ma60_slope"))
    if s60 < -0.2:
        return None

    # 当日不能大跌破位
    chg = _n(row.get("change_pct"), _n(last.get("pct")))
    if chg < -2.5:
        return None

    return {
        "id": "strong_trend",
        "reason": f"MA{'>'.join(str(m) for m in mas_p)}多头·MA20斜率{s20:.1f}%",
        "shape": "1/1/1",
        "extra": {"ma20_slope": round(s20, 2), "ma60_slope": round(s60, 2)},
    }



# ==========================================================
# 信号确认过滤器（形态命中后的二次确认，量化核心）
# ==========================================================
def confirm_signal(row: dict, co: dict, mode: str = "default",
                   min_pos: float | None = None) -> tuple[bool, str]:
    """形态命中后的买盘确认。

    mode:
      default  —— 趋势/突破类：收阳 + 量能 + 涨幅区间
      reversal —— 超跌反转类：允许收阴，但要求收在日内区间上沿（承接）
                  且不放巨量出货、跌幅不超阈值
      pullback —— 缩量回踩类：允许收阴或平，但要求缩量且不破位

    三个都要满足（缺一即为无效信号，直接丢弃）：
      C1 当日收阳且收在日内区间上沿（有真实买盘承接，不是冲高回落）
      C2 当日量能不低于近5日均量（不能是缩量虚突破）
      C3 当日涨幅落在可持有区间（不追尾盘跳水，不追一字板）
    """
    o = _last(co, "open")
    c = _last(co, "close")
    h = _last(co, "high")
    lo = _last(co, "low")
    v = _last(co, "volume")
    chg = _n(row.get("change_pct"), _last(co, "pct"))
    prev_c = _at(co, "close", -2)

    if c <= 0 or h <= lo:
        return False, ""

    pos = (c - lo) / (h - lo)          # 收盘在日内区间的位置
    # 量能缺失不能当成"中性值 1.0"放行（default 模式 vr<0.95、pullback 模式 vr>1.6 都会失效）
    vol_arr = co.get("volume")
    if vol_arr is not None and len(vol_arr) >= 6:
        base = float(np.nanmean(vol_arr[-6:-1]))
        if not np.isfinite(base) or base <= 0 or not np.isfinite(v):
            return False, "量能缺失"
        vr = v / base
        if not np.isfinite(vr):
            return False, "量能缺失"
    else:
        vr = _last(co, "vol_ratio", 1.0)

    if mode == "reversal":
        # 超跌反转：允许收阴，但要求真实的日内承接。
        # 承接门槛 pos>=0.35：原 0.20 形同虚设（收在日内 25% 位的单边下跌票也能过）。
        # 右侧确认：收盘不低于昨收的 right_confirm_ratio 倍（默认 0.98，容忍小幅低收）。
        need_pos = 0.35 if min_pos is None else _n(min_pos, 0.35)
        if pos < need_pos:
            return False, "无承接"
        if vr > 4.0:
            return False, "放巨量出货"
        if chg < -9.5 or chg > 0.0:
            return False, "涨幅越界"
        if prev_c > 0 and c < prev_c * 0.98:
            return False, "收盘续破"
        return True, f"承接{pos*100:.0f}%位·量比{vr:.1f}"

    if mode == "pullback":
        # 缩量回踩：允许收阴/平，强调缩量洗盘
        if pos < 0.40:
            return False, "破位收盘"
        if vr > 1.6:
            return False, "放量"
        if chg < -4.5 or chg > 4.0:
            return False, "涨幅越界"
        return True, f"缩量回踩{pos*100:.0f}%位·量比{vr:.1f}"

    # default：趋势/突破类
    if c < o or pos < 0.60:
        return False, "收阴/回落"
    if vr < 0.95:
        return False, "缩量"
    if chg < 0.0 or chg > 9.5:
        return False, "涨幅越界"
    return True, f"收阳{pos*100:.0f}%位·量比{vr:.1f}"



# ==========================================================
# ⑦ 超跌反转（移植自 daily_stock_analysis / AlphaSift）
# 跌幅可控、流动性仍在、具备修复观察价值的反转候选
# 回测：1日胜率 57.4% / 均收益 +0.657% / 盈亏比 1.42（择时后）
# ==========================================================
def s_oversold_reversal(row: dict, ind: pd.DataFrame, p: dict) -> dict | None:
    if ind.empty or len(ind) < 70:
        return None
    co = _cols(ind)
    c = _last(co, "close")
    price = _n(row.get("price"), c)
    chg = _n(row.get("change_pct"), _last(co, "pct"))

    # 条件1：当日必须下跌，且跌幅可控（-8% ~ -1%）
    lo_pct = p.get("change_min", -8.0)
    hi_pct = p.get("change_max", -1.0)
    if not (lo_pct <= chg <= hi_pct):
        return None

    # 条件2：未深度破位（不低于 MA60 的 80%）
    # ma60 缺失/NaN（次新股、上市<60日）时直接不出信号：破位保护不能静默失效
    ma60 = _last(co, "ma60")
    if not np.isfinite(ma60) or ma60 <= 0:
        return None
    if price < ma60 * p.get("break_ma60_ratio", 0.80):
        return None

    # 条件3：流动性仍在（当日量 / 近5日均量 ≥ 0.8）
    # NaN 会穿透比较（NaN<x 恒为 False），必须显式拦截
    vol = co.get("volume")
    if vol is None or len(vol) < 6:
        return None
    base = float(np.nanmean(vol[-6:-1]))
    if not np.isfinite(base) or base <= 0:
        return None
    today_vol = float(vol[-1])
    if not np.isfinite(today_vol):
        return None
    vr = today_vol / base
    if not np.isfinite(vr) or vr < p.get("min_vol_ratio", 0.8):
        return None

    # 条件4：超跌程度确认（RSI 偏低，且近20日有回撤）
    rsi_raw = _last_raw(co, "rsi14")
    ret20_raw = _last_raw(co, "ret20")
    if rsi_raw is None or not np.isfinite(rsi_raw):
        return None                       # RSI 数据缺失：无从判断超跌，不出信号
    rsi = rsi_raw
    if rsi > p.get("max_rsi", 35.0):
        return None
    if ret20_raw is None or not np.isfinite(ret20_raw):
        return None                       # 20日涨幅数据缺失：不出信号
    ret20 = ret20_raw
    if ret20 > p.get("max_ret20", 0.0):
        return None

    # 条件5：不能是连续跌停形态（近3日跌幅过深）
    pct = co.get("pct")
    if pct is not None and len(pct) >= 3:
        if float(np.nansum(pct[-3:])) < p.get("max_3d_drop", -18.0):
            return None

    depth = (ma60 / price - 1) * 100 if ma60 > 0 and price > 0 else 0
    return {
        "id": "oversold_reversal",
        "reason": f"超跌{chg:.1f}%·RSI{rsi:.0f}·量能{vr:.1f}·低于MA60 {depth:.0f}%",
        "shape": "0/1/2",
        "extra": {"chg": round(chg, 2), "rsi": round(rsi, 1),
                  "vol_ratio": round(vr, 2), "depth": round(depth, 2)},
    }


# ==========================================================
# ⑧ 缩量回踩（移植自 daily_stock_analysis / AlphaSift）
# 上升趋势中缩量回踩均线支撑，趋势延续的入场机会
# 回测：1日胜率 53.1% / 均收益 +0.429% / 盈亏比 1.42（择时后）
# ==========================================================
def s_shrink_pullback(row: dict, ind: pd.DataFrame, p: dict) -> dict | None:
    if ind.empty or len(ind) < 70:
        return None
    co = _cols(ind)
    c = _last(co, "close")
    price = _n(row.get("price"), c)
    ma5, ma10, ma20 = _last(co, "ma5"), _last(co, "ma10"), _last(co, "ma20")
    if ma20 <= 0 or price <= 0:
        return None

    # 条件1：均线多头（MA5 > MA10）且价在 MA20 上方
    if not (ma5 > ma10):
        return None
    if price <= ma20:
        return None

    # 条件2：缩量（当日量 / 20日均量 ≤ 1.5）—— 洗盘而非出货
    # NaN 会穿透 `NaN > 1.5 == False`，必须显式拦截
    vol = co.get("volume")
    if vol is None or len(vol) < 21:
        return None
    base20 = float(np.nanmean(vol[-21:-1]))
    if not np.isfinite(base20) or base20 <= 0:
        return None
    today_vol = float(vol[-1])
    if not np.isfinite(today_vol):
        return None
    vr20 = today_vol / base20
    if not np.isfinite(vr20) or vr20 > p.get("vol_ratio_20d_max", 1.5):
        return None

    # 条件3：回踩幅度适中（相对 MA20 在 -2% ~ 8%）
    dev = (price / ma20 - 1) * 100
    if not (p.get("pullback_min", -2.0) <= dev <= p.get("pullback_max", 8.0)):
        return None

    # 条件4：波动可控（ATR ≤ 6.5%）
    atr = _last(co, "atr_pct", 0)
    if atr > p.get("atr_max", 6.5):
        return None

    # 条件5：趋势未破坏（MA20 不下行）
    slope = _last(co, "ma20_slope", 0)
    if slope < p.get("min_ma20_slope", -1.0):
        return None

    return {
        "id": "shrink_pullback",
        "reason": f"缩量{vr20:.1f}回踩MA20·偏离{dev:+.1f}%·ATR{atr:.1f}%",
        "shape": "1/0/1",
        "extra": {"vol_ratio_20d": round(vr20, 2),
                  "pullback_pct": round(dev, 2), "atr": round(atr, 2)},
    }


STRATEGY_FUNCS = {
    "n_reversal": s_n_reversal,
    "double_peak": s_double_peak,
    "ma_squeeze": s_ma_squeeze,
    "box_break": s_box_break,
    "duck_head": s_duck_head,
    "strong_trend": s_strong_trend,
    "oversold_reversal": s_oversold_reversal,
    "shrink_pullback": s_shrink_pullback,
}

# 每个策略的确认模式（决定 confirm_signal 用哪套标准）
STRATEGY_CONFIRM_MODE = {
    "oversold_reversal": "reversal",
    "shrink_pullback": "pullback",
}


def run_strategies(row: dict, ind: pd.DataFrame, strategies: list[dict],
                   require_confirm: bool = True) -> list[dict]:
    """对单只股票跑全部策略，形态命中后再做买盘确认，返回最终命中列表"""
    hits = []
    co = _cols(ind)
    confirmed = None
    conf_note = ""
    for st in strategies:
        if not st.get("enabled", True):
            continue
        fn = STRATEGY_FUNCS.get(st["id"])
        if fn is None:
            continue
        try:
            r = fn(row, ind, st.get("params", {}) or {})
        except Exception as e:
            if __import__("os").environ.get("AW_DEBUG"):
                print(f"[strategy {st['id']}] {row.get('code')}: {type(e).__name__}: {e}")
            r = None
        if not r:
            continue
        # 二次确认：按策略各自的口径（避免超跌/回踩被"必须收阳"误杀）
        if require_confirm:
            mode = STRATEGY_CONFIRM_MODE.get(st["id"], "default")
            if mode != "default":
                _p = st.get("params", {}) or {}
                ok, note = confirm_signal(row, co, mode, _p.get("min_pos"))
                if not ok:
                    continue
                r["confirm"] = note
            else:
                if confirmed is None:
                    confirmed, conf_note = confirm_signal(row, co, "default")
                if not confirmed:
                    continue
                r["confirm"] = conf_note
        r["name"] = st.get("name", st["id"])
        r["tag"] = st.get("tag", "")
        r["order"] = st.get("order", 99)
        hits.append(r)
    return hits
