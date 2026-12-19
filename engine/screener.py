"""AI 盯盘 · 筛选引擎（漏斗流水线）

漏斗结构（对应截图：标准 5,586 → 漏斗 2,132 → 命中 104 → 剔除 11）:
  L0 全市场           universe
  L1 基础门槛过滤      funnel        （价格/成交额/市值/换手/涨幅/ST）
  L2 策略命中          strategies    （六策略并联）
  L3 因子打分 + 门槛   factors       （六维加权 ≥ min_total）
  L4 排序输出          score desc
"""
from __future__ import annotations

import os
import re
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data.fetcher import fetch_hist_batch, fetch_spot
from engine.cross_sec import build_panel, cross_section_score, market_regime
from engine.intraday import intraday_features, inverse_score, tag as intraday_tag
from financial_factors import load_snapshot, fin_tags
from engine.vol_model import feature_frame, load_model, predict_batch, risk_tag
from engine.factors import (
    FACTOR_CN,
    FACTOR_KEYS,
    add_indicators,
    compute_factors,
)
from engine.strategies import run_strategies


# ==========================================================
# .env 读取工具（两段式均线过滤参数用，与 pusher 的 _env 同款轻量实现）
# ==========================================================
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENV_PATH = os.path.join(_BASE_DIR, ".env")
_DOTENV: dict[str, str] = {}


def _load_dotenv() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        with open(_ENV_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip()
                # 去行内注释：仅剥「空白 + #」起头的部分（值里的 # 如密码不受影响）
                if not (len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"')):
                    _m = re.search(r"\s+#", v)
                    if _m:
                        v = v[:_m.start()].rstrip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                out[k] = v
    except FileNotFoundError:
        pass
    except Exception:
        pass
    return out


_DOTENV = _load_dotenv()


def _env(key: str, default: str = "") -> str:
    v = os.environ.get(key)
    if v is not None and v != "":
        return v
    return _DOTENV.get(key, default) or default


def _env_bool(key: str, default: bool = False) -> bool:
    v = _env(key)
    if v in ("", "0", "false", "False", "off", "no"):
        return default if v == "" else False
    return v.lower() in ("1", "true", "yes", "on")


# ==========================================================
# 策略参数：.env 覆盖 config.yaml
# ==========================================================
# .env 里按 <SID>_<PARAM>=<value> 覆盖对应策略参数（只覆盖 config 里已有的 key，
# 避免误写入不存在的字段）。例：
#   SHRINK_PULLBACK_PULLBACK_MAX=12.0 → shrink_pullback.pullback_max
# 回测（494只×11年，T+1开盘买）选出的最优参数，见 results/strat_param_grid.json。
_ENV_PARAM_PREFIX = {
    # .env 键名 = 策略全名_参数名（大写），与已有 SHRINK_PULLBACK_IC 同风格
    "shrink_pullback": ("SHRINK_PULLBACK_", ("vol_ratio_20d_max", "pullback_min",
                                             "pullback_max", "atr_max",
                                             "min_ma20_slope")),
    "ma_squeeze": ("MA_SQUEEZE_", ("squeeze_pct", "cross_within", "max_intraday")),
    "oversold_reversal": ("OVERSOLD_REVERSAL_", ("change_min", "change_max", "max_rsi",
                                                 "min_pos", "min_vol_ratio", "max_ret20")),
}


def _apply_env_strategy_params(strategies: list[dict]) -> list[dict]:
    """用 .env 覆盖 config.yaml 里的策略参数（缺失则保留 config 原值）。"""
    if not strategies:
        return strategies
    out = []
    for st in strategies:
        sid = st.get("id", "")
        prefix, keys = _ENV_PARAM_PREFIX.get(sid, ("", ()))
        if not prefix:
            out.append(st)
            continue
        params = dict(st.get("params") or {})
        for k in keys:
            raw = _env(f"{prefix}{k.upper()}")
            if raw == "":
                continue
            cur = params.get(k)
            try:
                if isinstance(cur, bool):
                    params[k] = raw.lower() in ("1", "true", "yes", "on")
                elif isinstance(cur, int) and not isinstance(cur, bool):
                    params[k] = int(float(raw))
                else:
                    params[k] = float(raw)
            except (TypeError, ValueError):
                try:
                    params[k] = float(raw)
                except (TypeError, ValueError):
                    pass
        st = dict(st)
        st["params"] = params
        out.append(st)
    return out


# ==========================================================
# 板块统计（题材因子用）
# ==========================================================
_BOARD_DEF = {
    "银行": ("600000", "600016", "600036", "601166", "601288", "601398", "601939", "601988", "000001", "002142"),
    "白酒": ("600519", "000858", "000568", "600809", "000596", "603369", "600779", "002304"),
    "券商": ("600030", "601688", "600837", "601211", "000776", "002736", "601099", "600999"),
    "半导体": ("688981", "603986", "002049", "600460", "300661", "603501", "688012", "002371"),
    "新能源": ("300750", "002594", "601012", "300274", "002129", "600438", "300014", "002460"),
    "医药": ("600276", "300760", "000538", "600196", "002007", "300347", "600867", "688180"),
    "地产": ("000002", "600048", "001979", "600383", "000031", "600325", "000656"),
    "有色": ("601899", "600362", "600111", "603993", "600547", "000630", "002466"),
    "电力": ("600011", "600025", "600886", "601985", "000027", "600900"),
    "通信": ("600050", "000063", "600941", "002281", "300308", "600487"),
    "汽车": ("600104", "601633", "000625", "600741", "601238", "002594"),
    "机械": ("600031", "000157", "601100", "600761", "002008", "300124"),
    "军工": ("600760", "600893", "000768", "600038", "600150", "002179"),
    "食品": ("600887", "603288", "000895", "600872", "002557", "600298"),
    "家电": ("000333", "000651", "600690", "002508", "000921"),
    "化工": ("600309", "000792", "600426", "002648", "600486"),
    "传媒": ("300413", "002027", "300251", "600637", "002739"),
    "计算机": ("002230", "600570", "300033", "300454", "002405", "300496"),
    "医疗": ("300003", "300529", "300760", "002223", "300633"),
    "钢铁": ("600019", "000898", "600808", "000709"),
    "煤炭": ("601088", "600188", "601225", "600985"),
    "石化": ("600028", "601857", "600346", "000301"),
    "建筑": ("601668", "601186", "600170", "601390"),
    "农业": ("000876", "002714", "600598", "000998"),
    "电子": ("002475", "002241", "000725", "300433", "603160"),
}

_CODE2BOARD: dict[str, str] = {}
for _b, _codes in _BOARD_DEF.items():
    for _c in _codes:
        _CODE2BOARD.setdefault(_c, _b)


def build_board_stats(spot: pd.DataFrame) -> dict:
    """按板块统计上涨比例与平均涨幅"""
    if spot.empty:
        return {}
    df = spot.copy()
    df["board"] = df["code"].astype(str).str.zfill(6).map(_CODE2BOARD).fillna("")
    out = {}
    for b, g in df[df["board"] != ""].groupby("board"):
        out[b] = {
            "total": int(len(g)),
            "up": int((g["change_pct"] > 0).sum()),
            "avg_chg": float(g["change_pct"].mean()),
        }
    return out


def attach_board(spot: pd.DataFrame) -> pd.DataFrame:
    df = spot.copy()
    df["board"] = df["code"].astype(str).str.zfill(6).map(_CODE2BOARD).fillna("")
    if len(df):
        r = df["change_pct"].rank(ascending=False, pct=True)
        df["pct_rank"] = r.fillna(1.0)
    return df


# ==========================================================
# L1 基础门槛
# ==========================================================
def funnel_filter(spot: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    f = cfg.get("funnel", {})
    if spot.empty:
        return spot

    df = spot.copy()
    # 排除 ST / 退市 / 新股（逐词字面匹配，避免正则语义与 pandas3 arrow 后端不兼容）
    kws = [str(k).strip() for k in f.get("exclude_keywords", []) if str(k).strip()]
    for k in kws:
        kk = k.strip()
        col = df["name"].astype(str).str.upper() if kk.upper() in ("ST", "PT") else df["name"].astype(str)
        if kk.isascii():
            col = col.str.upper()
            kk2 = kk.upper()
        else:
            kk2 = kk
        mask = col.str.contains(kk2, regex=False, na=False).to_numpy(dtype=bool)
        df = df[~mask]

    # 排除指定板块前缀
    for pre in f.get("exclude_boards", []):
        df = df[~df["code"].str.startswith(str(pre))]

    df = df[df["price"] >= f.get("min_price", 0)]
    df = df[df["price"] <= f.get("max_price", 1e9)]
    df = df[df["amount"] >= f.get("min_amount", 0)]

    # 流通市值：腾讯源有，新浪源为 0 → 缺失则跳过该条件
    mv = df["float_mv"].fillna(0)
    has_mv = mv > 0
    df = df[
        (~has_mv)
        | ((mv >= f.get("min_float_mv", 0)) & (mv <= f.get("max_float_mv", 1e15)))
    ]

    # 换手率：缺失(0)时跳过
    to = df["turnover"].fillna(0)
    has_to = to > 0
    df = df[
        (~has_to)
        | ((to >= f.get("min_turnover", 0)) & (to <= f.get("max_turnover", 1e9)))
    ]

    df = df[df["change_pct"] >= f.get("min_change", -99)]
    df = df[df["change_pct"] <= f.get("max_change", 99)]

    return df.reset_index(drop=True)



# ==========================================================
# 单股计算（模块级，供进程池调用；只用可 pickle 的参数）
# ==========================================================
def _analyze_one(rec: dict, hist_tail: pd.DataFrame, strategies: list[dict],
                 board_stats: dict, weights: dict, max_score: float,
                 min_total: float) -> dict | None:
    """单股：指标 → 六策略 → 六维因子；返回入选行或 None"""
    code = rec["code"]
    if hist_tail is None or len(hist_tail) < 25:
        return None
    try:
        last_d = str(hist_tail["date"].iloc[-1])[:10]
        ind = add_indicators(hist_tail, cache_key=f"{code}|{last_d}|{len(hist_tail)}")
    except Exception:
        return None

    ind = ind.copy()
    price = float(rec.get("price") or 0)
    if price > 0 and not ind.empty:
        i_last = len(ind) - 1
        ind.iloc[i_last, ind.columns.get_loc("close")] = price
        hi = float(rec.get("high") or 0)
        lo = float(rec.get("low") or 0)
        op = float(ind.iloc[i_last].get("open") or 0)
        if hi > 0:
            ind.iloc[i_last, ind.columns.get_loc("high")] = max(hi, op)
        if lo > 0:
            ind.iloc[i_last, ind.columns.get_loc("low")] = min(lo, op) if op > 0 else lo
        ind["pct"] = ind["close"].pct_change() * 100

    hits = run_strategies(rec, ind, strategies)
    fac = compute_factors(rec, ind, board_stats, weights, max_score)
    if not hits and fac["total"] < min_total * 1.35:
        return None

    return {
        "code": code,
        "name": rec.get("name", ""),
        "price": round(price, 2),
        "change_pct": round(float(rec.get("change_pct") or 0), 2),
        "turnover": round(float(rec.get("turnover") or 0), 2),
        "amount": float(rec.get("amount") or 0),
        "float_mv": float(rec.get("float_mv") or 0),
        "board": rec.get("board", ""),
        "score": fac["total"],
        "strategy": hits[0]["name"] if hits else "截面優選",
        "strategy_id": hits[0]["id"] if hits else "cross_sec",
        "strategy_tag": hits[0]["tag"] if hits else "量化",
        "shape": hits[0].get("shape", "1/1/1") if hits else "0/1/0",
        "reason": hits[0].get("reason", "") if hits else "技术面+截面综合优选（六策略暂无形态共振）",
        "hit_count": len(hits),
        "all_strategies": [h["name"] for h in hits],
        "fac_scores": fac["scores"],
        "fac_notes": fac["notes"],
    }


def _worker_chunk(args: tuple) -> list[tuple[dict, dict]]:
    """进程池任务：处理一批股票，返回 [(rec, 指标行 dict)]"""
    recs, hist_map, strategies, board_stats, weights, max_score, min_total = args
    out = []
    for rec in recs:
        code = rec["code"]
        h = hist_map.get(code)
        if h is None or len(h) < 25:
            continue
        res = _analyze_one(rec, h, strategies, board_stats, weights, max_score, min_total)
        # 指标尾部用于截面面板
        tail_row = None
        try:
            ind = add_indicators(h)
            last = ind.iloc[-1]
            tail_row = {
                "atr_pct": last.get("atr_pct"),
                "rsi14": last.get("rsi14"),
                "ma60": last.get("ma60"),
                "ma60_slope": last.get("ma60_slope"),
                "vol_ratio": last.get("vol_ratio"),
                "ret20": last.get("ret20"),
                "close": rec.get("price"),
            }
        except Exception:
            pass
        out.append((rec, res, tail_row))
    return out



def build_market_hist(hist_map: dict[str, pd.DataFrame], lookback: int = 40) -> pd.DataFrame:
    """从候选池日线构造市场等权日收益序列（择时用）

    返回 columns: date, mkt_ret
    """
    frames = []
    for h in hist_map.values():
        if h is None or len(h) < lookback + 5:
            continue
        hh = h.sort_values("date")
        ser = pd.Series(
            hh["close"].pct_change().to_numpy() * 100,
            index=pd.to_datetime(hh["date"]).to_numpy(),
        )
        frames.append(ser.tail(lookback + 2))
    if not frames:
        return pd.DataFrame(columns=["date", "mkt_ret"])
    m = pd.concat(frames, axis=1).mean(axis=1).dropna()
    return pd.DataFrame({"date": pd.to_datetime(m.index), "mkt_ret": m.to_numpy()})



def _vol_features_last(ind: pd.DataFrame) -> dict:
    """只计算最后一行的波动率预测特征（lag1），性能友好"""
    if ind is None or len(ind) < 25:
        return {}
    v = ind["volume"].to_numpy(dtype=float)
    hi = ind["high"].to_numpy(dtype=float)
    lo = ind["low"].to_numpy(dtype=float)
    cl = ind["close"].to_numpy(dtype=float)
    n = len(cl)

    amp = (hi - lo) / np.where(cl > 0, cl, np.nan) * 100
    ret = np.full(n, np.nan)
    ret[1:] = cl[1:] / cl[:-1] - 1

    def _m(a, k):
        seg = a[-k:]
        seg = seg[np.isfinite(seg)]
        return float(seg.mean()) if len(seg) else np.nan

    def _s(a, k):
        seg = a[-k:]
        seg = seg[np.isfinite(seg)]
        return float(seg.std()) if len(seg) > 1 else np.nan

    vol20 = _m(v, 20)
    amp1 = amp[-2] if n >= 2 else np.nan      # lag1
    amp5 = _m(amp[:-1], 5) if n > 6 else np.nan
    amp20 = _m(amp[:-1], 20) if n > 21 else np.nan
    rng = hi - lo
    rng_last = rng[-2] if n >= 2 else np.nan
    cl_last = cl[-2] if n >= 2 else np.nan

    return {
        "f_amp1": amp1,
        "f_amp5": amp5,
        "f_amp20": amp20,
        "f_std5": _s(ret[:-1], 5) * 100 if n > 6 else np.nan,
        "f_std20": _s(ret[:-1], 20) * 100 if n > 21 else np.nan,
        "f_vr1": (v[-2] / vol20) if n >= 2 and vol20 else np.nan,
        "f_vr5": ((_m(v[:-1], 5)) / vol20) if vol20 else np.nan,
        "f_ret1": ret[-2] * 100 if n >= 2 and np.isfinite(ret[-2]) else np.nan,
        "f_ret5": ((cl[-2] / cl[-7] - 1) * 100) if n >= 7 else np.nan,
        "f_ret20": ((cl[-2] / cl[-22] - 1) * 100) if n >= 22 else np.nan,
        "f_range1": (rng_last / cl_last * 100) if cl_last and cl_last > 0 else np.nan,
        "f_atr_pct": (_m(amp[:-1], 14)) if n > 15 else np.nan,
        "f_close_pos": (hi[-2] - cl[-2]) / rng_last if rng_last and rng_last > 0 else np.nan,
        "f_vol_regime": (amp5 / amp20) if amp20 else np.nan,
        "f_amp_ratio": (amp1 / amp20) if amp20 and np.isfinite(amp1) else np.nan,
        "f_vp": (abs(ret[-2]) * 100 / (v[-2] / vol20)) if (
            n >= 2 and vol20 and v[-2] > 0 and np.isfinite(ret[-2])) else np.nan,
    }


# ==========================================================
# 主流水线
# ==========================================================
def run_pipeline(cfg: dict, limit: int | None = None, log=print,
                 use_intraday: bool = False) -> dict:
    t0 = time.time()
    stats: dict = {}

    # ---- L0 全市场 ----
    spot = fetch_spot(cfg)
    if spot.empty:
        return {"error": "行情为空", "universe": 0, "funnel": 0, "hits": 0, "rows": [], "stats": stats}

    spot = attach_board(spot)
    universe = len(spot)
    stats["source"] = spot.attrs.get("source", "unknown")
    log(f"L0 全市场 {universe} 只 (源 {stats['source']})")

    # ---- L1 基础门槛 ----
    pool = funnel_filter(spot, cfg)
    funnel_n = len(pool)
    stats["funnel_drop"] = universe - funnel_n
    log(f"L1 基础过滤后 {funnel_n} 只")

    if limit:
        pool = pool.head(limit)

    # 排序：优先量能/涨幅活跃的，保证命中率
    if len(pool):
        pool = pool.assign(
            _act=pool["change_pct"].fillna(0) * 1.0 + pool["turnover"].fillna(0) * 0.5
        ).sort_values("_act", ascending=False).drop(columns=["_act"])

    # ---- 预拉日线（只对候选池，带缓存）----
    codes = pool["code"].tolist()
    log(f"L2 拉取日线 {len(codes)} 只 ...")
    hist_map = fetch_hist_batch(codes, cfg)
    stats["hist_ok"] = len(hist_map)
    log(f"   日线就绪 {len(hist_map)} 只，耗时 {time.time()-t0:.1f}s")

    board_stats = build_board_stats(spot)
    strategies = _apply_env_strategy_params(cfg.get("strategies", []))
    weights = cfg.get("factors", {}).get("weights", {})
    max_score = cfg.get("factors", {}).get("max_score", 5.0)
    min_total = cfg.get("factors", {}).get("min_total", 0.0)

    # ---- L3 并行计算：六策略 + 六维因子 ----
    recs = [dict(r) for _, r in pool.iterrows()]
    rows: list[dict] = []
    panel_rows: list[dict] = []
    workers = max(2, cfg.get("data", {}).get("workers", 8))

    def work(rec: dict):
        code = rec["code"]
        h = hist_map.get(code)
        if h is None or len(h) < 25:
            return None, None
        res = _analyze_one(rec, h, strategies, board_stats, weights, max_score, min_total)
        # 指标尾部（磁盘/内存缓存命中，极快）
        try:
            last_d = str(h["date"].iloc[-1])[:10]
            ind = add_indicators(h, cache_key=f"{code}|{last_d}|{len(h)}")
            last = ind.iloc[-1]
            price = float(rec.get("price") or 0) or float(last.get("close") or 0)
            ma60 = float(last.get("ma60") or 0)
            tail = {
                "code": code,
                "price": price,
                "atr_pct": last.get("atr_pct"), "rsi14": last.get("rsi14"),
                "ma60": ma60,
                "ma5": last.get("ma5"), "ma10": last.get("ma10"),
                "ma60_slope": last.get("ma60_slope"),
                "vol_ratio": last.get("vol_ratio"), "ret20": last.get("ret20"),
                "p_ma60": (price / ma60 - 1) * 100 if ma60 and ma60 > 0 else None,
            }
            # 波动率预测特征：直接算最后一行的 lag1 特征（不做整表 rolling，避免慢）
            try:
                tail.update(_vol_features_last(ind))
            except Exception:
                pass
        except Exception:
            tail = None
        return res, tail

    log(f"L3 计算 {len(recs)} 只（{workers} 线程）...")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res, tail in ex.map(work, recs):
            if tail:
                panel_rows.append(tail)
            if res:
                rows.append(res)

    # ---- L4 截面打分（全候选池 → 命中股截面排序）----
    panel = pd.DataFrame(panel_rows)
    for c in ("atr_pct", "rsi14", "ma60_slope", "vol_ratio", "ret20", "p_ma60"):
        if c in panel.columns:
            panel[c] = pd.to_numeric(panel[c], errors="coerce")
    cs_map: dict[str, float] = {}
    if not panel.empty:
        csdf = cross_section_score(panel, max_score)
        cs_map = dict(zip(csdf["code"], csdf["cs_score"]))
        # 截面分写入行（用于排序与展示）
        for r in rows:
            r["cs_score"] = float(cs_map.get(r["code"], 0.0))
        # 把 ma5/ma10 同步到行（两段式均线过滤用，见 L5）
        _ma5_map = dict(zip(panel["code"], panel.get("ma5", pd.Series(dtype=float))))
        _ma10_map = dict(zip(panel["code"], panel.get("ma10", pd.Series(dtype=float))))
        for r in rows:
            r["ma5"] = _ma5_map.get(r["code"])
            r["ma10"] = _ma10_map.get(r["code"])

    # ---- L4.5 波动率 / 换手率预测（风险管理，非选股）----
    vol_map: dict[str, dict] = {}
    try:
        vm = load_model()
        if vm is not None:
            vdf = predict_batch(panel, vm)
            for _, vr in vdf.iterrows():
                tag, icon = risk_tag(float(vr["pred_vol"]), float(vr["vol_percentile"]))
                vol_map[str(vr["code"])] = {
                    "pred_vol": round(float(vr["pred_vol"]), 2),
                    "pred_to": round(float(vr["pred_to"]), 1),
                    "vol_pct": round(float(vr["vol_percentile"]), 3),
                    "risk_tag": tag,
                    "risk_icon": icon,
                }
            log(f"波动率预测覆盖 {len(vol_map)} 只")
    except Exception as e:
        if os.environ.get("AW_DEBUG"):
            print(f"[vol_model] {type(e).__name__}: {e}")

    for r in rows:
        v = vol_map.get(r["code"])
        if v:
            r.update(v)

    # ---- L4.6 日内反向因子（可选，需 TdxAiData）----
    # 实证：strength 反向 51.8% 胜率 / +0.309% / 盈亏比 1.34（345 交易日）
    if use_intraday and rows:
        try:
            codes_all = [r["code"] for r in rows]
            feat = intraday_features(codes_all, log=lambda m: log(f"  {m}"))
            if not feat.empty:
                feat = inverse_score(feat)
                # 当日截面分位（strength 越低 = 日内越弱 = 分越高）
                feat["s_pct"] = feat["strength"].rank(pct=True)
                fmap = {str(x["code"]): x for _, x in feat.iterrows()}
                for r in rows:
                    f = fmap.get(r["code"])
                    if f is None:
                        continue
                    st, icon = intraday_tag(float(f["strength"]), float(f["s_pct"]))
                    r["intraday_strength"] = round(float(f["strength"]), 2)
                    r["intraday_score"] = float(f["intraday_score"])
                    r["intraday_tag"] = st
                    r["intraday_icon"] = icon
                log(f"日内因子覆盖 {len(fmap)} 只")
        except Exception as e:
            if os.environ.get("AW_DEBUG"):
                print(f"[intraday] {type(e).__name__}: {e}")

    # ---- L5 市场闸门（择时）+ 截面分位准入 ----
    # 实测口径（400 只 × 400 交易日）：Q4 + 择时 → 1日胜率 51.0% / 均收益 +0.184% / 盈亏比 1.19
    mkt_hist = build_market_hist(hist_map)
    # 实盘盘中：当日涨跌是真实已知信息，strict=False
    # （回测须用 strict=True，见 VALIDATION.md）
    reg = market_regime(spot, mkt_hist, strict=False)
    fcfg = cfg.get("factors", {})
    w_cs = float(fcfg.get("cross_weight", 0.72))
    w_st = float(fcfg.get("struct_weight", 0.28))
    top_pct = float(fcfg.get("cs_top_pct", 0.75))

    cs_list = [float(r.get("cs_score", 0.0)) for r in rows]
    cut = float(np.nanquantile(cs_list, top_pct)) if cs_list else 0.0

    kept = []
    # ---- 两段式均线过滤（仅作用于截面優選组 hit_count==0）----
    # 参数全部从 .env 读取：
    #   MA_FILTER_ENABLED  两段式过滤开关
    #   MA_STRONG_MONTHS   强势月（默认 2,4,10）
    #   MA5_BAND / MA10_BAND  均线距离带宽（%）
    #   MIN_PRED_VOL       预期振幅上限（与推送层同一个 key，强势月分支用）
    # 缺失时回退 config.yaml，再缺失用内置默认。
    # 回测结论（800只×11年，修正版 pred_vol 口径）：
    #   强势月 MA5剔±2% → T+5 1.070%；叠加振幅门槛后 0.894%（收益降）
    #   其他月 MA5&MA10 双剔±2% → 生产当前口径 T+5 0.604%
    # 说明：振幅门槛在修正口径下对收益无增益（实测降收益），
    #       是否启用完全由 .env 的 MIN_PRED_VOL 决定（99 = 等效关闭）。
    ma_enabled = _env_bool("MA_FILTER_ENABLED", default=False)
    if ma_enabled:
        _n = cfg.get("ma_filter", {}) or {}
        try:
            _strong = {int(x) for x in _env("MA_STRONG_MONTHS").split(",") if x.strip()} \
                if _env("MA_STRONG_MONTHS") else {2, 4, 10}
        except Exception:
            _strong = {2, 4, 10}
        _m5 = float(_env("MA5_BAND") or _n.get("ma5_band", 2.0))
        _m10 = float(_env("MA10_BAND") or _n.get("ma10_band", 2.0))
        # 强势月振幅上限：与推送层共用 .env 的 MIN_PRED_VOL（未配置时 3.0，与推送层兜底一致）
        try:
            _pv = float(_env("MIN_PRED_VOL") or 3.0)
        except Exception:
            _pv = 3.0
        _month = datetime.now().month

    for r in rows:
        r["regime"] = reg["regime"]
        r["final"] = round(((r.get("cs_score", 0.0) * w_cs) + (r["score"] * w_st)) * reg["gate"], 3)
        # 截面分位准入；有形态共振的标的豁免此项（形态本身即稀有结构）
        if r.get("cs_score", 0.0) < cut and r.get("hit_count", 0) == 0:
            continue
        # 两段式均线过滤：只作用于截面優選组（hit_count==0）
        if ma_enabled and r.get("hit_count", 0) == 0:
            _p5 = r.get("ma5"); _p10 = r.get("ma10")
            if _p5 and _p10:
                p_ma5 = (r.get("price", 0) / _p5 - 1) * 100 if _p5 > 0 else 999
                p_ma10 = (r.get("price", 0) / _p10 - 1) * 100 if _p10 > 0 else 999
                if _month in _strong:                     # 强势月：MA5剔 + 振幅门槛
                    if -_m5 <= p_ma5 <= _m5:
                        continue
                    _v = r.get("pred_vol")
                    if _v is not None and float(_v) >= _pv:
                        continue
                else:                                     # 其他月：MA5&MA10 双剔
                    if -_m5 <= p_ma5 <= _m5 or -_m10 <= p_ma10 <= _m10:
                        continue
        kept.append(r)
    rows = kept
    stats["regime"] = reg
    stats["cs_cutoff"] = round(cut, 3)

    # ---- 财务标签（描述性，不参与排序）----
    try:
        _snap = load_snapshot()
        for r in rows:
            _f = _snap.get(r["code"])
            if _f:
                r["fin_score"] = round(float(_f.get("fin_score", 0)), 2)
                r["fin_tag"] = _f.get("tag", "")
                r["fin_factors"] = fin_tags(_f)
        if _snap:
            log(f"财务标签覆盖 {sum(1 for r in rows if r.get('fin_score') is not None)} 只")
    except Exception as e:
        if os.environ.get("AW_DEBUG"):
            print(f"[fin] {type(e).__name__}: {e}")

    rows.sort(key=lambda x: (-x["final"], -x["change_pct"]))
    max_sig = cfg.get("runtime", {}).get("max_signals", 200)
    if len(rows) > max_sig:
        rows = rows[:max_sig]
    log(
        f"L4/L5 截面门槛 {cut:.2f} + 市场 {reg['regime']}"
        f"(闸门 {reg['gate']}，准入 {reg.get('allow_entry', True)}) → {len(rows)} 条"
    )

    elapsed = time.time() - t0
    stats.update(
        {
            "universe": universe,
            "funnel": funnel_n,
            "checked": len(codes),
            "hits": len(rows),
            "elapsed": round(elapsed, 2),
        }
    )
    return {
        "error": None,
        "universe": universe,
        "funnel": funnel_n,
        "checked": len(codes),
        "hits": len(rows),
        "rows": rows,
        "stats": stats,
    }


# ==========================================================
# 策略分布统计（页面左侧卡片用）
# ==========================================================
def strategy_stats(rows: list[dict], cfg: dict) -> list[dict]:
    out = []
    counters: dict[str, int] = {}
    for r in rows:
        for sid in [r["strategy_id"]] + []:
            counters[sid] = counters.get(sid, 0) + 1
        # 全部命中也计数
        for nm in r.get("all_strategies", []):
            for st in cfg.get("strategies", []):
                if st["name"] == nm and st["id"] != r["strategy_id"]:
                    counters[st["id"]] = counters.get(st["id"], 0) + 1

    for st in sorted(cfg.get("strategies", []), key=lambda x: x.get("order", 99)):
        out.append(
            {
                "id": st["id"],
                "name": st["name"],
                "tag": st.get("tag", ""),
                "order": st.get("order", 99),
                "desc": st.get("desc", ""),
                "rule": st.get("rule", ""),
                "count": counters.get(st["id"], 0),
            }
        )
    return out
