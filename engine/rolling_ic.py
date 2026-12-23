"""滚动 IC 引擎（近 N 个交易日截面 Rank IC）

用途
----
页面上的「实测 IC / ICIR」是一次性回测得到的静态常量（写在 .env 里），
无法反映策略当下的有效性。本模块用**已归档的观察记录**（logs/observe_*.jsonl）
配合**本地行情缓存**（results/cache.db / 通达信 vipdoc）计算近 N 个交易日的
滚动截面 IC，用于回答「这个策略现在还有效吗」。

口径（与 backtest/calc_strategy_ic.py 保持一致，尽可能对齐）
------------------------------------------------------------
- 信号：当日归档记录里该策略命中的股票（信号=1），未命中但当日面板存在的股票=0；
  同时记录 `final`（关注度）作为连续信号备选。
- 标签：T+1 开盘买入 → T+1 收盘 的收益（严格无前视）。
       若 T+1 开盘价缺失（停牌等），用 T+1 收盘 / T 收盘 - 1 兜底并标记。
- 截面 IC：每个交易日内，信号与次日收益的 Spearman 秩相关。
- ICIR = 截面 IC 均值 / 截面 IC 标准差。
- 样本门槛：单日有效样本 ≥ MIN_DAY_N，有效交易日 ≥ MIN_DAYS 才输出。

注意
----
归档记录里只有「命中」的股票（不是全市场面板），所以无法直接得到
「未命中的其他股票」。为避免幸存者偏差，这里用**当日归档的全量记录**
（各策略命中的并集）作为当日面板；对某个具体策略而言，未出现在该
策略命中列表中的面板股票记为 0。这说明该 IC 是「当日候选池内」的
截面 IC，而非全市场 IC —— 口径与生产一致（生产只对候选池排序）。
"""
from __future__ import annotations

import glob
import json
import os
import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(BASE, "logs")
CACHE_DB = os.path.join(BASE, "results", "cache.db")
OUT = os.path.join(BASE, "results", "rolling_ic.json")

MIN_DAY_N = 20      # 单日有效样本下限
MIN_DAYS = 3        # 有效交易日下限（归档仅保留数日时先看趋势）
DEFAULT_WINDOW = 20  # 默认滚动窗口（交易日）


# ==========================================================
# 读归档记录
# ==========================================================
def load_archive(days: int | None = None) -> pd.DataFrame:
    """读 logs/observe_*.jsonl → DataFrame（date / code / strategy_id / final ...）"""
    files = sorted(glob.glob(os.path.join(LOGS, "observe_*.jsonl")))
    if not files:
        return pd.DataFrame()
    if days and len(files) > days:
        files = files[-days:]
    recs: list[dict] = []
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        recs.append(json.loads(line))
                    except Exception:
                        continue
        except Exception:
            continue
    if not recs:
        return pd.DataFrame()
    df = pd.DataFrame(recs)
    for c in ("date", "code", "strategy_id", "name", "strategy"):
        if c not in df.columns:
            df[c] = ""
    df["date"] = df["date"].astype(str).str[:10]
    df["code"] = df["code"].astype(str).str.zfill(6)
    for c in ("final", "score", "cs_score", "pred_vol", "change_pct", "price"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ==========================================================
# 读行情（次日收益）
# ==========================================================
def _load_px_vipdoc(codes: list[str], start: str, end: str) -> pd.DataFrame:
    """从通达信 vipdoc 取日线（最完整、最深）。"""
    try:
        from data.tdx_local import read_code
    except Exception:
        return pd.DataFrame()
    out = []
    for c in codes:
        try:
            h = read_code(c, "day")
        except Exception:
            continue
        if h is None or len(h) == 0:
            continue
        h = h.rename(columns={"dt": "date"})
        h["date"] = pd.to_datetime(h["date"]).dt.strftime("%Y-%m-%d")
        h = h[(h["date"] >= start) & (h["date"] <= end)]
        if h.empty:
            continue
        h = h.assign(code=str(c).zfill(6))
        out.append(h[["code", "date", "open", "high", "low", "close"]])
    if not out:
        return pd.DataFrame()
    px = pd.concat(out, ignore_index=True)
    for col in ("open", "close", "high", "low"):
        px[col] = pd.to_numeric(px[col], errors="coerce")
    return px.sort_values(["code", "date"]).reset_index(drop=True)


def _load_px_cache(codes: list[str], start: str, end: str) -> pd.DataFrame:
    """从 SQLite kline 取 [start, end] 区间的日线（date, code, open, close）"""
    if not codes:
        return pd.DataFrame()
    out: list[pd.DataFrame] = []
    try:
        conn = sqlite3.connect(CACHE_DB, timeout=10)
        chunk = 400
        for i in range(0, len(codes), chunk):
            part = codes[i:i + chunk]
            ph = ",".join("?" * len(part))
            q = (f"SELECT code, date, open, close, high, low FROM kline "
                 f"WHERE code IN ({ph}) AND date >= ? AND date <= ?")
            df = pd.read_sql_query(q, conn, params=part + [start, end])
            if not df.empty:
                out.append(df)
        conn.close()
    except Exception:
        return pd.DataFrame()
    if not out:
        return pd.DataFrame()
    px = pd.concat(out, ignore_index=True)
    for c in ("open", "close", "high", "low"):
        px[c] = pd.to_numeric(px[c], errors="coerce")
    px["date"] = px["date"].astype(str).str[:10]
    return px.sort_values(["code", "date"]).reset_index(drop=True)


def _load_px(codes: list[str], start: str, end: str) -> pd.DataFrame:
    """合并 vipdoc 与 SQLite 缓存，vipdoc 优先（覆盖更全）。"""
    vip = _load_px_vipdoc(codes, start, end)
    cache = _load_px_cache(codes, start, end)
    if vip.empty:
        return cache
    if cache.empty:
        return vip
    # vipdoc 为主，缺失的 (code, date) 用缓存补
    have = set(zip(vip["code"], vip["date"]))
    extra = cache[~cache.set_index(["code", "date"]).index.isin(have)]
    if extra.empty:
        return vip
    return pd.concat([vip, extra], ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)


def _next_day_returns(px: pd.DataFrame) -> pd.DataFrame:
    """按 code 计算 T+1 开盘买入 → T+1 收盘 的收益（无前视）。

    返回列：code, date(信号日 T), ret1, ret1_mode
      - 正常：ret1 = T+1 close / T+1 open - 1，mode='open'
      - 兜底：T+1 open 缺失 → ret1 = T+1 close / T close - 1，mode='close'
      - T+1 不存在（停牌/退市/最后一日）→ ret1 = NaN
    """
    if px.empty:
        return pd.DataFrame(columns=["code", "date", "ret1", "ret1_mode"])
    d = px.sort_values(["code", "date"]).copy()
    g = d.groupby("code", sort=False)
    # 下一交易日（按各自序列的下一行）
    d["n_date"] = g["date"].shift(-1)
    d["n_open"] = g["open"].shift(-1)
    d["n_close"] = g["close"].shift(-1)
    d["t_close"] = d["close"]

    ret_open = d["n_close"] / d["n_open"] - 1
    ret_close = d["n_close"] / d["t_close"] - 1

    ok_open = np.isfinite(d["n_open"].to_numpy(dtype=float)) & (d["n_open"] > 0)
    d["ret1"] = np.where(ok_open, ret_open.to_numpy(), ret_close.to_numpy())
    d["ret1_mode"] = np.where(ok_open, "open", "close")
    d.loc[~np.isfinite(d["n_close"].to_numpy(dtype=float)), "ret1"] = np.nan
    return d[["code", "date", "ret1", "ret1_mode"]]


# ==========================================================
# 计算滚动 IC
# ==========================================================
def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return np.nan
    ra = pd.Series(a).rank().to_numpy(dtype=float)
    rb = pd.Series(b).rank().to_numpy(dtype=float)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def compute(window: int = DEFAULT_WINDOW, archive_days: int | None = None) -> dict:
    """计算近 window 个交易日的滚动 IC / ICIR。

    返回:
      {
        "asof": "2026-12-23",
        "window": 20,
        "n_days": 12,
        "start": "...", "end": "...",
        "ic": {
            "ma_squeeze": {"ic": +0.02, "icir": +0.3, "ic_win": 55.0,
                            "n_days": 12, "hits": 88},
            ...
        },
        "panel_days": [...],  # 每日 IC 明细（可选，用于 sparkline）
      }
    """
    df = load_archive(archive_days)
    if df.empty:
        return {"error": "无归档记录", "ic": {}}

    dates = sorted(df["date"].unique())
    if not dates:
        return {"error": "归档记录无日期", "ic": {}}

    # 需要 T+1 数据 → 取到 end 之后 10 个自然日
    end_d = dates[-1]
    end_plus = (datetime.strptime(end_d, "%Y-%m-%d") + timedelta(days=10)).strftime("%Y-%m-%d")
    start_d = (datetime.strptime(dates[0], "%Y-%m-%d") - timedelta(days=5)).strftime("%Y-%m-%d")

    codes = sorted(df["code"].unique().tolist())
    px = _load_px(codes, start_d, end_plus)
    if px.empty:
        return {"error": "无行情缓存", "ic": {}}
    rets = _next_day_returns(px)

    df = df.merge(rets, on=["code", "date"], how="left")
    df = df[np.isfinite(df["ret1"].to_numpy(dtype=float))]
    if df.empty:
        return {"error": "无可用次日收益", "ic": {}}

    # 逐日：构造当日面板（全归档并集），每个策略的信号 0/1
    panel_days = []
    daily: dict[str, list[tuple[str, float, int]]] = {}
    for d, g in df.groupby("date"):
        if len(g) < MIN_DAY_N:
            continue
        sids = g["strategy_id"].dropna().unique().tolist()
        for sid in sids:
            if not sid:
                continue
            hit = set(g.loc[g["strategy_id"] == sid, "code"])
            sig = g["code"].isin(hit).to_numpy(dtype=float)
            ret = g["ret1"].to_numpy(dtype=float)
            m = np.isfinite(sig) & np.isfinite(ret)
            if m.sum() < MIN_DAY_N:
                continue
            if np.nanstd(sig[m]) == 0:      # 当天信号无区分度
                continue
            ic = _spearman(sig[m], ret[m])
            if np.isfinite(ic):
                daily.setdefault(sid, []).append((d, ic, int(hit.__len__())))
                panel_days.append({"date": d, "strategy_id": sid, "ic": round(ic, 4),
                                   "n": int(m.sum()), "hits": int(hit.__len__())})

    # 只保留最近 window 个交易日
    out_ic: dict[str, dict] = {}
    all_dates = sorted({p["date"] for p in panel_days})
    keep = set(all_dates[-window:]) if len(all_dates) > window else set(all_dates)

    for sid, arr in daily.items():
        arr = [t for t in arr if t[0] in keep]
        if len(arr) < MIN_DAYS:
            continue
        ics = np.array([t[1] for t in arr], dtype=float)
        mean = float(ics.mean())
        std = float(ics.std(ddof=1))
        out_ic[sid] = {
            "ic": round(mean, 4),
            "icir": round(mean / std, 4) if std > 0 else None,
            "ic_win": round(float((ics > 0).mean() * 100), 1),
            "n_days": int(len(ics)),
            "hits": int(sum(t[2] for t in arr)),
            "start": arr[0][0],
            "end": arr[-1][0],
        }

    panel_days = [p for p in panel_days if p["date"] in keep]
    return {
        "asof": dates[-1],
        "window": int(window),
        "n_days": len(keep),
        "start": min(keep) if keep else None,
        "end": max(keep) if keep else None,
        "ic": out_ic,
        "panel_days": sorted(panel_days, key=lambda x: (x["date"], x["strategy_id"])),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def save(res: dict, path: str = OUT) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="计算近 N 日滚动 IC")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--archive-days", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)

    res = compute(window=args.window, archive_days=args.archive_days)
    save(res, args.out)
    if res.get("error"):
        print("错误:", res["error"])
        return
    print(f"asof={res['asof']}  window={res['window']}  n_days={res['n_days']}  "
          f"区间 {res['start']} ~ {res['end']}")
    print(f"{'策略':<18}{'IC':>10}{'ICIR':>10}{'胜率%':>9}{'天数':>6}{'命中':>8}")
    for sid, v in sorted(res["ic"].items(), key=lambda kv: -(kv[1]["ic"] or 0)):
        ic = f"{v['ic']:+.4f}" if v["ic"] is not None else "-"
        ir = f"{v['icir']:+.4f}" if v["icir"] is not None else "-"
        print(f"{sid:<18}{ic:>10}{ir:>10}{v['ic_win']:>9}{v['n_days']:>6}{v['hits']:>8}")


if __name__ == "__main__":
    main()
