"""中长期观察引擎（固化版）

定位：财务 + 技术 · 月线级反向买弱观察层
实证：60日持有，反向Q2/Q3 均收益 +1.7% / 盈亏比 1.5（见 LT_FIN_TECH.md）

逻辑：
  1. 本地日线 → 周线技术因子（26周动量 / 52周位置 / 回撤）
  2. 财务因子（营收增速等，截面快照）
  3. 反向打分：低动量 + 低位置 + 高成长
  4. 输出观察名单（CSV + 页面）

用法:
  python -m engine.lt_observation --refresh-fin    # 刷新财务快照
  python -m engine.lt_observation --csv            # 输出季度选股清单
  python -m engine.lt_observation --list 20        # 打印前N
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

FIN_SNAP = os.path.join(BASE, "results", "fin_snapshot.json")
LT_CSV = os.path.join(BASE, "results", "lt_quarterly.csv")

# 财务字段（akshare 同花顺字段名）
FIN_MAP = {
    "FN183": "营业总收入增长率",
    "FN184": "归属母公司净利润增长率",
    "FN197": "净资产收益率(ROE)",
    "FN202": "毛利率",
    "FN199": "销售净利率",
    "FN210": "资产负债率",
    "FN134": "净利润",
}
FIN_COLS = list(FIN_MAP.keys()) + ["fin_score", "growth"]


def is_stock(c: str) -> bool:
    c = str(c).zfill(6)
    return c.startswith(("600", "601", "603", "605", "000", "001", "002", "003",
                         "300", "301", "688"))


def refresh_financial(top: int | None = None, log=print) -> int:
    """用 akshare 刷新财务快照（截面，最新报告期）"""
    from data.tdx_local import list_codes
    from ak_fin import fetch_financial_ak
    from financial_factors import compute_fin_factors

    allc = [c for c in (list_codes("sh", "day") + list_codes("sz", "day")) if is_stock(c)]
    if top:
        step = max(1, len(allc) // top)
        codes = allc[::step][:top]
    else:
        codes = allc
    log(f"刷新财务：{len(codes)} 只 ...")
    fin = fetch_financial_ak(codes, log=log)
    if fin.empty:
        log("财务拉取失败")
        return 0
    if "FN134" in fin.columns:
        fin["FN206"] = fin["FN134"]
    fin = compute_fin_factors(fin)
    latest = fin.sort_values("tag_time").groupby("code").tail(1)
    snap = {}
    for _, row in latest.iterrows():
        code = str(row["code"]).zfill(6)
        rec = {"tag": str(row["tag_time"].date()) if pd.notna(row["tag_time"]) else ""}
        for k in FIN_COLS:
            v = row.get(k)
            rec[k] = round(float(v), 3) if pd.notna(v) else None
        snap[code] = rec
    os.makedirs(os.path.dirname(FIN_SNAP), exist_ok=True)
    with open(FIN_SNAP, "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=2)
    log(f"财务快照已刷新：{len(snap)} 只")
    return len(snap)


def load_fin_snap() -> dict:
    try:
        with open(FIN_SNAP, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def weekly_tech(code: str) -> dict | None:
    """周线技术因子：位置/26周动量/回撤"""
    from data.tdx_local import read_code
    try:
        h = read_code(code, "day")
        if h.empty or len(h) < 200:
            return None
        h = h.sort_values("dt").reset_index(drop=True)
        hi = h["high"].to_numpy(float)
        lo = h["low"].to_numpy(float)
        c = h["close"].to_numpy(float)
        df = pd.DataFrame({"dt": h["dt"], "high": hi, "low": lo, "close": c})
        dfw = df.set_index("dt").resample("W-FRI").agg(
            {"high": "max", "low": "min", "close": "last"}).dropna()
        wc = dfw["close"].to_numpy(float)
        wh = dfw["high"].to_numpy(float)
        wl = dfw["low"].to_numpy(float)
        if len(wc) < 27:
            return None
        cur = wc[-1]
        h52 = wh[-52:].max()
        l52 = wl[-52:].min()
        pos = (cur - l52) / (h52 - l52) if h52 > l52 else 0.5
        mom26 = (cur / wc[-26] - 1) * 100 if wc[-26] > 0 else 0
        dd = (cur / h52 - 1) * 100 if h52 > 0 else 0
        return {"code": code, "pos": pos, "mom26": mom26, "dd": dd}
    except Exception:
        return None


_CACHE = {"key": None, "data": None}


def build_observation(top_n: int = 20, log=print, force: bool = False) -> list[dict]:
    """构建中长期观察名单（带当日缓存，避免页面反复重算 707 只）

    选股：低26周动量 + 低52周位置 + 高财务成长
    """
    from data.tdx_local import list_codes
    snap = load_fin_snap()
    if not snap:
        log("财务快照为空，先运行 --refresh-fin")
        return []

    # 缓存键：财务快照修改时间（财务变更才重算）
    import os as _os
    try:
        _mtime = _os.path.getmtime(FIN_SNAP)
    except Exception:
        _mtime = 0
    _key = f"{_mtime}|{top_n}"
    if not force and _CACHE["key"] == _key and _CACHE["data"] is not None:
        return _CACHE["data"]

    allc = [c for c in (list_codes("sh", "day") + list_codes("sz", "day"))
            if is_stock(c) and c in snap]
    log(f"候选（有财务）{len(allc)} 只，计算周线技术 ...")

    rows = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for r in ex.map(weekly_tech, allc):
            if r:
                rows.append(r)
    tdf = pd.DataFrame(rows)
    if tdf.empty:
        return []
    log(f"技术面 {len(tdf)} 只")

    # 合并财务
    tdf["growth"] = tdf["code"].map(lambda c: snap.get(c, {}).get("FN183"))
    tdf["fin_score"] = tdf["code"].map(lambda c: snap.get(c, {}).get("fin_score", 2.5))
    tdf["tag"] = tdf["code"].map(lambda c: snap.get(c, {}).get("tag", ""))
    tdf = tdf.dropna(subset=["growth"])

    for c in ["mom26", "pos", "dd", "growth", "fin_score"]:
        tdf["r_" + c] = tdf[c].rank(pct=True)
    # 反向买弱 + 成长：低动量 + 低位置 + 高成长
    tdf["lt_score"] = (
        (1 - tdf["r_mom26"]) * 0.30 +
        (1 - tdf["r_pos"]) * 0.25 +
        tdf["r_growth"] * 0.45
    )
    tdf = tdf.sort_values("lt_score", ascending=False).reset_index(drop=True)
    out = tdf.head(top_n)[["code", "pos", "mom26", "dd", "growth", "fin_score",
                           "tag", "lt_score"]].to_dict("records")
    _CACHE["key"] = _key
    _CACHE["data"] = out
    return out


def write_csv(top_n: int = 50, log=print) -> str:
    """输出季度选股清单 CSV"""
    out = build_observation(top_n, log)
    if not out:
        return ""
    df = pd.DataFrame(out)
    df["code"] = df["code"].astype(str).str.zfill(6)   # 先补零
    df.columns = ["代码", "位置", "26周动量%", "回撤%", "营收增速%", "财务分", "报告期", "观察分"]
    os.makedirs(os.path.dirname(LT_CSV), exist_ok=True)
    df.to_csv(LT_CSV, index=False, encoding="utf-8-sig")
    log(f"已输出 {LT_CSV}（{len(df)} 只）")
    return LT_CSV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-fin", action="store_true", help="刷新财务快照")
    ap.add_argument("--csv", action="store_true", help="输出季度选股清单")
    ap.add_argument("--list", type=int, default=0, help="打印前N")
    ap.add_argument("--top", type=int, default=300, help="财务刷新样本上限")
    a = ap.parse_args()

    if a.refresh_fin:
        refresh_financial(a.top)
    if a.csv or a.list:
        out = build_observation(a.list or 50)
        if a.list:
            for r in out:
                print("%-6s pos=%.2f mom=%.1f dd=%.1f gr=%.1f fin=%.2f lt=%.3f"
                      % (r["code"], r["pos"], r["mom26"], r["dd"],
                         r["growth"], r["fin_score"], r["lt_score"]))
        if a.csv:
            write_csv(50)


if __name__ == "__main__":
    main()
