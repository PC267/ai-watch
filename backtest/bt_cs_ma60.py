#!/usr/bin/env python3
"""截面優選 · 均线距离(p_ma60)阈值扫描（11 年样本，Rank IC + 分层收益）

目的：回答「截面優選增加『均线距离』判断时，阈值取多少合适？」
  - 截面優選目前只按 cs_score 截面排序取 top 20%，
    hit=0（无形态共振）的票。
  - 现在要在「截面優選命中」基础上再叠加 p_ma60（现价离 MA60 的百分比）
    过滤：p_ma60 越大 → 越远离 60 日线（涨幅过度）→ 历史 IC 为负，应剔除。

方法（严格无前视）：
  1) 从 vipdoc 全量历史（约 11 年）逐只算因子（atr/rsi/p_ma60/ma60_slope/vol_ratio/ret20）
  2) 逐日做截面：
       - 计算 cs_score（六因子加权 rank，同 cross_section_score）
       - 截面優選 = hit=0（无形态共振）且 cs_score 在该日 top 20%
  3) 对「截面優選池」再按不同 p_ma60 上限（-3~10%）过滤
  4) 每个阈值组算：
       - Rank IC（截面内 cs_score 与 T+1/T+5 收益的 spearman 相关）
       - 下期平均收益（T+1、T+5）
       - 信号数与覆盖率
  5) 对比输出，选 IC 与收益最优的阈值

数据源：/vol1/1000/docker/TDX-Data/vipdoc（本地 .day 全量）
用法：python backtest/bt_cs_ma60.py --workers 16 --max-stocks 1500
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)

from data.tdx_local import all_codes, read_code  # noqa: E402
from engine.factors import add_indicators  # noqa: E402
from engine.strategies import run_strategies  # noqa: E402

import yaml  # noqa: E402

START_IDX = 120      # 留足指标计算
CS_TOP_PCT = 0.80    # 截面優選取 top 20%
P_MA60_GRID = [-3.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 100.0]  # 阈值上界(%)


def _load_strategies() -> list[dict]:
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("strategies", [])


_STRATEGIES = _load_strategies()


def is_stock(code: str) -> bool:
    c = str(code).zfill(6)
    return c[:2] in ("60", "00", "30")


def sim_one(code: str, start_date: pd.Timestamp | None = None, skip_strat: bool = False):
    """单只股票回放：逐日算因子与形态命中，产出 (date, code, 因子, hit)"""
    try:
        h = read_code(code, "day")
    except Exception:
        return []
    if h is None or len(h) < START_IDX + 50:
        return []
    h = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    if start_date is not None:
        h = h[h["date"] >= start_date].reset_index(drop=True)
        if len(h) < START_IDX + 5:
            return []
    try:
        ind = add_indicators(h)
    except Exception:
        return []
    if ind is None or len(ind) < START_IDX + 2:
        return []
    closes = h["close"].to_numpy(dtype=float)
    dates = h["date"].to_numpy()
    n = len(h)

    recs = []
    for i in range(START_IDX, n - 1):   # 留出次日算 T+1 收益
        # 只取固定窗口（最近 130 根）传给策略：策略最长只看 ma120，窗口外历史无关。
        # 全量 iloc[:i+1] 是 O(i) 每次，整段 O(n²)；固定窗口降到 O(n·130)，快一个量级。
        j0 = max(0, i - 129)
        sub = ind.iloc[j0: i + 1]
        sub.attrs.pop("_aw_cols", None)
        last = ind.iloc[i]
        pc = float(closes[i])
        row = {"code": code, "price": pc, "change_pct": 0.0,
               "high": float(last.get("high") or pc),
               "low": float(last.get("low") or pc)}
        if skip_strat:
            hits = []
        else:
            try:
                hits = run_strategies(row, sub, _STRATEGIES)
            except Exception:
                hits = []
        ma60 = last.get("ma60")
        try:
            ma60 = float(ma60)
        except Exception:
            ma60 = np.nan
        recs.append({
            "date": dates[i], "code": code, "hit": 1 if hits else 0,
            "atr_pct": last.get("atr_pct"),
            "rsi14": last.get("rsi14"),
            "p_ma60": (pc / ma60 - 1) * 100 if ma60 and ma60 > 0 else np.nan,
            "ma60_slope": last.get("ma60_slope"),
            "vol_ratio": last.get("vol_ratio"),
            "ret20": last.get("ret20"),
            "ret1": (closes[i + 1] / pc - 1) * 100 if i + 1 < n else np.nan,
            "ret5": (closes[min(i + 5, n - 1)] / pc - 1) * 100 if i + 5 < n else np.nan,
        })
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-stocks", type=int, default=0, help="0=全部")
    ap.add_argument("--start", type=str, default="", help="起始日期 YYYY-MM-DD")
    ap.add_argument("--skip-strategies", action="store_true",
                    help="跳过形态命中检测（不区分 hit=0/1，快 10~20 倍）。"
                         "默认 False 需跑 run_strategies，极慢。")
    args = ap.parse_args()

    codes = [c for c in all_codes("day", stocks_only=True) if is_stock(c)]
    if args.max_stocks:
        codes = codes[: args.max_stocks]
    print(f"股票池 {len(codes)} 只，并发 {args.workers}，区间 {args.start or '全历史'}")

    t0 = time.time()
    recs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        done = 0
        for part in ex.map(sim_one, codes):
            recs.extend(part)
            done += 1
            if done % 20 == 0:
                print(f"  回放 {done}/{len(codes)} 只 · {len(recs)} 条 · {time.time()-t0:.0f}s")
    df = pd.DataFrame(recs)
    df["date"] = pd.to_datetime(df["date"])
    if args.start:
        df = df[df["date"] >= pd.Timestamp(args.start)].reset_index(drop=True)
    print(f"回放完成：{len(df)} 条 · {len(df['date'].unique())} 个交易日 · {time.time()-t0:.0f}s")

    # ---- 逐日截面：算 cs_score，取 top 20%（截面優選池）----
    print("截面打分 ...")
    FACTOR_WEIGHT = {  # 与 cross_sec.FACTOR_SPEC 权重一致（注意 p_ma60 本身就是负向）
        "atr_pct": 0.30, "rsi14": 0.18, "p_ma60": 0.20,
        "ma60_slope": 0.12, "vol_ratio": 0.12, "ret20": 0.08,
    }
    NEG = ("atr_pct", "rsi14", "p_ma60", "vol_ratio", "ret20")
    # 逐日截面：用 groupby transform 求每日百分位 rank，再加权合成（向量化，快于 for 循环）
    grp = df.groupby("date")
    total = pd.Series(0.0, index=df.index)
    for col, w in FACTOR_WEIGHT.items():
        v = pd.to_numeric(df[col], errors="coerce")
        r = v.groupby(df["date"]).rank(pct=True, na_option="keep")
        r = r.fillna(0.5)
        if col in NEG:
            r = 1.0 - r
        total = total + r * w
    df["cs_score"] = total * 5.0

    df["cs_cut"] = df.groupby("date")["cs_score"].transform(
        lambda s: np.nanquantile(s, CS_TOP_PCT))
    cs_pool = df[(df["hit"] == 0) & (df["cs_score"] >= df["cs_cut"])].copy()
    print(f"截面優選池（hit=0 & cs top20%）：{len(cs_pool)} 条")

    # ---- 各 p_ma60 阈值组评估 ----
    print("\n" + "=" * 100)
    print(f"{'p_ma60 上限':<14}{'信号数':>8}{'占池比':>7}{'RankIC_1d':>10}"
          f"{'RankIC_5d':>10}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
    print("-" * 100)

    # 整体池作为基准
    def ic_rank(sub, col="ret1"):
        s = sub[[ "cs_score", col]].dropna()
        if len(s) < 30:
            return float("nan")
        return s["cs_score"].corr(s[col], method="spearman")

    rows_out = []
    # 先按无阈值（全池）打底
    for upper in P_MA60_GRID:
        sub = cs_pool[cs_pool["p_ma60"] <= upper]
        if len(sub) == 0:
            continue
        r1 = sub["ret1"].mean()
        r5 = sub["ret5"].mean()
        w5 = (sub["ret5"] > 0).mean() * 100
        ic1 = ic_rank(sub, "ret1")
        ic5 = ic_rank(sub, "ret5")
        label = "全部" if upper == 100.0 else f"≤{upper:g}"
        print(f"{label:<14}{len(sub):>8}{len(sub)/len(cs_pool)*100:>6.1f}%"
              f"{ic1:>10.4f}{ic5:>10.4f}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")
        rows_out.append({"upper": upper, "label": label, "n": len(sub),
                         "ratio": len(sub)/len(cs_pool), "ic1": ic1, "ic5": ic5,
                         "r1": r1, "r5": r5, "w5": w5})

    # ---- 附加：p_ma60 分层（正/负/中性）观察单调性 ----
    print("\n" + "=" * 100)
    print("p_ma60 分层收益（验证「越远离60日线越弱」假设）：")
    print(f"{'p_ma60 区间':<22}{'信号数':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
    print("-" * 100)
    bins = [(-999, -5), (-5, -2), (-2, 0), (0, 2), (2, 5), (5, 10), (10, 999)]
    for lo, hi in bins:
        sub = cs_pool[(cs_pool["p_ma60"] > lo) & (cs_pool["p_ma60"] <= hi)]
        if len(sub) < 30:
            continue
        r1 = sub["ret1"].mean(); r5 = sub["ret5"].mean(); w5 = (sub["ret5"] > 0).mean() * 100
        print(f"{f'{lo} ~ {hi}':<22}{len(sub):>8}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

    # ---- 摘要 ----
    print("\n" + "=" * 100)
    print("结论：")
    best = max(rows_out, key=lambda x: x["r5"]) if rows_out else None
    if best:
        print(f"  T+5 均收益最优: p_ma60 ≤ {best['upper']} → T+5均收 {best['r5']:.3f}%")
    # 找 r5>0 且 n 尽量大、p_ma60 尽量小的均衡点
    print("  说明：p_ma60 上界越小（剔除涨幅过大的票），下期期望收益通常越高，")
    print("        但信号会变少。需在「收益」与「样本量」之间权衡。")


if __name__ == "__main__":
    main()
