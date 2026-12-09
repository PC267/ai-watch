"""回测「0/1/0 模式」的置信度（六策略无形态命中、仅靠截面因子优选被选入）。

生产口径回顾（engine/screener.py）：
  - hits 为空（六策略全不命中）→ strategy="截面优选", shape="0/1/0"
  - 最终入池条件：cs_score >= 当日截面 80% 分位门槛（cs_top_pct=0.80）
                   或 hit_count>0（有形态豁免）

本脚本回答：**「0/1/0 纯截面优选」这组标的，T+1 开盘买入后持有 1/3/5 日，
相比「有形态命中」组 和 「全池等权基准」，胜率/收益/盈亏比/超额 谁更好？**

数据源：本地通达信 vipdoc（/vol1/1000/docker/TDX-Data/vipdoc）

用法：
  python bt_zero_pattern.py --sample 300 --days 800
  python bt_zero_pattern.py --sample 500 --days 1500 --workers 24
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

from data.tdx_local import read_codes  # noqa: E402
from engine.factors import add_indicators  # noqa: E402
from engine.strategies import run_strategies  # noqa: E402
from engine.cross_sec import cross_section_score  # noqa: E402

HOLD_DAYS = (1, 3, 5)
CS_TOP_PCT = 0.80          # 与 config factors.cs_top_pct 一致
START_IDX = 120            # 需要足够历史算 MA60/MA120


def load_cfg() -> dict:
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()


# ==========================================================
# 单股：逐日回放，产出每日一行（hit + 截面因子原值 + 前向收益）
# ==========================================================
def sim_one(args: tuple) -> list[dict]:
    code, hist, strategies, days = args
    if hist is None or len(hist) < START_IDX + max(HOLD_DAYS) + 5:
        return []
    hist = hist.rename(columns={"dt": "date"})
    hist = hist.sort_values("date").reset_index(drop=True)
    # 只回放最近 days 根
    if days and len(hist) > days:
        # 保留裁切点前的窗口用于指标预热
        hist = hist.tail(days).reset_index(drop=True)

    ind = add_indicators(hist)                 # 一次性算完整指标
    opens = hist["open"].to_numpy(dtype=float)
    closes = hist["close"].to_numpy(dtype=float)
    n = len(hist)

    recs: list[dict] = []
    for i in range(START_IDX, n - max(HOLD_DAYS) - 1):
        sub = ind.iloc[: i + 1]
        sub.attrs.pop("_aw_cols", None)        # 切片后失效，强制重算
        last = ind.iloc[i]
        price_c = float(closes[i])
        row = {
            "code": code, "name": "",
            "price": price_c,
            "change_pct": float(sub["pct"].iloc[-1]) if "pct" in sub.columns else 0.0,
            "turnover": 0.0,
            "high": float(last.get("high") or price_c),
            "low": float(last.get("low") or price_c),
        }
        try:
            hits = run_strategies(row, sub, strategies)
        except Exception:
            hits = []

        ma60 = last.get("ma60")
        try:
            ma60 = float(ma60)
        except Exception:
            ma60 = np.nan

        buy = float(opens[i + 1])                                       # T+1 开盘买入
        rec = {
            "date": hist["date"].iloc[i],
            "code": code,
            "hit": 1 if hits else 0,
            "sid": hits[0]["id"] if hits else "",
            "strat": hits[0]["name"] if hits else "截面优选",
            "atr_pct": float(last.get("atr_pct") if pd.notna(last.get("atr_pct")) else np.nan),
            "rsi14": float(last.get("rsi14") if pd.notna(last.get("rsi14")) else np.nan),
            "p_ma60": (price_c / ma60 - 1) * 100 if ma60 and ma60 > 0 else np.nan,
            "ma60_slope": float(last.get("ma60_slope") if pd.notna(last.get("ma60_slope")) else np.nan),
            "vol_ratio": float(last.get("vol_ratio") if pd.notna(last.get("vol_ratio")) else np.nan),
            "ret20": float(last.get("ret20") if pd.notna(last.get("ret20")) else np.nan),
        }
        if buy <= 0:
            continue
        for hd in HOLD_DAYS:
            sell = float(closes[i + 1 + hd]) if i + 1 + hd < n else np.nan
            rec[f"ret{hd}"] = (sell / buy - 1) * 100 if sell > 0 else np.nan
        recs.append(rec)
    return recs


# ==========================================================
# 统计：胜率 / 均收益 / 中位 / 盈亏比 / 超额
# ==========================================================
def stats_block(g: pd.DataFrame, mkt: pd.DataFrame) -> dict:
    out = {"n": int(len(g))}
    if g.empty:
        return out
    g = g.merge(mkt, on="date", how="left")
    for hd in HOLD_DAYS:
        r = g[f"ret{hd}"].dropna()
        if len(r) == 0:
            continue
        out[f"win{hd}"] = round(float((r > 0).mean() * 100), 2)
        out[f"avg{hd}"] = round(float(r.mean()), 3)
        out[f"med{hd}"] = round(float(r.median()), 3)
        gains, losses = r[r > 0], r[r < 0]
        out[f"pf{hd}"] = (round(float(gains.mean() / abs(losses.mean())), 3)
                           if len(gains) and len(losses) else None)
        # 超额：相对同日市场等权 hd 日收益（mkt_ret 为日百分比）
        ex = (r - g["mkt_ret"].fillna(0) * hd).dropna()
        out[f"ex{hd}"] = round(float(ex.mean()), 3)
        out[f"exwin{hd}"] = round(float((ex > 0).mean() * 100), 2)
    return out


def fmt(name: str, s: dict) -> str:
    if not s.get("n"):
        return f"{name:<22} 样本 0"
    r = [f"{name:<22} n={s['n']:>6}"]
    for hd in HOLD_DAYS:
        if f"win{hd}" in s:
            r.append(
                f"{hd}日: 胜{s[f'win{hd}']:>5.1f}% 均{s[f'avg{hd}']:>+6.3f}% "
                f"比{s.get('pf'+str(hd)) if s.get('pf'+str(hd)) else '-':>5} 超{s[f'ex{hd}']:>+6.3f}%"
            )
    return "\n  ".join(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300, help="回测股票数")
    ap.add_argument("--days", type=int, default=800, help="每只回放的最近交易日数")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    # ---- 选样本：从 vipdoc 列代码，均匀取样 ----
    from data.tdx_local import list_codes
    allc = list_codes("sh", "day") + list_codes("sz", "day")
    # 只保留主板/创业板常规股票（6/0/3 开头，排除指数/基金）
    allc = [c for c in allc if c[:2] in ("60", "00", "30")]
    allc = sorted(set(allc))
    step = max(1, len(allc) // args.sample)
    codes = allc[::step][: args.sample]
    print(f"vipdoc 可用 {len(allc)} 只，取样 {len(codes)} 只，每只最近 {args.days} 交易日")

    print("读取 vipdoc 日线 ...")
    hist_map = read_codes(codes, "day")
    print(f"日线就绪 {len(hist_map)} 只，耗时 {time.time()-t0:.1f}s")

    strategies = CFG.get("strategies", [])
    jobs = [(c, h, strategies, args.days) for c, h in hist_map.items()]

    all_recs: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        done = 0
        for part in ex.map(sim_one, jobs):
            all_recs.extend(part)
            done += 1
            if done % 50 == 0:
                print(f"  已回放 {done}/{len(jobs)} 只，累计样本 {len(all_recs)}")
    df = pd.DataFrame(all_recs)
    if df.empty:
        print("无样本")
        return
    df["date"] = pd.to_datetime(df["date"])
    print(f"总样本 {len(df)} 条，回放耗时 {time.time()-t0:.1f}s")

    # ---- 市场等权日收益序列（用于超额）----
    frames = []
    for h in hist_map.values():
        h = h.rename(columns={"dt": "date"}).sort_values("date")
        frames.append(pd.Series(h["close"].pct_change().to_numpy() * 100,
                                index=pd.to_datetime(h["date"])))
    mkt = pd.DataFrame({"mkt_ret": pd.concat(frames, axis=1).mean(axis=1)})
    mkt = mkt.reset_index().rename(columns={"index": "date"})
    mkt["date"] = pd.to_datetime(mkt["date"])

    # ---- 每日截面打分 ----
    print("计算截面因子分 ...")
    df["cs_score"] = np.nan
    for d, g in df.groupby("date"):
        panel = g[["code", "atr_pct", "rsi14", "p_ma60", "ma60_slope", "vol_ratio", "ret20"]].copy()
        cs = cross_section_score(panel)
        m = dict(zip(cs["code"], cs["cs_score"]))
        df.loc[g.index, "cs_score"] = g["code"].map(m)

    # ---- 分组 ----
    # A: 0/1/0 纯截面优选 = hit==0 且 cs_score >= 当日 80% 分位门槛
    # B: 有形态命中 = hit==1
    # C: 全池 = 全部
    df["cs_cut"] = df.groupby("date")["cs_score"].transform(lambda s: np.nanquantile(s, CS_TOP_PCT))
    A = df[(df["hit"] == 0) & (df["cs_score"] >= df["cs_cut"])].copy()   # 0/1/0
    B = df[df["hit"] == 1].copy()                                        # 形态命中
    C = df.copy()                                                         # 全池

    print("\n" + "=" * 100)
    print("回测结论 · 「0/1/0 纯截面优选」 vs 「形态命中」 vs 「全池基准」")
    print("口径：T 日收盘出信号 → T+1 开盘买入 → 持有 N 日收盘卖出（不含成本）")
    print("=" * 100)

    sa, sb, sc = stats_block(A, mkt), stats_block(B, mkt), stats_block(C, mkt)
    print("\n【A. 0/1/0 纯截面优选】(hit=0 且 cs_score≥当日80分位)")
    print("  " + fmt("0/1/0 组", sa))
    print("\n【B. 形态命中组】(任一形态策略命中)")
    print("  " + fmt("形态命中", sb))
    print("\n【C. 全池基准】(样本内所有票所有日)")
    print("  " + fmt("全池", sc))

    # ---- 关键对比表 ----
    print("\n" + "-" * 100)
    print(f"{'组别':<16}{'样本':>8}{'1日胜率':>9}{'1日均收':>10}{'1日盈亏比':>11}"
          f"{'1日超额':>10}{'3日均收':>10}{'5日均收':>10}{'5日超额':>10}")
    print("-" * 100)
    for nm, s in (("0/1/0 纯截面", sa), ("形态命中", sb), ("全池", sc)):
        if not s.get("n"):
            print(f"{nm:<16}{0:>8}")
            continue
        pf1 = s.get("pf1")
        print(f"{nm:<16}{s['n']:>8}{s.get('win1',0):>8.1f}%{s.get('avg1',0):>+9.3f}%"
              f"{(pf1 if pf1 else 0):>10.2f}{s.get('ex1',0):>+9.3f}%"
              f"{s.get('avg3',0):>+9.3f}%{s.get('avg5',0):>+9.3f}%{s.get('ex5',0):>+9.3f}%")

    # ---- 统计显著性：0/1/0 组 1 日收益 t 检验 ----
    print("\n" + "-" * 100)
    print("【置信度检验】0/1/0 组 vs 全池（1日收益 t 检验）")
    a1 = A.merge(mkt, on="date", how="left")
    r0 = (a1["ret1"] - a1["mkt_ret"] * 1).dropna()
    r0 = r0[np.isfinite(r0)]
    if len(r0) > 30:
        mu = r0.mean()
        sd = r0.std(ddof=1)
        t = mu / (sd / np.sqrt(len(r0)))
        print(f"  样本 n={len(r0)}, 超额均值={mu:+.4f}%, 标准差={sd:.4f}%")
        print(f"  t 值={t:.2f}  {'✅ 显著(>1.96)' if abs(t) > 1.96 else '❌ 不显著(|t|<1.96)'}")
        print(f"  95% 置信区间=[{mu-1.96*sd/np.sqrt(len(r0)):+.4f}%, "
              f"{mu+1.96*sd/np.sqrt(len(r0)):+.4f}%]")
    else:
        print(f"  样本不足（n={len(r0)}），无法做检验")

    # ---- 分市场状态看 0/1/0 ----
    mkt2 = mkt.copy()
    mkt2["mom20"] = mkt2["mkt_ret"].rolling(20).mean()
    mkt2["regime"] = np.where(mkt2["mom20"] > 0.05, "bull",
                       np.where(mkt2["mom20"] < -0.05, "bear", "range"))
    a2 = A.merge(mkt2[["date", "regime"]], on="date", how="left")
    print("\n【0/1/0 组 · 分市场状态】(1日)")
    for rg in ("bull", "range", "bear"):
        gg = a2[a2["regime"] == rg]
        r = gg["ret1"].dropna()
        if len(r) > 10:
            print(f"  {rg:<6} n={len(r):>6}  胜率 {(r>0).mean()*100:5.1f}%  均收益 {r.mean():+.3f}%")

    print("\n" + "=" * 100)
    print(f"总耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
