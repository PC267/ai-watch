"""用大样本重算各策略实测 IC / ICIR（替换旧 factor_pool.json 的 150 日结果）

口径（与项目最新回测一致）：
  - 数据：本地通达信 vipdoc，294 只 × 800 交易日（2023-08 ~ 2026-12）
  - 策略：生产 engine/strategies.py 的 run_strategies（与线上完全一致）
  - 标签：T+1 开盘买入 → T+1 收盘、T+5 收盘 收益（严格无前视）
  - 截面 IC：每交易日 信号(0/1) 与 次日收益 的 Spearman 秩相关，取均值
  - ICIR = IC 均值 / IC 标准差

输出：results/strategy_ic_large.json，并打印可直接填入 config 的片段

用法：python calc_strategy_ic.py [--days 800] [--sample 300]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

from data.tdx_local import read_codes, list_codes  # noqa: E402
from engine.factors import add_indicators  # noqa: E402
from engine.strategies import run_strategies  # noqa: E402

START_IDX = 120
OUT = os.path.join(BASE, "results", "strategy_ic_large.json")

STRATEGY_IDS = [
    "cross_sec", "duck_head", "shrink_pullback", "oversold_reversal",
    "ma_squeeze", "strong_trend", "double_peak", "n_reversal", "box_break",
]


def load_cfg():
    import yaml
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()


def sim_one(args) -> list[dict]:
    """逐日跑策略，记录每票每日的信号(0/1) 与 前向收益"""
    code, hist, strategies, start_date = args
    if hist is None or len(hist) < START_IDX + 10:
        return []
    hist = hist.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    if start_date is not None:
        hist = hist[hist["date"] >= start_date].reset_index(drop=True)
        if len(hist) < START_IDX + 10:
            return []

    ind = add_indicators(hist)
    opens = hist["open"].to_numpy(dtype=float)
    closes = hist["close"].to_numpy(dtype=float)
    dates = hist["date"].to_numpy()
    n = len(hist)

    recs = []
    for i in range(START_IDX, n - 7):
        sub = ind.iloc[: i + 1]
        sub.attrs.pop("_aw_cols", None)
        last = ind.iloc[i]
        pc = float(closes[i])
        row = {"code": code, "name": "", "price": pc,
               "change_pct": float(sub["pct"].iloc[-1]) if "pct" in sub.columns else 0.0,
               "turnover": 0.0, "high": float(last.get("high") or pc),
               "low": float(last.get("low") or pc)}
        try:
            hits = run_strategies(row, sub, strategies)
        except Exception:
            hits = []
        hit_ids = {h["id"] for h in hits}

        buy = float(opens[i + 1]) if i + 1 < n else np.nan
        if buy <= 0:
            continue
        sell1 = float(closes[i + 1]) if i + 1 < n else np.nan
        sell5 = float(closes[i + 6]) if i + 6 < n else np.nan

        rec = {
            "date": dates[i], "code": code,
            "ret1": (sell1 / buy - 1) * 100 if sell1 > 0 else np.nan,
            "ret5": (sell5 / buy - 1) * 100 if sell5 > 0 else np.nan,
            # 截面優選：无任何形态命中
            "cross_sec": 0 if hits else 1,
        }
        for sid in STRATEGY_IDS:
            if sid == "cross_sec":
                continue
            rec[sid] = 1 if sid in hit_ids else 0
        recs.append(rec)
    return recs


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x):
        order = np.argsort(np.argsort(x)).astype(float)
        # 处理并列：用平均秩
        s = pd.Series(x)
        return s.rank().to_numpy()
    x, y = rank(a), rank(b)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def calc_ic(df: pd.DataFrame, sid: str, label_col: str = "ret1") -> dict:
    """逐交易日截面 IC → 均值/ICIR"""
    ics = []
    hits_total = 0
    for _, g in df.groupby("date"):
        if len(g) < 30:
            continue
        sig = g[sid].to_numpy(dtype=float)
        ret = g[label_col].to_numpy(dtype=float)
        if np.isnan(sig).all() or np.isnan(ret).all():
            continue
        if np.nanstd(sig) == 0:      # 当天信号全 0 或全 1，无区分度
            continue
        m = np.isfinite(sig) & np.isfinite(ret)
        if m.sum() < 30:
            continue
        hits_total += int(np.nansum(sig * m))
        ic = spearman(sig[m], ret[m])
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 10:
        return {"ic": None, "icir": None, "ic_win": None, "n_days": len(ics),
                "hits": hits_total}
    ics = np.array(ics)
    std = ics.std(ddof=1)
    return {
        "ic": float(ics.mean()),
        "icir": float(ics.mean() / std) if std > 0 else None,
        "ic_win": float((ics > 0).mean() * 100),
        "n_days": int(len(ics)),
        "hits": hits_total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=800)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--hs300", action="store_true", help="用沪深300成分股")
    ap.add_argument("--out", default=OUT, help="输出 json 路径")
    args = ap.parse_args()

    t0 = time.time()
    if args.hs300:
        import akshare as ak
        idx = ak.index_stock_cons(symbol="000300")
        codes = [str(c).zfill(6) for c in idx["品种代码"]]
        codes = sorted(set(codes))
        print(f"沪深300 成分股 {len(codes)} 只")
    else:
        allc = [c for c in (list_codes("sh", "day") + list_codes("sz", "day"))
                if c[:2] in ("60", "00", "30")]
        allc = sorted(set(allc))
        step = max(1, len(allc) // args.sample)
        codes = allc[::step][: args.sample]
        print(f"vipdoc {len(allc)} 只 → 取样 {len(codes)} 只")

    hist_map = read_codes(codes, "day")
    print(f"日线就绪 {len(hist_map)} 只")

    # 统一区间（剔除退市/停牌造成错位）
    import collections
    end_cnt = collections.Counter()
    for h in hist_map.values():
        if len(h):
            end_cnt[str(h.rename(columns={"dt": "date"})["date"].iloc[-1])[:10]] += 1
    main_end = end_cnt.most_common(1)[0][0]
    kept = {c: h for c, h in hist_map.items()
            if len(h) and str(h.rename(columns={"dt": "date"})["date"].iloc[-1])[:10] >= main_end}
    ref = max(kept.values(), key=len)
    ref_d = ref.rename(columns={"dt": "date"}).sort_values("date")["date"].reset_index(drop=True)
    start_date = ref_d.iloc[max(0, len(ref_d) - args.days)]
    print(f"统一区间 {str(start_date)[:10]} ~ {main_end}，有效 {len(kept)} 只")

    strategies = CFG.get("strategies", [])
    # 全部策略都要参与 IC 计算 → 临时全开
    strategies_all = [dict(s, enabled=True) for s in strategies]
    jobs = [(c, h, strategies_all, start_date) for c, h in kept.items()]

    recs = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        done = 0
        for part in ex.map(sim_one, jobs):
            recs.extend(part)
            done += 1
            if done % 50 == 0:
                print(f"  回放 {done}/{len(jobs)}")
    df = pd.DataFrame(recs)
    df["date"] = pd.to_datetime(df["date"])
    print(f"面板 {len(df)} 行 / {df['date'].nunique()} 交易日，耗时 {time.time()-t0:.0f}s")

    print("\n" + "=" * 92)
    _pool = "沪深300成分股" if args.hs300 else "均匀取样"
    print(f"各策略实测 IC / ICIR（{_pool}：{len(kept)}只 × {df['date'].nunique()}日，无前视）")
    print("=" * 92)
    print(f"{'策略':<18}{'命中数':>8}{'IC(1日)':>11}{'ICIR(1日)':>11}"
          f"{'IC>0天占比':>12}{'IC(5日)':>11}{'ICIR(5日)':>11}")
    print("-" * 92)

    out = {"time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
           "sample": len(kept), "days": int(df["date"].nunique()),
           "start": str(start_date)[:10], "end": main_end, "ic": {}}

    for sid in STRATEGY_IDS:
        if sid not in df.columns:
            continue
        r1 = calc_ic(df, sid, "ret1")
        r5 = calc_ic(df, sid, "ret5")
        out["ic"][sid] = {
            "ic": r1["ic"], "icir": r1["icir"], "ic_win": r1["ic_win"],
            "n_days": r1["n_days"], "hits": r1["hits"],
            "ic5": r5["ic"], "icir5": r5["icir"],
        }
        ic1 = f"{r1['ic']:+.4f}" if r1["ic"] is not None else "-"
        icir1 = f"{r1['icir']:+.4f}" if r1["icir"] is not None else "-"
        win = f"{r1['ic_win']:.0f}%" if r1["ic_win"] is not None else "-"
        ic5 = f"{r5['ic']:+.4f}" if r5["ic"] is not None else "-"
        icir5 = f"{r5['icir']:+.4f}" if r5["icir"] is not None else "-"
        print(f"{sid:<18}{r1['hits']:>8}{ic1:>11}{icir1:>11}{win:>12}{ic5:>11}{icir5:>11}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 {args.out}")

    # ---- 生成 config 片段 ----
    print("\n" + "=" * 92)
    print("可粘贴到 config.yaml 的 metrics 段：")
    print("=" * 92)
    print("  strategy_ic:")
    for sid, v in out["ic"].items():
        if sid == "cross_sec":
            continue
        if v["ic"] is not None:
            print(f"    {sid}: {v['ic']:+.4f}")
        if v["icir"] is not None:
            print(f"    {sid}_icir: {v['icir']:+.4f}")
    cs = out["ic"].get("cross_sec", {})
    print(f"  # 截面優選（cross_sec）: IC {cs.get('ic')}, ICIR {cs.get('icir')}")


if __name__ == "__main__":
    main()
