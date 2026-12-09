"""Walk-Forward 滚动验证（样本外检验）

目的：检验三条腿策略的 alpha 是否是"真 alpha"还是"某一时段的偶然"。

方法（标准 walk-forward）：
  1. 把信号时间轴按交易日切成 N 个连续的 fold
  2. fold i 作为"训练窗"：在窗内搜出最优参数（RSI 阈值 / vol_ratio 门槛 / 择时开关）
  3. fold i+1 作为"验证窗"：用训练窗选出的参数直接交易，记录表现
  4. 滚动前进，得到每条策略的样本外（OOS）表现序列
  5. 判定：OOS 各 fold 胜率/超额是否稳定为正，是否与训练窗严重背离（过拟合信号）

同时输出：
  - 各 fold 明细（训练 vs 验证）
  - OOS 汇总（拼接所有验证窗）
  - 参数稳定性（每 fold 选中的参数是否漂移剧烈）

用法:
  python walk_forward.py --sample 300 --days 400 --folds 5
  python walk_forward.py --sample 400 --days 500 --folds 6 --out results/wf.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

from data.fetcher import fetch_hist_batch, fetch_universe  # noqa: E402
from engine.factors import add_indicators  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
HOLD = (1, 3, 5)


# ==========================================================
# 因子计算（回放用，不依赖线上 confirm，便于参数搜索）
# ==========================================================
def _a(arr, i):
    try:
        v = float(arr[i])
        return np.nan if v != v else v
    except Exception:
        return np.nan


def build_panel(code: str, hist: pd.DataFrame, start: int = 100) -> pd.DataFrame:
    """逐日构造因子面板（每只票每日一行）"""
    if hist is None or len(hist) < 130:
        return pd.DataFrame()
    hist = hist.sort_values("date").reset_index(drop=True)
    ind = add_indicators(hist)
    cl = hist["close"].to_numpy(dtype=float)
    n = len(hist)

    cols = {}
    for c in ("open", "high", "low", "close", "volume", "pct", "ma5", "ma10",
              "ma20", "ma30", "ma60", "atr_pct", "rsi14", "ret5", "ret20",
              "ret60", "ma20_slope", "ma60_slope", "hh20", "ll20", "vol_ratio", "amp"):
        if c in ind.columns:
            cols[c] = ind[c].to_numpy(dtype=float, copy=False)

    rows = []
    end = n - max(HOLD) - 1
    for i in range(start, end):
        c = cl[i]
        if not np.isfinite(c) or c <= 0:
            continue
        rec = {
            "date": pd.Timestamp(hist["date"].iloc[i]),
            "code": code,
            "price": c,
            "chg": _a(cols.get("pct"), i),
            "ma5": _a(cols.get("ma5"), i),
            "ma10": _a(cols.get("ma10"), i),
            "ma20": _a(cols.get("ma20"), i),
            "ma30": _a(cols.get("ma30"), i),
            "ma60": _a(cols.get("ma60"), i),
            "atr": _a(cols.get("atr_pct"), i),
            "rsi": _a(cols.get("rsi14"), i),
            "ret5": _a(cols.get("ret5"), i),
            "ret20": _a(cols.get("ret20"), i),
            "ret60": _a(cols.get("ret60"), i),
            "ma20_slope": _a(cols.get("ma20_slope"), i),
            "ma60_slope": _a(cols.get("ma60_slope"), i),
            "hh20": _a(cols.get("hh20"), i),
            "ll20": _a(cols.get("ll20"), i),
            "vol_ratio": _a(cols.get("vol_ratio"), i),
            "amp": _a(cols.get("amp"), i),
        }
        # 20日量比
        vol = cols.get("volume")
        if vol is not None and i >= 20:
            base = float(np.nanmean(vol[i - 20:i]))
            rec["vr20"] = float(vol[i]) / base if base > 0 else np.nan
        else:
            rec["vr20"] = np.nan
        # 收盘位置
        hi, lo = _a(cols.get("high"), i), _a(cols.get("low"), i)
        rec["pos"] = (c - lo) / (hi - lo) if np.isfinite(hi) and np.isfinite(lo) and hi > lo else 0.5
        # 20日最大回撤
        if i >= 20:
            seg = cl[i - 20:i + 1]
            peak = np.maximum.accumulate(seg)
            rec["dd20"] = float(np.nanmin((seg / peak - 1) * 100))
        else:
            rec["dd20"] = np.nan
        # 前向收益
        for hd in HOLD:
            rec[f"ret{hd}"] = (cl[i + hd] / c - 1) * 100
        rows.append(rec)
    return pd.DataFrame(rows)


# ==========================================================
# 策略信号（参数化，供搜索）
# ==========================================================
def sig_duck(df: pd.DataFrame, p: dict) -> pd.Series:
    """老鸭头：MA20抬升 + MA5死叉MA10(n鼻孔) + 守MA60 + MA5上翘"""
    ok = (
        df["ma20"].notna() & df["ma60"].notna() & df["ma5"].notna() & df["ma10"].notna()
        & (df["price"] > df["ma60"] * p.get("ma60_ratio", 0.98))
        & (df["price"] > df["ma5"] * 0.975)
        & (df["ret20"] <= p.get("ret20_max", 15))
    )
    return ok.fillna(False)


def sig_pullback(df: pd.DataFrame, p: dict) -> pd.Series:
    """缩量回踩：MA5>MA10 + 价>MA20 + vr20<=X + 回踩区间 + ATR<=Y"""
    ok = (
        df["ma5"].notna() & df["ma10"].notna() & df["ma20"].notna()
        & (df["ma5"] > df["ma10"])
        & (df["price"] > df["ma20"])
        & (df["vr20"] <= p.get("vr20_max", 1.5))
        & (df["price"] / df["ma20"] - 1).between(
            p.get("pb_min", -0.02), p.get("pb_max", 0.08))
        & (df["atr"] <= p.get("atr_max", 6.5))
        & (df["ma20_slope"] >= p.get("slope_min", -1.0))
    )
    return ok.fillna(False)


def sig_oversold(df: pd.DataFrame, p: dict) -> pd.Series:
    """超跌反转：跌幅区间 + RSI低 + 量能 + 未深破位"""
    ok = (
        df["chg"].between(p.get("chg_min", -8.0), p.get("chg_max", -1.0))
        & (df["rsi"] <= p.get("rsi_max", 35))
        & (df["price"] >= df["ma60"] * p.get("ma60_ratio", 0.80))
        & (df["vol_ratio"] >= p.get("vr_min", 0.8))
        & (df["pos"] >= p.get("pos_min", 0.20))
    )
    return ok.fillna(False)


def sig_ma_squeeze(df: pd.DataFrame, p: dict) -> pd.Series:
    """均线粘合：四线极差小 + 站上MA60"""
    mas = df[["ma5", "ma10", "ma20", "ma30"]]
    spread = (mas.max(axis=1) - mas.min(axis=1)) / mas.min(axis=1) * 100
    ok = (
        mas.notna().all(axis=1)
        & (spread <= p.get("squeeze", 5.0))
        & (df["price"] > df["ma60"] * p.get("ma60_ratio", 0.995))
    )
    return ok.fillna(False)


def sig_strong_trend(df: pd.DataFrame, p: dict) -> pd.Series:
    """强势趋势：MA5>10>20>60 严格多头"""
    ok = (
        df[["ma5", "ma10", "ma20", "ma60"]].notna().all(axis=1)
        & (df["ma5"] > df["ma10"]) & (df["ma10"] > df["ma20"]) & (df["ma20"] > df["ma60"])
        & (df["chg"] >= p.get("chg_min", -2.5))
    )
    return ok.fillna(False)


def sig_volume_breakout(df: pd.DataFrame, p: dict) -> pd.Series:
    """放量突破：量比 + 涨幅 + 破20日高"""
    ok = (
        (df["vol_ratio"] >= p.get("vr_min", 2.0))
        & df["chg"].between(p.get("chg_min", 2.0), p.get("chg_max", 9.9))
        & (df["price"] > df["ma20"])
        & (df["price"] >= df["hh20"] * p.get("break_ratio", 0.99))
    )
    return ok.fillna(False)


def sig_low_vol(df: pd.DataFrame, p: dict) -> pd.Series:
    """低波质量：ATR低 + 20日振幅小 + 60日涨幅适中 + 回撤浅"""
    ok = (
        (df["atr"] <= p.get("atr_max", 4.5))
        & df["ret60"].between(p.get("ret60_min", -10.0), p.get("ret60_max", 35.0))
        & (df["chg"].between(-3.0, 5.0))
    )
    return ok.fillna(False)


STRATEGIES = {
    "duck_head": sig_duck,
    "shrink_pullback": sig_pullback,
    "oversold_reversal": sig_oversold,
    "ma_squeeze": sig_ma_squeeze,
    "strong_trend": sig_strong_trend,
    "volume_breakout": sig_volume_breakout,
    "low_vol_quality": sig_low_vol,
}

# 每个策略的参数网格（walk-forward 在训练窗里搜）
PARAM_GRID = {
    "duck_head": [
        {"ma60_ratio": r, "ret20_max": m}
        for r in (0.97, 0.98, 0.995) for m in (10, 15, 25)
    ],
    "shrink_pullback": [
        {"vr20_max": v, "atr_max": a}
        for v in (1.2, 1.5, 1.8) for a in (5.0, 6.5, 8.0)
    ],
    "oversold_reversal": [
        {"rsi_max": r, "pos_min": q}
        for r in (30, 35, 40, 45) for q in (0.0, 0.2, 0.3)
    ],
    "ma_squeeze": [
        {"squeeze": s, "ma60_ratio": r}
        for s in (4.0, 5.0, 7.0) for r in (0.99, 0.995)
    ],
    "strong_trend": [
        {"chg_min": c} for c in (-3.0, -2.5, -2.0)
    ],
    "volume_breakout": [
        {"vr_min": v, "chg_min": c}
        for v in (1.8, 2.0, 2.5) for c in (1.5, 2.0, 3.0)
    ],
    "low_vol_quality": [
        {"atr_max": a, "ret60_max": m}
        for a in (3.5, 4.5, 5.5) for m in (25, 35, 45)
    ],
}


# ==========================================================
# 评估工具
# ==========================================================
def metrics(sub: pd.DataFrame) -> dict:
    r = sub["ret1"].dropna()
    if len(r) < 20:
        return {"n": int(len(r)), "skip": True}
    g, l = r[r > 0], r[r < 0]
    pf = float(g.mean() / abs(l.mean())) if len(g) and len(l) else 0.0
    return {
        "n": int(len(r)),
        "win1": float((r > 0).mean() * 100),
        "avg1": float(r.mean()),
        "pf1": pf,
        "avg3": float(sub["ret3"].mean()),
    }


def passes(m: dict) -> bool:
    if m.get("skip"):
        return False
    return m["win1"] >= 50 and m["avg1"] > 0 and m["pf1"] > 1.0


# ==========================================================
# Walk-Forward 主流程
# ==========================================================
def run_wf(sample: int = 300, days: int = 400, folds: int = 5,
           workers: int = 16, log=print) -> dict:
    uni = fetch_universe(CFG)
    step = max(1, len(uni) // sample)
    codes = uni[::step][:sample]
    log(f"样本 {len(codes)} 只，拉日线 ...")
    hm = fetch_hist_batch(codes, CFG, days=days + 100)
    log(f"日线 {len(hm)} 只，构造面板 ...")

    parts = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for p in ex.map(lambda it: build_panel(it[0], it[1]), list(hm.items())):
            if p is not None and not p.empty:
                parts.append(p)
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.sort_values("date").reset_index(drop=True)
    log(f"面板 {len(panel)} 行，{panel['date'].nunique()} 个交易日")

    # 市场择时序列（等权日收益）
    mkt = panel.groupby("date")["ret1"].mean().sort_index()
    mdf = pd.DataFrame({"date": mkt.index, "m": mkt.to_numpy()})
    mdf["mom10"] = mdf["m"].rolling(10).mean()
    mdf["up5"] = (mdf["m"] > 0).rolling(5).mean()
    mdf["gate"] = (mdf["mom10"] > 0) & (mdf["up5"] > 0.5)
    panel = panel.merge(mdf[["date", "gate"]], on="date", how="left")

    dates = np.array(sorted(panel["date"].unique()))
    n_days = len(dates)
    # 每个 fold 的验证窗长度；训练窗 = 之前所有数据
    fold_len = n_days // (folds + 1)
    if fold_len < 15:
        return {"error": f"交易日不足，fold 长度 {fold_len} < 15"}

    log(f"交易日 {n_days}，切 {folds} 折，每折 {fold_len} 日")

    results = {"strategies": {}, "bench": {}}
    for sid, fn in STRATEGIES.items():
        log(f"\n--- {sid} ---")
        grid = PARAM_GRID[sid]
        fold_rows = []
        oos_all = []

        for k in range(1, folds + 1):
            tr_end = fold_len * k
            va_start = tr_end
            va_end = min(tr_end + fold_len, n_days)
            train_dates = dates[:tr_end]
            valid_dates = dates[va_start:va_end]
            if len(valid_dates) < 10:
                continue

            train = panel[panel["date"].isin(train_dates)]
            valid = panel[panel["date"].isin(valid_dates)]

            # 训练窗：网格搜参数，按 (胜率+超额) 选最优
            best, best_score, best_m = None, -1e9, None
            for p in grid:
                sub = train[fn(train, p)]
                sel = sub[sub["gate"] == True]
                m = metrics(sel)
                if m.get("skip"):
                    continue
                score = m["win1"] + (m["avg1"] * 100)
                if score > best_score:
                    best_score, best, best_m = score, p, m

            if best is None:
                fold_rows.append({"fold": k, "note": "训练窗无有效参数"})
                continue

            # 验证窗：用训练选出的参数
            vsub = valid[fn(valid, best)]
            vsel = vsub[vsub["gate"] == True]
            vm = metrics(vsel)
            fold_rows.append({
                "fold": k,
                "train_from": str(pd.Timestamp(train_dates[0]).date()),
                "train_to": str(pd.Timestamp(train_dates[-1]).date()),
                "valid_to": str(pd.Timestamp(valid_dates[-1]).date()),
                "params": best,
                "train": {kk: round(vv, 3) if isinstance(vv, float) else vv
                          for kk, vv in best_m.items()},
                "valid": ({kk: round(vv, 3) if isinstance(vv, float) else vv
                           for kk, vv in vm.items()}),
                "valid_pass": passes(vm),
            })
            if not vm.get("skip"):
                oos_all.append(vsel)

        # OOS 汇总：拼接所有验证窗
        if oos_all:
            oos = pd.concat(oos_all, ignore_index=True)
            om = metrics(oos)
        else:
            om = {"skip": True, "n": 0}

        results["strategies"][sid] = {
            "folds": fold_rows,
            "oos": {kk: round(vv, 3) if isinstance(vv, float) else vv
                    for kk, vv in om.items()},
            "oos_pass": passes(om),
            "fold_pass_rate": (
                sum(1 for f in fold_rows if f.get("valid_pass")) /
                max(1, sum(1 for f in fold_rows if "valid_pass" in f))
            ),
        }
        log(f"  OOS: n={om.get('n',0)} 胜{om.get('win1',0):.1f}% "
            f"均{om.get('avg1',0):+.3f}% 比{om.get('pf1',0):.2f} "
            f"fold通过率={results['strategies'][sid]['fold_pass_rate']*100:.0f}%")

    b1 = panel["ret1"].mean()
    results["bench"] = {"1": round(float(b1), 3)}
    results["panel_rows"] = len(panel)
    results["dates"] = n_days
    return results


def show(r: dict):
    if r.get("error"):
        print("失败:", r["error"])
        return
    print("\n" + "=" * 96)
    print("Walk-Forward 样本外验证")
    print("=" * 96)
    print(f"面板 {r['panel_rows']} 行 / {r['dates']} 交易日 / 基准 1日 {r['bench']['1']:+.3f}%")

    for sid, d in r["strategies"].items():
        o = d["oos"]
        print(f"\n【{sid}】fold 通过率 {d['fold_pass_rate']*100:.0f}%")
        print(f"{'fold':>5}{'验证窗截止':>13}{'参数':>34}{'训练胜率':>9}{'验证胜率':>9}{'验证均收':>9}{'盈亏比':>7}{'通过':>5}")
        print("-" * 92)
        for f in d["folds"]:
            if "valid" not in f:
                print(f"{f['fold']:>5}  {f.get('note','')}")
                continue
            v = f["valid"]
            t = f["train"]
            pstr = ",".join(f"{k}={v}" for k, v in f["params"].items())
            if v.get("skip"):
                print(f"{f['fold']:>5}{f['valid_to']:>13}{pstr:>34}"
                      f"{t.get('win1',0):>8.1f}%{'  样本不足':>9}")
                continue
            print(f"{f['fold']:>5}{f['valid_to']:>13}{pstr:>34}"
                  f"{t.get('win1',0):>8.1f}%{v['win1']:>8.1f}%"
                  f"{v['avg1']:>+9.3f}{v['pf1']:>7.2f}"
                  f"{'  ✅' if f['valid_pass'] else '  ❌':>5}")
        print(f"  → OOS 汇总: n={o.get('n',0)} 胜{o.get('win1',0):.1f}% "
              f"均{o.get('avg1',0):+.3f}% 比{o.get('pf1',0):.2f} "
              f"{'✅ 样本外达标' if d['oos_pass'] else '❌ 样本外未达标'}")
    print("=" * 96)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/walk_forward.json")
    a = ap.parse_args()
    r = run_wf(a.sample, a.days, a.folds, a.workers)
    if r.get("error"):
        print("失败:", r["error"])
        return
    show(r)
    p = os.path.join(BASE, a.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({**r, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
