"""因子池扩展测试

对全部候选策略做：
  1. 单因子截面 IC / ICIR（信息系数）
  2. 五档分档收益（检验单调性）
  3. 相关性矩阵（剔除冗余因子）
  4. 组合测试（低相关因子叠加是否提升）

评估一律用 OOS 友好的方式：分前后两半，看因子在两个半场是否都有效。

用法:
  python factor_pool.py --sample 400 --days 450
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

from walk_forward import STRATEGIES, build_panel  # noqa: E402
from data.fetcher import fetch_hist_batch, fetch_universe  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))

# 固定用 walk-forward 里表现最稳的参数
FIXED_PARAMS = {
    "duck_head": {"ma60_ratio": 0.98, "ret20_max": 15},
    "shrink_pullback": {"vr20_max": 1.5, "atr_max": 8.0},
    "oversold_reversal": {"rsi_max": 40, "pos_min": 0.2},
    "ma_squeeze": {"squeeze": 5.0, "ma60_ratio": 0.99},
    "strong_trend": {"chg_min": -2.5},
    "volume_breakout": {"vr_min": 1.8, "chg_min": 2.0},
    "low_vol_quality": {"atr_max": 4.5, "ret60_max": 35},
}


def load_panel(sample: int = 400, days: int = 450, workers: int = 16, log=print) -> pd.DataFrame:
    uni = fetch_universe(CFG)
    step = max(1, len(uni) // sample)
    codes = uni[::step][:sample]
    log(f"样本 {len(codes)} 只 ...")
    hm = fetch_hist_batch(codes, CFG, days=days + 100)
    log(f"日线 {len(hm)} 只 ...")
    parts = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for p in ex.map(lambda it: build_panel(it[0], it[1]), list(hm.items())):
            if p is not None and not p.empty:
                parts.append(p)
    panel = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    mkt = panel.groupby("date")["ret1"].mean().sort_index()
    m = pd.DataFrame({"date": mkt.index, "m": mkt.to_numpy()})
    m["mom10"] = m["m"].rolling(10).mean()
    m["up5"] = (m["m"] > 0).rolling(5).mean()
    m["gate"] = (m["mom10"] > 0) & (m["up5"] > 0.5)
    panel = panel.merge(m[["date", "gate"]], on="date", how="left")
    log(f"面板 {len(panel)} 行 / {panel['date'].nunique()} 交易日")
    return panel


def spearman(a: pd.Series, b: pd.Series) -> float:
    x, y = a.rank().to_numpy(), b.rank().to_numpy()
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def signal_ic(panel: pd.DataFrame, fn, params: dict, gate: bool = True) -> dict:
    """信号截面 IC：每交易日 信号(true/false) 与 次日收益 的秩相关"""
    df = panel.copy()
    df["sig"] = fn(df, params).astype(float)
    if gate:
        df = df[df["gate"] == True]

    ics = []
    for _, g in df.groupby("date"):
        if g["sig"].nunique() < 2 or len(g) < 30:
            continue
        ic = spearman(g["sig"], g["ret1"])
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 10:
        return {"ic": np.nan, "icir": np.nan, "n_days": len(ics)}
    ics = np.array(ics)
    return {
        "ic": float(ics.mean()),
        "icir": float(ics.mean() / ics.std()) if ics.std() > 0 else np.nan,
        "ic_win": float((ics > 0).mean() * 100),
        "n_days": int(len(ics)),
    }


def quintile_test(panel: pd.DataFrame, fn, params: dict, gate: bool = True) -> dict:
    """五档测试：按信号强度分档看收益单调性（信号是布尔，用命中与否两档）"""
    df = panel.copy()
    df["hit"] = fn(df, params)
    if gate:
        df = df[df["gate"] == True]
    on, off = df[df["hit"]], df[~df["hit"]]
    if len(on) < 30:
        return {"skip": True, "n_on": len(on)}
    r_on, r_off = on["ret1"].dropna(), off["ret1"].dropna()
    g, l = r_on[r_on > 0], r_on[r_on < 0]
    return {
        "n_on": int(len(r_on)),
        "n_off": int(len(r_off)),
        "win_on": float((r_on > 0).mean() * 100),
        "win_off": float((r_off > 0).mean() * 100),
        "avg_on": float(r_on.mean()),
        "avg_off": float(r_off.mean()),
        "pf_on": float(g.mean() / abs(l.mean())) if len(g) and len(l) else 0.0,
        "lift": float(r_on.mean() - r_off.mean()),
    }


def half_split(panel: pd.DataFrame, fn, params: dict) -> dict:
    """前后半场稳定性：因子在前面/后面是否都有效"""
    dates = np.array(sorted(panel["date"].unique()))
    mid = dates[len(dates) // 2]
    out = {}
    for label, sub in (("前半场", panel[panel["date"] < mid]),
                       ("后半场", panel[panel["date"] >= mid])):
        q = quintile_test(sub, fn, params)
        out[label] = q
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--days", type=int, default=450)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/factor_pool.json")
    a = ap.parse_args()

    panel = load_panel(a.sample, a.days, a.workers)
    bench = float(panel["ret1"].mean())
    print(f"\n基准（全样本等权 1日）: {bench:+.3f}%")

    # ---------- 1. 单因子 IC ----------
    print("\n" + "=" * 92)
    print("【1】单因子截面 IC（择时后）")
    print("=" * 92)
    print(f"{'策略':<20}{'IC':>9}{'ICIR':>8}{'IC>0天占比':>11}{'有效天数':>9}")
    print("-" * 92)
    ic_res = {}
    for sid, fn in STRATEGIES.items():
        r = signal_ic(panel, fn, FIXED_PARAMS[sid], gate=True)
        ic_res[sid] = r
        print(f"{sid:<20}{r['ic']:>+9.4f}{r['icir']:>8.3f}"
              f"{r['ic_win']:>10.1f}%{r['n_days']:>9}")

    # ---------- 2. 两档测试 ----------
    print("\n" + "=" * 92)
    print("【2】命中 vs 未命中（择时后，含 Lift）")
    print("=" * 92)
    print(f"{'策略':<20}{'命中数':>7}{'命中胜率':>9}{'命中均收':>9}{'盈亏比':>7}{'未命中均收':>11}{'Lift':>8}")
    print("-" * 92)
    q_res = {}
    for sid, fn in STRATEGIES.items():
        q = quintile_test(panel, fn, FIXED_PARAMS[sid], gate=True)
        q_res[sid] = q
        if q.get("skip"):
            print(f"{sid:<20}{q['n_on']:>7}   样本不足")
            continue
        print(f"{sid:<20}{q['n_on']:>7}{q['win_on']:>8.1f}%{q['avg_on']:>+9.3f}"
              f"{q['pf_on']:>7.2f}{q['avg_off']:>+11.3f}{q['lift']:>+8.3f}")

    # ---------- 3. 半场稳定性 ----------
    print("\n" + "=" * 92)
    print("【3】前后半场稳定性（检验是否时段依赖）")
    print("=" * 92)
    print(f"{'策略':<20}{'前半场n':>9}{'前半场均收':>12}{'后半场n':>9}{'后半场均收':>12}{'稳定':>6}")
    print("-" * 92)
    half_res = {}
    for sid, fn in STRATEGIES.items():
        h = half_split(panel, fn, FIXED_PARAMS[sid])
        half_res[sid] = h
        f1, f2 = h.get("前半场", {}), h.get("后半场", {})
        if f1.get("skip") or f2.get("skip"):
            print(f"{sid:<20}   样本不足")
            continue
        stable = f1["avg_on"] > 0 and f2["avg_on"] > 0
        print(f"{sid:<20}{f1['n_on']:>9}{f1['avg_on']:>+12.3f}"
              f"{f2['n_on']:>9}{f2['avg_on']:>+12.3f}{'  ✅' if stable else '  ❌':>6}")

    # ---------- 4. 信号相关性 ----------
    print("\n" + "=" * 92)
    print("【4】信号相关性矩阵（Jaccard，越低越互补）")
    print("=" * 92)
    sigs = {}
    g = panel[panel["gate"] == True]
    for sid, fn in STRATEGIES.items():
        sigs[sid] = fn(g, FIXED_PARAMS[sid]).to_numpy()
    sids = list(STRATEGIES)
    print(f"{'':<18}" + "".join(f"{s[:9]:>11}" for s in sids))
    corr = {}
    for a1 in sids:
        row = f"{a1:<18}"
        for b1 in sids:
            inter = np.sum(sigs[a1] & sigs[b1])
            union = np.sum(sigs[a1] | sigs[b1])
            j = inter / union if union else 0.0
            corr[f"{a1}|{b1}"] = float(j)
            row += f"{j:>11.2f}"
        print(row)

    # ---------- 5. 组合测试 ----------
    print("\n" + "=" * 92)
    print("【5】组合测试（择时后，多因子的并集）")
    print("=" * 92)

    def combo_eval(comb: list[str], label: str) -> dict:
        mask = np.zeros(len(g), dtype=bool)
        for sid in comb:
            mask |= sigs[sid]
        sub = g[mask]
        r = sub["ret1"].dropna()
        if len(r) < 50:
            print(f"{label:<34}{len(r):>7}   样本不足")
            return {"skip": True}
        gg, ll = r[r > 0], r[r < 0]
        pf = float(gg.mean() / abs(ll.mean())) if len(gg) and len(ll) else 0.0
        ok = (r > 0).mean() * 100 >= 50 and r.mean() > 0 and pf > 1
        print(f"{label:<34}{len(r):>7}{(r>0).mean()*100:>8.1f}%{r.mean():>+9.3f}"
              f"{pf:>7.2f}{sub['ret3'].mean():>+9.3f}{'  ✅' if ok else '  ❌':>5}")
        return {"n": int(len(r)), "win": float((r > 0).mean() * 100),
                "avg": float(r.mean()), "pf": pf, "pass": bool(ok)}

    hdr = f"{'组合':<34}{'样本':>7}{'胜率':>9}{'均收':>9}{'盈亏比':>7}{'3日均':>9}{'判定':>5}"
    combos = [
        (["duck_head", "shrink_pullback"], "腿1+腿3（当前生产）"),
        (["duck_head", "shrink_pullback", "ma_squeeze"], "+均线粘合"),
        (["duck_head", "shrink_pullback", "strong_trend"], "+强势趋势"),
        (["duck_head", "shrink_pullback", "low_vol_quality"], "+低波质量"),
        (["duck_head", "shrink_pullback", "ma_squeeze", "strong_trend"], "+粘合+趋势"),
        (["duck_head", "shrink_pullback", "ma_squeeze", "strong_trend", "low_vol_quality"], "全5条"),
    ]
    combo_res = {}
    for comb, label in combos:
        print(hdr) if label.startswith("腿1") else None
        print("-" * 92) if label.startswith("腿1") else None
        combo_res[label] = combo_eval(comb, label)

    out = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "bench": bench,
        "ic": ic_res,
        "quintile": q_res,
        "half": half_res,
        "corr": corr,
        "combo": combo_res,
        "params": FIXED_PARAMS,
    }
    p = os.path.join(BASE, a.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
