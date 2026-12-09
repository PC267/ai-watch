"""Walk-Forward 滚动验证（本地通达信 16 年日线）

方法：
  把 2011~2026 切成 N 个滚动窗口，每个窗口：
    训练窗（前 K 年）→ 搜出最优参数 → 验证窗（下 1 年）→ 记录样本外表现

策略：老鸭头（duck_head）、缩量回踩（shrink_pullback）
口径：T 日信号 → T+1 开盘买入 → 收盘卖出（严格可交易）

输出：
  每年一折的：训练参数 / 训练表现 / 验证表现
  汇总：逐年胜率、超额、盈亏比；跨年稳定性

用法:
  python wf_16y.py --train-years 3 --sample 500
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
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

from data.tdx_local import list_codes, read_code  # noqa: E402
from engine.factors import add_indicators  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
HOLD = (1, 3)


# ==========================================================
# 向量化信号（与生产策略同逻辑，便于参数搜索）
# ==========================================================
def sig_duck(ind: pd.DataFrame, p: dict) -> pd.Series:
    """老鸭头：MA20抬升 + 鼻孔(MA5死叉MA10) + 守MA60 + MA5上翘"""
    c, ma5, ma60 = ind["close"], ind["ma5"], ind["ma60"]
    m20 = ind["ma20"]
    rise = (m20.rolling(35).max() / m20.shift(34) - 1) * 100
    a5 = ma5.to_numpy(float)
    a10 = ind["ma10"].to_numpy(float)
    prev_above = np.zeros_like(a5, dtype=bool)
    prev_above[1:] = a5[:-1] >= a10[:-1]
    cross = (a5 < a10) & prev_above
    hole = pd.Series(cross).rolling(16).max().fillna(0).astype(bool).to_numpy()
    ma5_up = np.zeros(len(a5), dtype=bool)
    ma5_up[1:] = a5[1:] > a5[:-1]

    ok = (
        (rise >= p.get("surge_pct", 6.0))
        & hole
        & (c > ma60 * p.get("ma60_ratio", 0.98))
        & (c > ma5 * 0.975)
        & (ind["ret20"] <= p.get("ret20_max", 25))
        & ma5_up
    )
    return ok.fillna(False)


def sig_pull(ind: pd.DataFrame, p: dict) -> pd.Series:
    """缩量回踩：MA5>MA10 + 价>MA20 + vr20<=X + 回踩区间 + ATR<=Y"""
    c, ma5, ma10, ma20 = ind["close"], ind["ma5"], ind["ma10"], ind["ma20"]
    vol = ind["volume"]
    vr20 = vol / vol.rolling(20).mean()
    dev = (c / ma20 - 1) * 100
    ok = (
        (ma5 > ma10)
        & (c > ma20)
        & (vr20 <= p.get("vr20_max", 1.5))
        & dev.between(p.get("pb_min", -2.0), p.get("pb_max", 8.0))
        & (ind["atr_pct"] <= p.get("atr_max", 6.5))
        & (ind["ma20_slope"] >= p.get("slope_min", -1.0))
    )
    return ok.fillna(False)


SIGS = {"duck_head": sig_duck, "shrink_pullback": sig_pull}

GRID = {
    "duck_head": [
        {"surge_pct": s, "ma60_ratio": r, "ret20_max": m}
        for s in (4.0, 6.0, 8.0) for r in (0.96, 0.98, 1.0) for m in (15, 25, 40)
    ],
    "shrink_pullback": [
        {"vr20_max": v, "atr_max": a, "pb_max": b}
        for v in (1.2, 1.5, 1.8) for a in (4.5, 6.5, 8.0) for b in (5.0, 8.0, 12.0)
    ],
}


# ==========================================================
# 单股面板（带前向收益）
# ==========================================================
def build_panel(code: str) -> pd.DataFrame | None:
    h = read_code(code, "day")
    if h.empty or len(h) < 400:
        return None
    h = h.sort_values("dt").reset_index(drop=True)
    try:
        ind = add_indicators(h)
    except Exception:
        return None
    o = h["open"].to_numpy(float)
    c = h["close"].to_numpy(float)
    n = len(h)
    rows = []
    for i in range(150, n - max(HOLD) - 1):
        buy = o[i + 1]
        if not np.isfinite(buy) or buy <= 0:
            continue
        rows.append({
            "date": h["dt"].iloc[i], "code": code,
            "close": c[i], "open_next": buy,
            "ret1": (c[i + 1] / buy - 1) * 100,
            "ret3": (c[i + 3] / buy - 1) * 100 if i + 3 < n else np.nan,
        })
    if not rows:
        return None
    base = pd.DataFrame(rows)

    # 把信号列挂上去（用同索引的 ind 切片）
    ind2 = ind.iloc[150:150 + len(base)].reset_index(drop=True)
    for sid, fn in SIGS.items():
        for gi, p in enumerate(GRID[sid]):
            base[f"{sid}_{gi}"] = fn(ind2, p).to_numpy()
    return base


def ev(sub: pd.DataFrame, col: str = "ret1") -> dict:
    r = sub[col].dropna()
    if len(r) < 50:
        return {"n": int(len(r)), "skip": True}
    g, l = r[r > 0], r[r < 0]
    pf = float(g.mean() / abs(l.mean())) if len(g) and len(l) else 0.0
    return {"n": int(len(r)), "win": float((r > 0).mean() * 100),
            "avg": float(r.mean()), "pf": pf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-years", type=int, default=3)
    ap.add_argument("--sample", type=int, default=500)
    ap.add_argument("--out", default="results/wf_16y.json")
    a = ap.parse_args()

    def is_stock(c):
        return str(c).zfill(6).startswith(
            ("600", "601", "603", "605", "000", "001", "002", "003", "300", "301", "688"))

    allc = [c for c in (list_codes("sh", "day") + list_codes("sz", "day")) if is_stock(c)]
    step = max(1, len(allc) // a.sample)
    codes = allc[::step][: a.sample]
    print(f"候选 {len(allc)} → 采样 {len(codes)} 只，训练窗 {a.train_years} 年")

    t0 = time.time()
    parts = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for p in ex.map(build_panel, codes):
            if p is not None and not p.empty:
                parts.append(p)
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.sort_values("date").reset_index(drop=True)
    print(f"面板 {len(panel)} 行 / {panel['code'].nunique()} 只 / "
          f"{panel['date'].nunique()} 天 / {time.time()-t0:.0f}s")

    panel["year"] = panel["date"].dt.year
    years = sorted(panel["year"].unique())
    print(f"年份范围 {years[0]} ~ {years[-1]}")

    # 市场择时序列（T-1 口径）
    daily = panel.groupby("date")["ret1"].mean().reset_index().sort_values("date")
    daily["mom10"] = daily["ret1"].rolling(10).mean()
    daily["up5"] = (daily["ret1"] > 0).rolling(5).mean()
    daily["gate"] = ((daily["mom10"] > 0) & (daily["up5"] > 0.5)).shift(1)
    panel = panel.merge(daily[["date", "gate"]], on="date", how="left")

    results = {}
    for sid in SIGS:
        print("\n" + "=" * 92)
        print(f"策略：{sid}")
        print("=" * 92)
        folds = []
        oos_frames = []
        start_i = a.train_years
        for yi in range(start_i, len(years)):
            va_year = years[yi]
            tr_years = years[max(0, yi - a.train_years): yi]
            train = panel[panel["year"].isin(tr_years)]
            valid = panel[panel["year"] == va_year]

            # 训练：搜最优参数（胜率 + 均收益）
            best_i, best_score, best_m = None, -1e9, None
            for gi in range(len(GRID[sid])):
                col = f"{sid}_{gi}"
                colmask = train[train[col]]
                st = ev(colmask[colmask["gate"] == True])
                if st.get("skip"):
                    continue
                score = st["win"] + st["avg"] * 100
                if score > best_score:
                    best_score, best_i, best_m = score, gi, st
            if best_i is None:
                folds.append({"year": int(va_year), "note": "训练无有效参数"})
                continue

            col = f"{sid}_{best_i}"
            v_sel = valid[valid[col] & (valid["gate"] == True)]
            vm = ev(v_sel)
            folds.append({
                "year": int(va_year),
                "train_years": [int(y) for y in tr_years],
                "params": GRID[sid][best_i],
                "train": best_m,
                "valid": vm,
            })
            if not vm.get("skip"):
                oos_frames.append(v_sel)

        # OOS 汇总
        if oos_frames:
            oos = pd.concat(oos_frames, ignore_index=True)
            om = ev(oos)
            om3 = ev(oos, "ret3")
        else:
            om, om3 = {"skip": True, "n": 0}, {"skip": True}

        # 逐年输出
        print(f"{'验证年':>6}{'训练胜率':>9}{'验证胜率':>9}{'验证均收':>9}{'盈亏比':>7}{'样本':>7}{'判定':>5}")
        print("-" * 92)
        pos_years = 0
        tot_years = 0
        for f in folds:
            if "valid" not in f:
                print(f"{f['year']:>6}   {f.get('note','')}")
                continue
            v, t = f["valid"], f["train"]
            if v.get("skip"):
                print(f"{f['year']:>6}{t['win']:>8.1f}%{'  样本不足':>9}")
                continue
            ok = v["win"] >= 50 and v["avg"] > 0 and v["pf"] > 1
            tot_years += 1
            pos_years += 1 if v["avg"] > 0 else 0
            print(f"{f['year']:>6}{t['win']:>8.1f}%{v['win']:>8.1f}%{v['avg']:>+9.3f}"
                  f"{v['pf']:>7.2f}{v['n']:>7}{'  ✅' if ok else '  ❌':>5}")

        print(f"\n  OOS 汇总: n={om.get('n',0)} "
              f"胜率{om.get('win',0):.1f}% 均收益{om.get('avg',0):+.3f}% "
              f"盈亏比{om.get('pf',0):.2f} | 3日均{om3.get('avg',0):+.3f}%")
        print(f"  正收益年份 {pos_years}/{tot_years} "
              f"({pos_years/max(tot_years,1)*100:.0f}%)")

        results[sid] = {"folds": folds, "oos": om, "oos3": om3,
                        "pos_years": pos_years, "total_years": tot_years}

    # 汇总
    print("\n" + "=" * 92)
    print("总结")
    print("=" * 92)
    for sid, r in results.items():
        o = r["oos"]
        print(f"{sid:<18} OOS胜率{o.get('win',0):5.1f}% 均{o.get('avg',0):+7.3f}% "
              f"比{o.get('pf',0):.2f} | 正收益年 {r['pos_years']}/{r['total_years']}")

    p = os.path.join(BASE, a.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "sample": a.sample, "train_years": a.train_years,
                   "years": [int(y) for y in years], "results": results},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
