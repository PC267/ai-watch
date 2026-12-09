"""截面優選 · 样本外验证（前 2 年选参 → 后 1 年检验）

目的：检验 bt_crosssec_sweep.py 里 +177% 的最优参数是否过拟合。

方法：
  - 内样本（IS）：2023-08-18 ~ 2025-08-18，六组参数各自模拟 → 选出收益最优方案
  - 样本外（OOS）：2025-08-19 ~ 2026-12-08，用 IS 最优参数 + 全部参数分别跑
  - 对比 IS 与 OOS 的表现衰减，判断过拟合程度

复用 results/crosssec_sig_cache.pkl（bt_crosssec_sweep.py 生成），不重跑回放。

用法：python bt_crosssec_oos.py
"""
from __future__ import annotations

import os
import pickle
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

from bt_crosssec_sweep import (  # noqa: E402
    CACHE, INIT_CASH, SCENARIOS, simulate,
)

SPLIT = pd.Timestamp("2025-08-18")


def slice_payload(payload: dict, start=None, end=None) -> dict:
    sel = payload["sel"].copy()
    if start is not None:
        sel = sel[sel["date"] >= start]
    if end is not None:
        sel = sel[sel["date"] <= end]
    pp = {c: df[(df.index >= (start if start is not None else df.index.min())) &
                (df.index <= (end if end is not None else df.index.max()))]
          for c, df in payload["price_path"].items()}
    return {"sel": sel.reset_index(drop=True), "price_path": pp,
            "start": sel["date"].min() if len(sel) else start,
            "end": sel["date"].max() if len(sel) else end}


def years_of(p: dict) -> float:
    if p["start"] is None or p["end"] is None:
        return 0.01
    return max((pd.Timestamp(p["end"]) - pd.Timestamp(p["start"])).days / 365, 0.01)


def run_set(payload: dict, label: str):
    yrs = years_of(payload)
    print("\n" + "=" * 104)
    print(f"{label}  区间 {str(payload['start'])[:10]} ~ {str(payload['end'])[:10]}"
          f"（{yrs:.2f} 年）· 信号 {len(payload['sel'])} 条")
    print("=" * 104)
    print(f"{'方案':<26}{'笔数':>5}{'胜率':>8}{'期末余额':>12}{'总收益':>9}{'年化':>8}{'回撤':>9}")
    print("-" * 104)
    out = []
    for sc in SCENARIOS:
        r = simulate(payload, sc["sl"], sc["tp"], sc["hold"], sc["cool"])
        if r.get("n", 0) == 0:
            print(f"{sc['name']:<26}{0:>5}{'—':>8}{INIT_CASH:>12,.0f}{'—':>9}{'—':>8}{'—':>9}")
            out.append((sc, None, 0.0))
            continue
        cagr = ((r["final"] / INIT_CASH) ** (1 / yrs) - 1) * 100
        out.append((sc, r, cagr))
        print(f"{sc['name']:<26}{r['n']:>5}{r['win_rate']:>7.1f}%{r['final']:>12,.2f}"
              f"{r['ret']:>+8.2f}%{cagr:>+7.2f}%{r['mdd']:>8.2f}%")
    return out


def main():
    if not os.path.exists(CACHE):
        print(f"缺少信号缓存 {CACHE}，请先跑 bt_crosssec_sweep.py")
        return
    with open(CACHE, "rb") as f:
        payload = pickle.load(f)
    print(f"载入缓存：信号 {len(payload['sel'])} 条，"
          f"区间 {str(payload['start'])[:10]} ~ {payload['end']}")

    # ---- 内样本：选参 ----
    is_p = slice_payload(payload, end=SPLIT)
    is_res = run_set(is_p, "【内样本 IS】")

    valid = [(sc, r, c) for sc, r, c in is_res if r is not None]
    if not valid:
        print("内样本无成交，无法选参")
        return
    best_sc, best_r, best_cagr = max(valid, key=lambda x: x[1]["ret"])
    print(f"\n>>> 内样本最优：{best_sc['name']}  收益 {best_r['ret']:+.2f}%")

    # ---- 样本外：用 IS 最优参数 + 全参数对照 ----
    oos_p = slice_payload(payload, start=SPLIT + pd.Timedelta(days=1))
    oos_res = run_set(oos_p, "【样本外 OOS】")

    oos_map = {sc["name"]: (r, c) for sc, r, c in oos_res}
    r_oos, c_oos = oos_map.get(best_sc["name"], (None, 0.0))

    print("\n" + "=" * 104)
    print("样本外验证结论")
    print("=" * 104)
    print(f"内样本选出的最优参数：{best_sc['name']}")
    print(f"  IS  收益 {best_r['ret']:+8.2f}%   年化 {best_cagr:+7.2f}%   回撤 {best_r['mdd']:7.2f}%  笔数 {best_r['n']}")
    if r_oos is not None:
        dec = r_oos["ret"] - best_r["ret"]
        print(f"  OOS 收益 {r_oos['ret']:+8.2f}%   年化 {c_oos:+7.2f}%   回撤 {r_oos['mdd']:7.2f}%  笔数 {r_oos['n']}")
        print(f"  收益衰减 {dec:+.2f} 个百分点")
        if r_oos["ret"] > 0 and c_oos > 0:
            print(f"  ✅ 样本外仍为正收益（年化 {c_oos:+.2f}%），参数未完全过拟合")
        else:
            print(f"  ❌ 样本外转负（{r_oos['ret']:+.2f}%），内样本最优存在过拟合")
    else:
        print("  OOS 无成交")

    # 全参数在 OOS 的表现分布
    oos_valid = [(sc, r, c) for sc, r, c in oos_res if r is not None]
    if oos_valid:
        pos_cnt = sum(1 for _, r, _ in oos_valid if r["ret"] > 0)
        print(f"\n  参考：六组参数在 OOS 中 {pos_cnt}/{len(oos_valid)} 组为正收益")
        avg = sum(r["ret"] for _, r, _ in oos_valid) / len(oos_valid)
        print(f"  六组 OOS 平均收益 {avg:+.2f}%（衡量策略整体稳健性，非挑最优）")


if __name__ == "__main__":
    main()
