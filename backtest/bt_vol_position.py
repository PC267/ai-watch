"""截面優選 × 波动率仓位管理 · 交易回测

思路：波动率模型不预测方向，只预测风险大小。
      用它动态调仓位（波动大 → 小仓/空仓，波动小 → 满仓），
      这是波动率模型唯一说得通的交易用法。

基准交易规则（沿用样本外验证最优）：
  固定止损 -10% / 止盈 +20% / 最长持有 40 日 / 同票冷却 5 日
  初始 30000，T+1 开盘买入，单仓

仓位变体：
  P0 固定仓位 80%（对照）
  P1 三档：低波(≤30分位) 80% / 中波(30~70) 50% / 高波(>70) 不买
  P2 连续：仓位 = 80% × (1 - pred_vol 当日截面分位)
  P3 反波动三档：低波 100% / 中波 60% / 高波 30%
  P4 五档：≤20%→90 / ≤40→75 / ≤60→55 / ≤80→35 / >80→0

数据：复用 results/volsig_cache.pkl（bt_vol_trade.py 生成，含 pred_vol）
用法：python bt_vol_position.py [--oos]
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

from bt_vol_trade import (  # noqa: E402
    CACHE, INIT_CASH, OOS_START, fee_buy, fee_sell,
)

SL, TP, HOLD, COOL = 0.10, 0.20, 40, 5


def pos_pct_P0(p: float) -> float:
    return 0.80


def pos_pct_P1(p: float) -> float:
    if p <= 0.30:
        return 0.80
    if p <= 0.70:
        return 0.50
    return 0.0


def pos_pct_P2(p: float) -> float:
    return max(0.0, 0.80 * (1.0 - p))


def pos_pct_P3(p: float) -> float:
    if p <= 0.30:
        return 1.00
    if p <= 0.70:
        return 0.60
    return 0.30


def pos_pct_P4(p: float) -> float:
    if p <= 0.20:
        return 0.90
    if p <= 0.40:
        return 0.75
    if p <= 0.60:
        return 0.55
    if p <= 0.80:
        return 0.35
    return 0.0


VARIANTS = [
    ("P0 固定 80%", pos_pct_P0),
    ("P1 三档 80/50/0", pos_pct_P1),
    ("P2 连续 80×(1-分位)", pos_pct_P2),
    ("P3 三档 100/60/30", pos_pct_P3),
    ("P4 五档 90/75/55/35/0", pos_pct_P4),
]


def simulate(payload, pos_fn, sl=SL, tp=TP, hold=HOLD, cool=COOL):
    sel = payload["sel"]
    price_path = payload["price_path"]
    # 每日计算 pred_vol 分位（截面内，作为仓位依据）
    sel = sel.copy()
    sel["vol_pctile"] = sel.groupby("date")["pred_vol"].rank(pct=True)
    by_date = {d: g.sort_values("cs_score", ascending=False)
               for d, g in sel.groupby("date")}
    all_dates = sorted(sel["date"].unique())

    cash = INIT_CASH
    pos = None
    cooldown = {}
    trades = []

    def close(date, price, reason):
        nonlocal cash, pos
        sh = pos["shares"]
        fee = fee_sell(pos["code"], price, sh)
        proceeds = price * sh - fee
        cash += proceeds
        pnl = proceeds - pos["cost"]
        trades.append({"code": pos["code"], "buy_date": pos["buy_date"],
                       "buy_price": pos["buy_price"], "shares": sh, "sell_date": date,
                       "sell_price": round(price, 3), "pnl": round(pnl, 2),
                       "ret_pct": round(pnl / pos["cost"] * 100, 2),
                       "reason": reason, "cash_after": round(cash, 2),
                       "pos_pct": round(pos["pos_pct"] * 100, 1),
                       "pred_vol": pos.get("pred_vol")})
        cooldown[pos["code"]] = pd.Timestamp(date)
        pos = None

    for d in all_dates:
        if pos is not None:
            pth = price_path.get(pos["code"])
            if pth is not None and d in pth.index:
                row = pth.loc[d]
                lo, hi, cl = float(row["low"]), float(row["high"]), float(row["close"])
                sl_price = pos["buy_price"] * (1 - sl)
                tp_price = pos["buy_price"] * (1 + tp)
                if lo <= sl_price:
                    close(d, sl_price, "止损")
                elif hi >= tp_price:
                    close(d, tp_price, "止盈")
                elif pos["hold_days"] >= hold:
                    close(d, cl, f"到期{hold}日")
                else:
                    pos["hold_days"] += 1
            continue

        g = by_date.get(d)
        if g is None or g.empty:
            continue

        pick = None
        for _, cand in g.iterrows():
            le = cooldown.get(cand["code"])
            if le is not None and (d - le).days < cool:
                continue
            if pd.isna(cand["vol_pctile"]):
                continue
            # 按波动分位决定仓位；为 0 则该票跳过，尝试下一只
            if pos_fn(float(cand["vol_pctile"])) <= 0:
                continue
            pick = cand
            break
        if pick is None:
            continue

        code = pick["code"]
        pth = price_path.get(code)
        if pth is None:
            continue
        fut = pth.index[pth.index > d]
        if len(fut) == 0:
            continue
        bd = fut[0]
        bp = float(pth.loc[bd, "open"])
        if bp <= 0:
            continue

        pct = pos_fn(float(pick["vol_pctile"]))
        # 用该比例买入（不低于 1 手）
        lots = int(cash * pct / (bp * 100))
        sh = max(lots, 0) * 100
        if sh <= 0:
            continue
        cost = bp * sh + fee_buy(code, bp, sh)
        if cost > cash:
            sh -= 100
            if sh <= 0:
                continue
            cost = bp * sh + fee_buy(code, bp, sh)
        cash -= cost
        pos = {"code": code, "buy_date": bd, "buy_price": bp, "shares": sh,
               "cost": cost, "hold_days": 0, "pos_pct": pct,
               "pred_vol": float(pick["pred_vol"]) if pd.notna(pick["pred_vol"]) else None}

    if pos is not None and all_dates:
        ld = pd.Timestamp(all_dates[-1])
        pth = price_path.get(pos["code"])
        if pth is not None and ld in pth.index:
            close(ld, float(pth.loc[ld, "close"]), "期末平仓")

    tr = pd.DataFrame(trades)
    if tr.empty:
        return {"trades": tr, "final": cash, "n": 0}
    curve = pd.concat([
        pd.DataFrame([{"date": pd.Timestamp(all_dates[0]), "equity": INIT_CASH}]),
        tr[["sell_date", "cash_after"]].rename(
            columns={"sell_date": "date", "cash_after": "equity"}),
    ]).assign(date=lambda x: pd.to_datetime(x["date"])).sort_values("date").reset_index(drop=True)
    curve["peak"] = curve["equity"].cummax()
    curve["dd"] = (curve["equity"] / curve["peak"] - 1) * 100
    wins = tr[tr["pnl"] > 0]
    return {"trades": tr, "final": cash, "curve": curve, "n": len(tr),
            "win_rate": len(wins) / len(tr) * 100,
            "ret": (cash / INIT_CASH - 1) * 100, "mdd": curve["dd"].min()}


def run_and_print(payload, label):
    yrs = max((pd.Timestamp(payload["end"]) - pd.Timestamp(payload["start"])).days / 365, 0.01)
    print("\n" + "=" * 104)
    print(f"{label}  {str(payload['start'])[:10]} ~ {str(payload['end'])[:10]}"
          f"（{yrs:.2f} 年）· 信号 {len(payload['sel'])} 条")
    print("=" * 104)
    print(f"{'仓位变体':<26}{'笔数':>5}{'胜率':>8}{'期末余额':>12}{'总收益':>10}{'年化':>9}{'回撤':>9}")
    print("-" * 104)
    res = {}
    for name, fn in VARIANTS:
        r = simulate(payload, fn)
        res[name] = r
        if r.get("n", 0) == 0:
            print(f"{name:<26}{0:>5}")
            continue
        cagr = ((r["final"] / INIT_CASH) ** (1 / yrs) - 1) * 100
        print(f"{name:<26}{r['n']:>5}{r['win_rate']:>7.1f}%{r['final']:>12,.2f}"
              f"{r['ret']:>+9.2f}%{cagr:>+8.2f}%{r['mdd']:>8.2f}%")
    return res, yrs


def oos_slice(payload):
    return {"sel": payload["sel"][payload["sel"]["date"] >= OOS_START].reset_index(drop=True),
            "price_path": {c: df[df.index >= OOS_START] for c, df in payload["price_path"].items()},
            "start": OOS_START, "end": payload["end"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(CACHE):
        print(f"缺少缓存 {CACHE}，先跑 bt_vol_trade.py")
        return
    with open(CACHE, "rb") as f:
        payload = pickle.load(f)
    print(f"载入缓存：{len(payload['sel'])} 条，{str(payload['start'])[:10]} ~ {payload['end']}")

    pos_pct_P0.__name__  # noqa
    if args.oos:
        res, yrs = run_and_print(oos_slice(payload), "【样本外 OOS】")
    else:
        run_and_print(payload, "【全区间】")
        res, yrs = run_and_print(oos_slice(payload), "【样本外 OOS】")

    valid = [(n, r) for n, r in res.items() if r.get("n", 0) > 0]
    if valid:
        bn, br = max(valid, key=lambda x: x[1]["ret"])
        print("\n" + "=" * 104)
        print(f"OOS 最优仓位变体：{bn}")
        print(f"  收益 {br['ret']:+.2f}%  年化 {((br['final']/INIT_CASH)**(1/yrs)-1)*100:+.2f}%  "
              f"回撤 {br['mdd']:.2f}%  笔数 {br['n']}  胜率 {br['win_rate']:.1f}%")
        print("=" * 104)
        print("\n【平仓原因】")
        for reason, g in br["trades"].groupby("reason"):
            print(f"  {reason:<10} {len(g):>3} 笔  平均 {g['ret_pct'].mean():+.2f}%  合计 {g['pnl'].sum():+,.2f}")
        print("\n【开平仓清单】")
        print(f"{'代码':<8}{'买入日':<12}{'仓位%':>6}{'买价':>7}{'股数':>7}{'卖出日':<12}"
              f"{'卖价':>7}{'盈亏':>10}{'收益率':>9}{'原因':<10}{'余额':>11}")
        print("-" * 104)
        for _, x in br["trades"].iterrows():
            print(f"{x['code']:<8}{str(x['buy_date'])[:10]:<12}{x['pos_pct']:>6.0f}"
                  f"{x['buy_price']:>7.2f}{int(x['shares']):>7}{str(x['sell_date'])[:10]:<12}"
                  f"{x['sell_price']:>7.2f}{x['pnl']:>+10.2f}{x['ret_pct']:>+8.2f}%"
                  f"{x['reason']:<10}{x['cash_after']:>11,.2f}")
        print("\n【收益曲线】")
        print(f"{'日期':<12}{'余额':>12}{'累计':>9}{'回撤':>9}")
        print("-" * 44)
        for _, x in br["curve"].iterrows():
            print(f"{str(x['date'])[:10]:<12}{x['equity']:>12,.2f}"
                  f"{(x['equity']/INIT_CASH-1)*100:>+8.2f}%{x['dd']:>8.2f}%")
        br["trades"].to_csv(os.path.join(BASE, "results", "volpos_trades.csv"),
                            index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
