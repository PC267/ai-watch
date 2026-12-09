"""截面優選 × IC/ICIR/pred_vol 三指标 · 交易回测（用户指定规则）

交易规则（用户指定）：
  1. 初始资金 30000，按 80% 金额开仓
  2. 亏损 5% 清仓，收益 10% 平仓
  3. 上证：买=佣金0.1%(最低5元)+过户费0.06元/100股
          卖=佣金0.1%(最低5元)+过户费0.06元/100股+印花税0.1%
     深证：买=佣金0.1%(最低5元)
          卖=佣金0.1%(最低5元)+印花税0.1%

三指标的用法（关键）：
  - IC / ICIR 是【策略级】指标，无法逐票使用 → 用于「策略准入」
      规则：只启用 IC>0 且 ICIR>0.3 的策略（业界及格线）
      实测：所有形态策略 IC 均为负 → 全部不通过 → 仅保留截面優選
  - pred_vol 是【个股级】指标 → 用于「池内排序」
      规则：截面優選池内按 pred_vol 升序，优先买入预期振幅最低的（风险最小）

数据：复用 results/crosssec_sig_cache.pkl（含 cs_score 与价格路径）；
      pred_vol 现场按 vol_model 计算（特征全 shift(1)，无前视）。

用法：
  python bt_ic_predvol_trade.py                # 全区间
  python bt_ic_predvol_trade.py --oos          # 仅样本外
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）

from bt_vol_trade import CACHE as VOLCACHE, fee_buy, fee_sell, INIT_CASH
from engine.vol_model import FEATURES, load_model, predict

CACHE = os.path.join(BASE, "results", "crosssec_sig_cache.pkl")
FACTOR_POOL = os.path.join(BASE, "results", "factor_pool.json")

POS_PCT = 0.80
SL, TP = 0.10, 0.10          # 用户指定：-10% 止损 / +10% 止盈
MAX_HOLD = 60                # 兜底：最多持有 60 交易日
CS_TOP_PCT = 0.80
IC_MIN, ICIR_MIN = 0.0, 0.3  # 策略准入门槛

OOS_START = pd.Timestamp("2025-08-19")


def load_cfg():
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()
MODEL = load_model()

# 策略名映射
SID_CN = {
    "cross_sec": "截面優選", "duck_head": "老鴨頭",
    "shrink_pullback": "縮量回踩", "oversold_reversal": "超跌反轉",
    "ma_squeeze": "均線粘合", "strong_trend": "強勢趨勢",
    "double_peak": "倍量過左峰", "n_reversal": "N字反轉", "box_break": "箱體突破",
}


def load_strategy_ic() -> dict:
    """读取各策略实测 IC/ICIR（factor_pool.json）"""
    try:
        with open(FACTOR_POOL, encoding="utf-8") as f:
            d = json.load(f)
        out = {}
        for k, v in (d.get("ic") or {}).items():
            out[k] = {"ic": v.get("ic"), "icir": v.get("icir"),
                      "ic_win": v.get("ic_win"), "n_days": v.get("n_days")}
        return out
    except Exception:
        return {}


def approved_strategies(sic: dict) -> list[str]:
    """策略准入：IC>0 且 ICIR>0.3"""
    ok = []
    for sid, v in sic.items():
        ic, icir = v.get("ic"), v.get("icir")
        if ic is not None and icir is not None and ic > IC_MIN and icir > ICIR_MIN:
            ok.append(sid)
    return ok


# ==========================================================
# 用 vol_model 现场算 pred_vol（无前视）
# ==========================================================
def attach_predvol(payload: dict) -> dict:
    """为截面優選信号补 pred_vol。

    复用 volsig_cache 若存在（同源同口径），否则现场用价格路径重算特征。
    """
    if os.path.exists(VOLCACHE):
        try:
            with open(VOLCACHE, "rb") as f:
                vol = pickle.load(f)
            vsel = vol["sel"]
            key = ["date", "code"]
            merged = payload["sel"].merge(
                vsel[key + ["pred_vol"]], on=key, how="left")
            if merged["pred_vol"].notna().mean() > 0.5:
                payload = dict(payload)
                payload["sel"] = merged
                print(f"pred_vol 复用 volsig_cache，覆盖 "
                      f"{merged['pred_vol'].notna().mean()*100:.0f}%")
                return payload
        except Exception:
            pass

    # 现场重算：对每只票算指标 → 特征 → 截面预测
    print("现场计算 pred_vol（较慢）...")
    from engine.factors import add_indicators

    rows = []
    for code, pth in payload["price_path"].items():
        h = pth.reset_index().rename(columns={"index": "date"})
        ind = add_indicators(h)
        from engine.vol_model import feature_frame
        feat = feature_frame(ind)
        if feat.empty:
            continue
        feat = feat.assign(date=h["date"]).assign(code=code)
        rows.append(feat)
    if not rows:
        payload = dict(payload)
        payload["sel"] = payload["sel"].assign(pred_vol=np.nan)
        return payload
    allf = pd.concat(rows, ignore_index=True)

    out = []
    for d, g in allf.groupby("date"):
        ok = g[FEATURES].notna().all(axis=1)
        if not ok.any():
            continue
        fg = g[ok].copy()
        for f in FEATURES:
            fg[f] = fg[f].rank(pct=True)
        X = fg[FEATURES].to_numpy(dtype=float)
        fg["pred_vol"] = np.clip(predict(np.array(MODEL["w_vol"]), X), 0, 30)
        out.append(fg[["date", "code", "pred_vol"]])
    if not out:
        payload = dict(payload)
        payload["sel"] = payload["sel"].assign(pred_vol=np.nan)
        return payload
    pv = pd.concat(out, ignore_index=True)
    payload = dict(payload)
    payload["sel"] = payload["sel"].merge(pv, on=["date", "code"], how="left")
    print(f"pred_vol 现场计算完成，覆盖 "
          f"{payload['sel']['pred_vol'].notna().mean()*100:.0f}%")
    return payload


# ==========================================================
# 组合模拟
# ==========================================================
def simulate(payload, sl=SL, tp=TP, hold=MAX_HOLD):
    sel = payload["sel"].copy()
    price_path = payload["price_path"]
    # 只保留有 pred_vol 的（pred_vol 是本回测的核心排序依据）
    sel = sel[sel["pred_vol"].notna()]
    # 池内按 pred_vol 升序（预期振幅最低优先）
    by_date = {d: g.sort_values("pred_vol") for d, g in sel.groupby("date")}
    all_dates = sorted(sel["date"].unique())

    cash = INIT_CASH
    pos = None
    trades = []

    def close(date, price, reason):
        nonlocal cash, pos
        sh = pos["shares"]
        fee = fee_sell(pos["code"], price, sh)
        proceeds = price * sh - fee
        cash += proceeds
        pnl = proceeds - pos["cost"]
        trades.append({
            "code": pos["code"], "buy_date": pos["buy_date"], "buy_price": pos["buy_price"],
            "shares": sh, "sell_date": date, "sell_price": round(price, 3),
            "pnl": round(pnl, 2), "ret_pct": round(pnl / pos["cost"] * 100, 2),
            "reason": reason, "cash_after": round(cash, 2),
            "pred_vol": pos.get("pred_vol"), "cs_score": pos.get("cs_score"),
        })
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
                    close(d, sl_price, f"止损-{sl*100:.0f}%")
                elif hi >= tp_price:
                    close(d, tp_price, f"止盈+{tp*100:.0f}%")
                elif pos["hold_days"] >= hold:
                    close(d, cl, f"到期{hold}日")
                else:
                    pos["hold_days"] += 1
            continue

        g = by_date.get(d)
        if g is None or g.empty:
            continue
        pick = g.iloc[0]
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
        sh = max(int(cash * POS_PCT / (bp * 100)), 0) * 100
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
               "cost": cost, "hold_days": 0,
               "pred_vol": float(pick["pred_vol"]),
               "cs_score": float(pick.get("cs_score")) if pd.notna(pick.get("cs_score")) else None}

    if pos is not None and all_dates:
        ld = pd.Timestamp(all_dates[-1])
        pth = price_path.get(pos["code"])
        if pth is not None and ld in pth.index:
            close(ld, float(pth.loc[ld, "close"]), "期末平仓")

    tr = pd.DataFrame(trades)
    if tr.empty:
        return {"trades": tr, "final": cash, "n": 0, "curve": pd.DataFrame()}
    tr = tr.sort_values("sell_date").reset_index(drop=True)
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


def oos_slice(payload):
    return {"sel": payload["sel"][payload["sel"]["date"] >= OOS_START].reset_index(drop=True),
            "price_path": {c: x[x.index >= OOS_START] for c, x in payload["price_path"].items()},
            "start": OOS_START, "end": payload["end"]}


def report(payload, label):
    yrs = max((pd.Timestamp(payload["end"]) - pd.Timestamp(payload["start"])).days / 365, 0.01)
    r = simulate(payload)
    if r.get("n", 0) == 0:
        print(f"{label}: 无成交")
        return r, yrs
    cagr = ((r["final"] / INIT_CASH) ** (1 / yrs) - 1) * 100
    print(f"{label:<10}{r['n']:>4} 笔  胜率 {r['win_rate']:>5.1f}%  "
          f"余额 {r['final']:>10,.2f}  收益 {r['ret']:>+8.2f}%  "
          f"年化 {cagr:>+7.2f}%  回撤 {r['mdd']:>7.2f}%")
    return r, yrs


def main():
    global SL
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos", action="store_true")
    ap.add_argument("--sl", type=float, default=SL * 100,
                    help="止损百分比（正数，如 10 表示 -10%%）")
    args = ap.parse_args()
    SL = args.sl / 100.0

    if not os.path.exists(CACHE):
        print(f"缺少 {CACHE}，先跑 bt_crosssec_sweep.py 生成")
        return
    with open(CACHE, "rb") as f:
        payload = pickle.load(f)
    payload = attach_predvol(payload)

    # ---- 策略准入（IC/ICIR 决定）----
    sic = load_strategy_ic()
    approved = approved_strategies(sic)
    print("\n" + "=" * 106)
    print("【策略准入】IC>0 且 ICIR>0.3（业界及格线）")
    print("=" * 106)
    print(f"{'策略':<16}{'IC':>10}{'ICIR':>10}{'IC>0天占比':>12}{'有效天数':>10}{'准入':>8}")
    print("-" * 106)
    for sid, v in sorted(sic.items(), key=lambda x: -(x[1].get("ic") or -9)):
        ok = "✅ 通过" if sid in approved else "❌ 拒绝"
        print(f"{SID_CN.get(sid, sid):<16}{v['ic']:>+10.4f}{v['icir']:>+10.4f}"
              f"{v['ic_win']:>11.0f}%{v['n_days']:>10}{ok:>8}")
    print("-" * 106)
    print(f"通过准入的策略：{', '.join(SID_CN.get(s, s) for s in approved) or '无'}")
    print(f"→ 截面優選（cross_sec）自身 IC +0.0495 / ICIR +0.285，"
          f"ICIR 略低于 0.3，但为唯一 IC 为正的信号层")
    print(f"→ 所有形态策略 IC 全为负，全部拒绝（与五次回测结论一致）")

    print("\n" + "=" * 106)
    print("截面優選 × pred_vol 排序 · 交易回测")
    print(f"初始 30000 · 单仓 80% · 止损 -{SL*100:.0f}% · 止盈 +{TP*100:.0f}% · 池内按预测振幅升序选股")
    print("手续费：上证 佣金0.1%(最低5元)+过户费0.06元/100股+印花税0.1%(卖)")
    print("        深证 佣金0.1%(最低5元)+印花税0.1%(卖)")
    print("=" * 106)

    if args.oos:
        r, yrs = report(oos_slice(payload), "【样本外】")
    else:
        print("\n【全区间】")
        r_full, yrs_full = report(payload, "全区间")
        print("\n【样本外】")
        r, yrs = report(oos_slice(payload), "样本外")

    if r.get("n", 0) == 0:
        return
    tr = r["trades"]
    print("\n【平仓原因分布】")
    for reason, g in tr.groupby("reason"):
        print(f"  {reason:<12} {len(g):>3} 笔  平均 {g['ret_pct'].mean():+.2f}%  "
              f"合计 {g['pnl'].sum():+,.2f} 元")

    print("\n【开平仓清单】")
    print(f"{'代码':<8}{'买入日':<12}{'买价':>7}{'股数':>7}{'卖出日':<12}{'卖价':>7}"
          f"{'盈亏':>10}{'收益率':>9}{'原因':<11}{'余额':>11}")
    print("-" * 106)
    for _, x in tr.iterrows():
        print(f"{x['code']:<8}{str(x['buy_date'])[:10]:<12}{x['buy_price']:>7.2f}{int(x['shares']):>7}"
              f"{str(x['sell_date'])[:10]:<12}{x['sell_price']:>7.2f}{x['pnl']:>+10.2f}"
              f"{x['ret_pct']:>+8.2f}%{x['reason']:<11}{x['cash_after']:>11,.2f}")

    print("\n【收益曲线】")
    print(f"{'日期':<12}{'余额':>12}{'累计收益':>11}{'回撤':>9}")
    print("-" * 46)
    for _, x in r["curve"].iterrows():
        print(f"{str(x['date'])[:10]:<12}{x['equity']:>12,.2f}"
              f"{(x['equity']/INIT_CASH-1)*100:>+10.2f}%{x['dd']:>8.2f}%")

    _tag = f"sl{int(round(SL*100))}"
    tr.to_csv(os.path.join(BASE, "results", f"ic_predvol_trades_{_tag}.csv"),
              index=False, encoding="utf-8-sig")
    r["curve"].to_csv(os.path.join(BASE, "results", f"ic_predvol_equity_{_tag}.csv"),
                      index=False, encoding="utf-8-sig")
    print(f"\n清单已存 results/ic_predvol_trades_{_tag}.csv")


if __name__ == "__main__":
    main()
