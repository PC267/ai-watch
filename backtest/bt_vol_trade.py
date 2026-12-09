"""截面優選 × 波动率过滤 · 交易回测

核心思路（针对前面证伪的痛点）：
  之前纯截面優選 + 固定 -5%/-10% 止损在样本外全亏，主因是
  「低波动回踩股被正常日内振幅扫出止损」。
  波动率模型唯一站得住的能力是预测次日振幅（IC 0.656）。
  本回测用它做两件事：
    1) 波动率过滤：只买预测振幅低的票（避开大波动，减少被扫）
    2) 动态止损：止损宽度 = k × 预测振幅，而非固定百分比

策略变体：
  A 基准     ：截面優選，固定 SL-10 / TP+20 / H40（复刻上一轮最优，作为对照）
  B 波动过滤 ：截面優選 + 只买 pred_vol ≤ 当日截面中位数，固定 SL-10
  C 动态止损 ：截面優選 + 止损 = -2×pred_vol（下限-5%，上限-15%），TP = +2×SL
  D 组合     ：波动过滤 + 动态止损 + 持40日

预测无前视说明：
  feature_frame 全部特征 shift(1)，预测仅用 T 日及之前数据 → 预测 T+1 振幅，
  对应 T+1 开盘买入，属可交易信号。

用法：
  python bt_vol_trade.py            # 全区间
  python bt_vol_trade.py --oos      # 只跑样本外（2025-08-19 起）
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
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

from data.tdx_local import read_codes, list_codes  # noqa: E402
from engine.factors import add_indicators  # noqa: E402
from engine.strategies import run_strategies  # noqa: E402
from engine.cross_sec import cross_section_score  # noqa: E402
from engine.vol_model import FEATURES, feature_frame, load_model, predict  # noqa: E402

CS_TOP_PCT = 0.80
START_IDX = 120
CACHE = os.path.join(BASE, "results", "volsig_cache.pkl")

INIT_CASH = 30000.0
POS_PCT = 0.80
COMMISSION = 0.001
COMMISSION_MIN = 5.0
TRANSFER_FEE_PER_SHARE = 0.06 / 100
STAMP_TAX = 0.001

OOS_START = pd.Timestamp("2025-08-19")


def load_cfg():
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()
MODEL = load_model()


def is_sh(code):
    return str(code).zfill(6).startswith("6")


# ==========================================================
# 信号 + 波动率特征（一次回放，缓存）
# ==========================================================
def sim_one(args):
    code, hist, strategies, start_date = args
    if hist is None or len(hist) < START_IDX + 45:
        return []
    hist = hist.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    if start_date is not None:
        hist = hist[hist["date"] >= start_date].reset_index(drop=True)
        if len(hist) < START_IDX + 45:
            return []

    ind = add_indicators(hist)
    feat = feature_frame(ind)          # 全部 shift(1)，无前视
    closes = hist["close"].to_numpy(dtype=float)
    dates = hist["date"].to_numpy()
    n = len(hist)

    recs = []
    for i in range(START_IDX, n - 2):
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
        ma60 = last.get("ma60")
        try:
            ma60 = float(ma60)
        except Exception:
            ma60 = np.nan
        rec = {
            "date": dates[i], "code": code, "hit": 1 if hits else 0,
            "atr_pct": last.get("atr_pct") if pd.notna(last.get("atr_pct")) else np.nan,
            "rsi14": last.get("rsi14") if pd.notna(last.get("rsi14")) else np.nan,
            "p_ma60": (pc / ma60 - 1) * 100 if ma60 and ma60 > 0 else np.nan,
            "ma60_slope": last.get("ma60_slope") if pd.notna(last.get("ma60_slope")) else np.nan,
            "vol_ratio": last.get("vol_ratio") if pd.notna(last.get("vol_ratio")) else np.nan,
            "ret20": last.get("ret20") if pd.notna(last.get("ret20")) else np.nan,
        }
        # 波动率特征（供预测）
        if i < len(feat):
            for f in FEATURES:
                rec[f] = feat.iloc[i][f] if f in feat.columns else np.nan
        else:
            for f in FEATURES:
                rec[f] = np.nan
        recs.append(rec)
    return recs


def build_cache(sample, days, workers):
    t0 = time.time()
    allc = [c for c in (list_codes("sh", "day") + list_codes("sz", "day"))
            if c[:2] in ("60", "00", "30")]
    allc = sorted(set(allc))
    step = max(1, len(allc) // sample)
    codes = allc[::step][:sample]
    print(f"vipdoc {len(allc)} 只 → 取样 {len(codes)} 只")

    hist_map = read_codes(codes, "day")
    print(f"日线就绪 {len(hist_map)} 只")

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
    start_date = ref_d.iloc[max(0, len(ref_d) - days)]
    print(f"统一区间 {str(start_date)[:10]} ~ {main_end}，有效 {len(kept)} 只")

    strategies = CFG.get("strategies", [])
    jobs = [(c, h, strategies, start_date) for c, h in kept.items()]
    recs = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        done = 0
        for part in ex.map(sim_one, jobs):
            recs.extend(part)
            done += 1
            if done % 50 == 0:
                print(f"  回放 {done}/{len(jobs)}")
    df = pd.DataFrame(recs)
    df["date"] = pd.to_datetime(df["date"])

    print("截面打分 + 波动率预测 ...")
    df["cs_score"] = np.nan
    df["pred_vol"] = np.nan
    for d, g in df.groupby("date"):
        panel = g[["code", "atr_pct", "rsi14", "p_ma60",
                   "ma60_slope", "vol_ratio", "ret20"]].copy()
        cs = cross_section_score(panel)
        df.loc[g.index, "cs_score"] = g["code"].map(dict(zip(cs["code"], cs["cs_score"])))
        # 波动率预测（截面 rank 标准化后线性预测）
        fg = g.copy()
        ok = fg[FEATURES].notna().all(axis=1)
        if ok.any():
            fg2 = fg[ok].copy()
            for f in FEATURES:
                fg2[f] = fg2[f].rank(pct=True)
            X = fg2[FEATURES].to_numpy(dtype=float)
            pv = predict(np.array(MODEL["w_vol"]), X)
            df.loc[fg2.index, "pred_vol"] = np.clip(pv, 0, 30)

    df["cs_cut"] = df.groupby("date")["cs_score"].transform(lambda s: np.nanquantile(s, CS_TOP_PCT))
    df["vol_med"] = df.groupby("date")["pred_vol"].transform("median")
    sel = df[(df["hit"] == 0) & (df["cs_score"] >= df["cs_cut"])].copy()

    price_path = {}
    for c, h in kept.items():
        h2 = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
        h2 = h2[h2["date"] >= start_date].reset_index(drop=True)
        price_path[c] = h2.set_index("date")[["open", "high", "low", "close"]]

    payload = {"sel": sel[["date", "code", "cs_score", "pred_vol", "vol_med"]].copy(),
               "price_path": price_path, "start": start_date, "end": main_end}
    with open(CACHE, "wb") as f:
        pickle.dump(payload, f)
    print(f"信号 {len(sel)} 条（含 pred_vol），缓存 {CACHE}，耗时 {time.time()-t0:.0f}s")
    return payload


# ==========================================================
# 手续费
# ==========================================================
def fee_buy(code, price, shares):
    amt = price * shares
    return max(amt * COMMISSION, COMMISSION_MIN) + (
        shares * TRANSFER_FEE_PER_SHARE if is_sh(code) else 0.0)


def fee_sell(code, price, shares):
    amt = price * shares
    return max(amt * COMMISSION, COMMISSION_MIN) + (
        shares * TRANSFER_FEE_PER_SHARE if is_sh(code) else 0.0) + amt * STAMP_TAX


def buy_shares(cash, price):
    return max(int(cash * POS_PCT / (price * 100)), 0) * 100


# ==========================================================
# 组合模拟
# ==========================================================
def simulate(payload, variant, sl=0.10, tp=0.20, hold=40, cool=5):
    sel = payload["sel"]
    price_path = payload["price_path"]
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
                       "pred_vol": pos.get("pred_vol")})
        cooldown[pos["code"]] = pd.Timestamp(date)
        pos = None

    for d in all_dates:
        if pos is not None:
            pth = price_path.get(pos["code"])
            if pth is not None and d in pth.index:
                row = pth.loc[d]
                lo, hi, cl = float(row["low"]), float(row["high"]), float(row["close"])
                sl_price = pos["buy_price"] * (1 - pos["sl_pct"])
                tp_price = pos["buy_price"] * (1 + pos["tp_pct"])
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

        # 波动过滤（变体 B/D）
        if variant in ("B", "D"):
            g = g[g["pred_vol"].notna()]
            if g.empty:
                continue
            g = g[g["pred_vol"] <= g["vol_med"].iloc[0]]
            if g.empty:
                continue

        pick = None
        for _, cand in g.iterrows():
            le = cooldown.get(cand["code"])
            if le is not None and (d - le).days < cool:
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
        sh = buy_shares(cash, bp)
        if sh <= 0:
            continue
        cost = bp * sh + fee_buy(code, bp, sh)
        if cost > cash:
            sh -= 100
            if sh <= 0:
                continue
            cost = bp * sh + fee_buy(code, bp, sh)
        cash -= cost

        # 动态止损（变体 C/D）：止损 = k × 预测振幅
        pv = pick.get("pred_vol")
        if variant in ("C", "D") and pd.notna(pv):
            sl_pct = float(np.clip(2.0 * float(pv) / 100, 0.05, 0.15))
            tp_pct = min(sl_pct * 2, 0.40)
        else:
            sl_pct, tp_pct = sl, tp

        pos = {"code": code, "buy_date": bd, "buy_price": bp, "shares": sh,
               "cost": cost, "hold_days": 0, "sl_pct": sl_pct, "tp_pct": tp_pct,
               "pred_vol": float(pv) if pd.notna(pv) else None}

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=800)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--oos", action="store_true", help="只跑样本外 2025-08-19 起")
    args = ap.parse_args()

    if args.reuse and os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            payload = pickle.load(f)
        print(f"复用缓存：{len(payload['sel'])} 条")
    else:
        payload = build_cache(args.sample, args.days, args.workers)

    def run_and_print(p, label):
        yrs = max((pd.Timestamp(p["end"]) - pd.Timestamp(p["start"])).days / 365, 0.01)
        print("\n" + "=" * 100)
        print(f"{label}  {str(p['start'])[:10]} ~ {str(p['end'])[:10]}（{yrs:.2f} 年）· 信号 {len(p['sel'])} 条")
        print("=" * 100)
        print(f"{'变体':<34}{'笔数':>5}{'胜率':>8}{'期末余额':>12}{'总收益':>9}{'年化':>8}{'回撤':>9}")
        print("-" * 100)
        res = {}
        variants = [
            ("A 基准 固定SL-10/TP+20/H40", "A"),
            ("B 波动过滤(≤中位) + SL-10", "B"),
            ("C 动态止损 -2×pred_vol", "C"),
            ("D 过滤 + 动态止损 + H40", "D"),
        ]
        for name, v in variants:
            r = simulate(p, v)
            res[v] = r
            if r.get("n", 0) == 0:
                print(f"{name:<34}{0:>5}")
                continue
            cagr = ((r["final"] / INIT_CASH) ** (1 / yrs) - 1) * 100
            print(f"{name:<34}{r['n']:>5}{r['win_rate']:>7.1f}%{r['final']:>12,.2f}"
                  f"{r['ret']:>+8.2f}%{cagr:>+7.2f}%{r['mdd']:>8.2f}%")
        return res, yrs

    if args.oos:
        op = {"sel": payload["sel"][payload["sel"]["date"] >= OOS_START].reset_index(drop=True),
              "price_path": {c: df[df.index >= OOS_START] for c, df in payload["price_path"].items()},
              "start": OOS_START, "end": payload["end"]}
        res, yrs = run_and_print(op, "【样本外 OOS】")
    else:
        res_full, yrs_full = run_and_print(payload, "【全区间】")
        op = {"sel": payload["sel"][payload["sel"]["date"] >= OOS_START].reset_index(drop=True),
              "price_path": {c: df[df.index >= OOS_START] for c, df in payload["price_path"].items()},
              "start": OOS_START, "end": payload["end"]}
        res, yrs = run_and_print(op, "【样本外 OOS】")

    # 最优变体明细（按 OOS 收益）
    valid = [(v, r) for v, r in res.items() if r.get("n", 0) > 0]
    if valid:
        bv, br = max(valid, key=lambda x: x[1]["ret"])
        print("\n" + "=" * 100)
        print(f"OOS 最优变体 {bv}：收益 {br['ret']:+.2f}%  年化 {((br['final']/INIT_CASH)**(1/yrs)-1)*100:+.2f}%  "
              f"回撤 {br['mdd']:.2f}%  笔数 {br['n']}  胜率 {br['win_rate']:.1f}%")
        print("=" * 100)
        print("\n【平仓原因】")
        for reason, g in br["trades"].groupby("reason"):
            print(f"  {reason:<10} {len(g):>3} 笔  平均 {g['ret_pct'].mean():+.2f}%  合计 {g['pnl'].sum():+,.2f}")
        print("\n【开平仓清单】")
        print(f"{'代码':<8}{'买入日':<12}{'买价':>7}{'股数':>7}{'卖出日':<12}{'卖价':>7}"
              f"{'盈亏':>10}{'收益率':>9}{'原因':<10}{'余额':>11}")
        print("-" * 100)
        for _, x in br["trades"].iterrows():
            print(f"{x['code']:<8}{str(x['buy_date'])[:10]:<12}{x['buy_price']:>7.2f}{int(x['shares']):>7}"
                  f"{str(x['sell_date'])[:10]:<12}{x['sell_price']:>7.2f}{x['pnl']:>+10.2f}"
                  f"{x['ret_pct']:>+8.2f}%{x['reason']:<10}{x['cash_after']:>11,.2f}")
        br["trades"].to_csv(os.path.join(BASE, "results", "vol_trades.csv"),
                            index=False, encoding="utf-8-sig")
        print(f"\n清单已存 results/vol_trades.csv")


if __name__ == "__main__":
    main()
