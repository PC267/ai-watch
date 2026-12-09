"""高位高波动池 × 波动率优选 × 多仓分散 · 交易回测

针对前四轮回测的结论做的改进：
  1) 换标的池：不再用「截面優選（低波回踩）」，改为「高位 + 高波动活跃股」，
     振幅分布宽（3%~15%），波动率模型才有的选、有调整空间
  2) 放弃单仓：30000 元分散到 5 只（每只 6000 元 = 20%），降组合波动
  3) 池内选股：在「高波动股」里挑**预测振幅相对最低**的那几只
     （逻辑：同属活跃股，谁明天更可能安静，谁的风险收益比更好）

标的池定义（T 日收盘）：
  高位：收盘价处于 60 日 [最低, 最高] 区间的 ≥ 70% 位置
  高波动：20 日平均振幅 ≥ 当日全市场截面的 50 分位（剔除明显呆滞股）
  流动性：成交额 ≥ 3000 万、价格 ≥ 2 元（避免僵尸股）

选股：池内按 pred_vol 升序取前 5 只（预测最安静的活跃股）

交易：
  初始 30000，最多 5 仓，每仓 30000/5 = 6000 元（20%）
  T 日收盘出信号 → T+1 开盘买入
  止损 -10% / 止盈 +20% / 最长持有 40 日
  同票冷却 5 日
  手续费：佣金 0.1%(最低5) + 上证过户费 0.06元/100股 + 印花税 0.1%(卖出)

用法：
  python bt_highvol_trade.py                 # 全区间 + 样本外
  python bt_highvol_trade.py --single        # 对照：同池单仓 80%
"""
from __future__ import annotations

import argparse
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
from engine.vol_model import FEATURES, feature_frame, load_model, predict  # noqa: E402

CACHE = os.path.join(BASE, "results", "highvol_cache.pkl")

INIT_CASH = 30000.0
N_SLOTS = 5                 # 同时最多持仓数
POS_PCT = 1.0 / N_SLOTS     # 每仓 20%（共 80% 上限）
SL, TP, HOLD, COOL = 0.10, 0.20, 40, 5

HIGH_POS_MIN = 0.70         # 60日区间位置 ≥ 70%
VOL20_MIN_PCT = 0.50        # 20日均振幅 ≥ 当日截面 50 分位
MIN_AMOUNT = 3e7            # 成交额 ≥ 3000万
MIN_PRICE = 2.0
START_IDX = 70

OOS_START = pd.Timestamp("2025-08-19")


def load_cfg():
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()
MODEL = load_model()


def is_sh(code):
    return str(code).zfill(6).startswith("6")


# ==========================================================
# 逐日特征（高位/波动位置 + 波动率预测特征）
# ==========================================================
def sim_one(args):
    code, hist, start_date = args
    if hist is None or len(hist) < START_IDX + 50:
        return []
    hist = hist.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    if start_date is not None:
        hist = hist[hist["date"] >= start_date].reset_index(drop=True)
        if len(hist) < START_IDX + 50:
            return []

    ind = add_indicators(hist)
    feat = feature_frame(ind)
    closes = hist["close"].to_numpy(dtype=float)
    amounts = hist["amount"].to_numpy(dtype=float)
    dates = hist["date"].to_numpy()
    n = len(hist)

    # 60日区间位置
    hh60 = ind["high"].rolling(60).max()
    ll60 = ind["low"].rolling(60).min()
    pos60 = (ind["close"] - ll60) / (hh60 - ll60).replace(0, np.nan)
    # 20日均振幅
    amp20 = ind["amp"].rolling(20).mean()

    recs = []
    for i in range(START_IDX, n - 2):
        rec = {
            "date": dates[i], "code": code,
            "close": float(closes[i]),
            "amount": float(amounts[i]),
            "pos60": float(pos60.iloc[i]) if pd.notna(pos60.iloc[i]) else np.nan,
            "amp20": float(amp20.iloc[i]) if pd.notna(amp20.iloc[i]) else np.nan,
        }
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

    jobs = [(c, h, start_date) for c, h in kept.items()]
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

    print("波动率预测 ...")
    df["pred_vol"] = np.nan
    for d, g in df.groupby("date"):
        ok = g[FEATURES].notna().all(axis=1)
        if not ok.any():
            continue
        fg = g[ok].copy()
        for f in FEATURES:
            fg[f] = fg[f].rank(pct=True)
        X = fg[FEATURES].to_numpy(dtype=float)
        df.loc[fg.index, "pred_vol"] = np.clip(predict(np.array(MODEL["w_vol"]), X), 0, 30)
    df["amp_cut"] = df.groupby("date")["amp20"].transform(lambda s: np.nanquantile(s, VOL20_MIN_PCT))

    price_path = {}
    for c, h in kept.items():
        h2 = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
        h2 = h2[h2["date"] >= start_date].reset_index(drop=True)
        price_path[c] = h2.set_index("date")[["open", "high", "low", "close"]]

    with open(CACHE, "wb") as f:
        pickle.dump({"df": df, "price_path": price_path, "start": start_date, "end": main_end}, f)
    print(f"缓存 {CACHE}，耗时 {time.time()-t0:.0f}s")
    return {"df": df, "price_path": price_path, "start": start_date, "end": main_end}


# ==========================================================
# 手续费
# ==========================================================
def fee_buy(code, price, shares):
    amt = price * shares
    return max(amt * 0.001, 5.0) + (shares * 0.06 / 100 if is_sh(code) else 0.0)


def fee_sell(code, price, shares):
    amt = price * shares
    return max(amt * 0.001, 5.0) + (shares * 0.06 / 100 if is_sh(code) else 0.0) + amt * 0.001


# ==========================================================
# 多仓组合模拟
# ==========================================================
def simulate(payload, n_slots=N_SLOTS, single=False):
    df = payload["df"]
    price_path = payload["price_path"]

    # 每日构建候选池：高位 + 高波动活跃 + 流动性
    pools = {}
    for d, g in df.groupby("date"):
        p = g[(g["pos60"] >= HIGH_POS_MIN) &
              (g["amp20"] >= g["amp_cut"]) &
              (g["amount"] >= MIN_AMOUNT) &
              (g["close"] >= MIN_PRICE) &
              (g["pred_vol"].notna())]
        if len(p):
            # 池内按 pred_vol 升序（预测最安静的优先）
            p = p.sort_values("pred_vol")
            pools[d] = p
    all_dates = sorted(df["date"].unique())

    per_slot_cash = INIT_CASH * (0.80 / 1 if single else POS_PCT * n_slots) / (1 if single else n_slots)
    if single:
        per_slot_cash = INIT_CASH * 0.80
        max_slots = 1
    else:
        per_slot_cash = INIT_CASH * POS_PCT   # 每仓固定 6000
        max_slots = n_slots

    cash = INIT_CASH
    positions: dict[str, dict] = {}
    cooldown: dict[str, pd.Timestamp] = {}
    trades = []

    def close(code, date, price, reason):
        nonlocal cash
        p = positions.pop(code)
        sh = p["shares"]
        fee = fee_sell(code, price, sh)
        proceeds = price * sh - fee
        cash += proceeds
        pnl = proceeds - p["cost"]
        trades.append({"code": code, "buy_date": p["buy_date"], "buy_price": p["buy_price"],
                       "shares": sh, "sell_date": date, "sell_price": round(price, 3),
                       "pnl": round(pnl, 2), "ret_pct": round(pnl / p["cost"] * 100, 2),
                       "reason": reason, "cash_after": round(cash, 2),
                       "pred_vol": p.get("pred_vol"), "pos60": p.get("pos60")})
        cooldown[code] = pd.Timestamp(date)

    for d in all_dates:
        # 1) 检查现有持仓
        for code in list(positions.keys()):
            p = positions[code]
            pth = price_path.get(code)
            if pth is None or d not in pth.index:
                continue
            row = pth.loc[d]
            lo, hi, cl = float(row["low"]), float(row["high"]), float(row["close"])
            sl_price = p["buy_price"] * (1 - SL)
            tp_price = p["buy_price"] * (1 + TP)
            if lo <= sl_price:
                close(code, d, sl_price, "止损")
            elif hi >= tp_price:
                close(code, d, tp_price, "止盈")
            elif p["hold_days"] >= HOLD:
                close(code, d, cl, f"到期{HOLD}日")
            else:
                p["hold_days"] += 1

        # 2) 有空位则开新仓
        pool = pools.get(d)
        if pool is None or pool.empty:
            continue
        for _, cand in pool.iterrows():
            if len(positions) >= max_slots:
                break
            code = cand["code"]
            if code in positions:
                continue
            le = cooldown.get(code)
            if le is not None and (d - le).days < COOL:
                continue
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
            budget = min(cash, per_slot_cash)
            lots = int(budget / (bp * 100))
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
            positions[code] = {"buy_date": bd, "buy_price": bp, "shares": sh,
                               "cost": cost, "hold_days": 0,
                               "pred_vol": float(cand["pred_vol"]) if pd.notna(cand["pred_vol"]) else None,
                               "pos60": float(cand["pos60"]) if pd.notna(cand["pos60"]) else None}

    if positions and all_dates:
        ld = pd.Timestamp(all_dates[-1])
        for code in list(positions.keys()):
            pth = price_path.get(code)
            if pth is not None and ld in pth.index:
                close(code, ld, float(pth.loc[ld, "close"]), "期末平仓")

    tr = pd.DataFrame(trades)
    if tr.empty:
        return {"trades": tr, "final": cash, "n": 0}
    tr = tr.sort_values("sell_date").reset_index(drop=True)
    # 多仓同日可能多笔平仓：按日取最后一笔的累计余额作为当日权益
    daily = (tr.groupby("sell_date", as_index=False)["cash_after"].last()
               .rename(columns={"sell_date": "date"}))
    curve = pd.concat([
        pd.DataFrame([{"date": pd.Timestamp(all_dates[0]), "equity": INIT_CASH}]),
        daily.rename(columns={"cash_after": "equity"}),
    ]).assign(date=lambda x: pd.to_datetime(x["date"])).sort_values("date").reset_index(drop=True)
    curve = curve.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    curve["peak"] = curve["equity"].cummax()
    curve["dd"] = (curve["equity"] / curve["peak"] - 1) * 100
    wins = tr[tr["pnl"] > 0]
    return {"trades": tr, "final": cash, "curve": curve, "n": len(tr),
            "win_rate": len(wins) / len(tr) * 100,
            "ret": (cash / INIT_CASH - 1) * 100, "mdd": curve["dd"].min()}


def oos_slice(payload):
    df = payload["df"]
    return {"df": df[df["date"] >= OOS_START].reset_index(drop=True),
            "price_path": {c: x[x.index >= OOS_START] for c, x in payload["price_path"].items()},
            "start": OOS_START, "end": payload["end"]}


def report(payload, label, n_slots=N_SLOTS, single=False):
    yrs = max((pd.Timestamp(payload["end"]) - pd.Timestamp(payload["start"])).days / 365, 0.01)
    r = simulate(payload, n_slots, single)
    title = f"{label} {'单仓80%' if single else f'{n_slots}仓分散'}"
    if r.get("n", 0) == 0:
        print(f"{title}: 无成交")
        return r, yrs
    cagr = ((r["final"] / INIT_CASH) ** (1 / yrs) - 1) * 100
    print(f"{title:<34}{r['n']:>4}笔 {r['win_rate']:>5.1f}%  "
          f"余额 {r['final']:>10,.2f}  收益 {r['ret']:>+8.2f}%  "
          f"年化 {cagr:>+7.2f}%  回撤 {r['mdd']:>7.2f}%")
    return r, yrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=800)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()

    if args.reuse and os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            payload = pickle.load(f)
        print(f"复用缓存：{len(payload['df'])} 行")
    else:
        payload = build_cache(args.sample, args.days, args.workers)

    print("\n" + "=" * 116)
    print("高位高波动池 × 波动率优选 × 多仓分散")
    print(f"池定义：60日区间位置≥{HIGH_POS_MIN*100:.0f}% · 20日振幅≥截面{VOL20_MIN_PCT*100:.0f}分位 · "
          f"成交额≥{MIN_AMOUNT/1e4:.0f}万 · 价格≥{MIN_PRICE}")
    print(f"选股：池内 pred_vol 升序（最安静的活跃股）｜止损-{SL*100:.0f}% 止盈+{TP*100:.0f}% 持{HOLD}日")
    print("=" * 116)

    print("\n【全区间】")
    r_single_f, yrs_f = report(payload, "全区间", single=True)
    r_multi_f, _ = report(payload, "全区间", n_slots=5)
    r_multi8_f, _ = report(payload, "全区间", n_slots=8)
    r_multi10_f, _ = report(payload, "全区间", n_slots=10)

    print("\n【样本外 OOS】")
    op = oos_slice(payload)
    r_single_o, yrs_o = report(op, "OOS", single=True)
    r_multi_o, _ = report(op, "OOS", n_slots=5)
    r_multi8_o, _ = report(op, "OOS", n_slots=8)
    r_multi10_o, _ = report(op, "OOS", n_slots=10)

    # 最优（OOS 5仓）
    if r_multi_o.get("n", 0) > 0:
        tr = r_multi_o["trades"]
        print("\n" + "=" * 116)
        print(f"5仓分散 · OOS 明细：{r_multi_o['n']} 笔  胜率 {r_multi_o['win_rate']:.1f}%  "
              f"收益 {r_multi_o['ret']:+.2f}%  年化 {((r_multi_o['final']/INIT_CASH)**(1/yrs_o)-1)*100:+.2f}%  "
              f"回撤 {r_multi_o['mdd']:.2f}%")
        print("=" * 116)
        print("\n【平仓原因】")
        for reason, g in tr.groupby("reason"):
            print(f"  {reason:<10} {len(g):>3} 笔  平均 {g['ret_pct'].mean():+.2f}%  合计 {g['pnl'].sum():+,.2f}")
        print("\n【开平仓清单】")
        print(f"{'代码':<8}{'买入日':<12}{'买价':>7}{'股数':>7}{'卖出日':<12}{'卖价':>7}"
              f"{'盈亏':>10}{'收益率':>9}{'原因':<10}{'余额':>11}")
        print("-" * 116)
        for _, x in tr.iterrows():
            print(f"{x['code']:<8}{str(x['buy_date'])[:10]:<12}{x['buy_price']:>7.2f}{int(x['shares']):>7}"
                  f"{str(x['sell_date'])[:10]:<12}{x['sell_price']:>7.2f}{x['pnl']:>+10.2f}"
                  f"{x['ret_pct']:>+8.2f}%{x['reason']:<10}{x['cash_after']:>11,.2f}")
        print("\n【收益曲线】")
        print(f"{'日期':<12}{'余额':>12}{'累计':>9}{'回撤':>9}")
        print("-" * 44)
        for _, x in r_multi_o["curve"].iterrows():
            print(f"{str(x['date'])[:10]:<12}{x['equity']:>12,.2f}"
                  f"{(x['equity']/INIT_CASH-1)*100:>+8.2f}%{x['dd']:>8.2f}%")
        tr.to_csv(os.path.join(BASE, "results", "highvol_trades.csv"),
                  index=False, encoding="utf-8-sig")
        print("\n清单已存 results/highvol_trades.csv")


if __name__ == "__main__":
    main()
