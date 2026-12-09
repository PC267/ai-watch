"""截面優選 · 交易参数扫描（多组止盈止损/持有期对比）

流程：
  1) 复用/生成信号缓存（signals + 价格路径 pickle），避免每次重跑 30 分钟回放
  2) 对多组 (止损, 止盈, 最长持有, 冷却) 参数分别模拟组合交易
  3) 汇总对比表 + 最优组的清单与曲线

交易规则：
  初始 30000，单仓 80% 资金，T+1 开盘买入
  止损/止盈按当日高低价触发；最长持有期满按收盘平仓
  手续费：佣金 0.1%(最低5) + 上证过户费 0.06元/100股 + 印花税 0.1%(卖出)

用法：
  python bt_crosssec_sweep.py --sample 300 --days 800          # 生成缓存 + 扫描
  python bt_crosssec_sweep.py --reuse                          # 复用缓存直接扫描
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
from engine.strategies import run_strategies  # noqa: E402
from engine.cross_sec import cross_section_score  # noqa: E402

CS_TOP_PCT = 0.80
START_IDX = 120
CACHE = os.path.join(BASE, "results", "crosssec_sig_cache.pkl")

# ---- 账户与费率（用户指定）----
INIT_CASH = 30000.0
POS_PCT = 0.80
COMMISSION = 0.001
COMMISSION_MIN = 5.0
TRANSFER_FEE_PER_SHARE = 0.06 / 100
STAMP_TAX = 0.001

# ---- 参数组合 ----
SCENARIOS = [
    {"name": "基准  SL-5  TP+10  H20", "sl": -0.05, "tp": 0.10, "hold": 20, "cool": 5},
    {"name": "放宽  SL-8  TP+15  H20", "sl": -0.08, "tp": 0.15, "hold": 20, "cool": 5},
    {"name": "放宽  SL-8  TP+20  H30", "sl": -0.08, "tp": 0.20, "hold": 30, "cool": 5},
    {"name": "长持  SL-10 TP+20  H40", "sl": -0.10, "tp": 0.20, "hold": 40, "cool": 5},
    {"name": "宽止盈 SL-8 TP+30  H30", "sl": -0.08, "tp": 0.30, "hold": 30, "cool": 10},
    {"name": "原值长持 SL-5 TP+10 H30", "sl": -0.05, "tp": 0.10, "hold": 30, "cool": 5},
]


def load_cfg() -> dict:
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()


def is_sh(code: str) -> bool:
    return str(code).zfill(6).startswith("6")


# ==========================================================
# 信号生成（只跑一次，结果缓存）
# ==========================================================
def sim_one(args: tuple) -> list[dict]:
    code, hist, strategies, start_date = args
    if hist is None or len(hist) < START_IDX + 45:
        return []
    hist = hist.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    if start_date is not None:
        hist = hist[hist["date"] >= start_date].reset_index(drop=True)
        if len(hist) < START_IDX + 45:
            return []

    ind = add_indicators(hist)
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
        recs.append({
            "date": dates[i], "code": code, "hit": 1 if hits else 0,
            "atr_pct": last.get("atr_pct") if pd.notna(last.get("atr_pct")) else np.nan,
            "rsi14": last.get("rsi14") if pd.notna(last.get("rsi14")) else np.nan,
            "p_ma60": (pc / ma60 - 1) * 100 if ma60 and ma60 > 0 else np.nan,
            "ma60_slope": last.get("ma60_slope") if pd.notna(last.get("ma60_slope")) else np.nan,
            "vol_ratio": last.get("vol_ratio") if pd.notna(last.get("vol_ratio")) else np.nan,
            "ret20": last.get("ret20") if pd.notna(last.get("ret20")) else np.nan,
            "p_ma20": ((pc / float(last.get("ma20") or 0) - 1) * 100
                       if last.get("ma20") and float(last.get("ma20")) > 0 else np.nan),
        })
    return recs


def build_signals(sample: int, days: int, workers: int):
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

    print("截面打分 ...")
    df["cs_score"] = np.nan
    for d, g in df.groupby("date"):
        panel = g[["code", "atr_pct", "rsi14", "p_ma60",
                   "ma60_slope", "vol_ratio", "ret20"]].copy()
        cs = cross_section_score(panel)
        m = dict(zip(cs["code"], cs["cs_score"]))
        df.loc[g.index, "cs_score"] = g["code"].map(m)
    df["cs_cut"] = df.groupby("date")["cs_score"].transform(
        lambda s: np.nanquantile(s, CS_TOP_PCT))
    sel = df[(df["hit"] == 0) & (df["cs_score"] >= df["cs_cut"])].copy()

    # 价格路径（含 ma20 用于「跌破 MA20 止损」变体）
    price_path = {}
    for c, h in kept.items():
        h2 = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
        h2 = h2[h2["date"] >= start_date].reset_index(drop=True)
        ind2 = add_indicators(h2)
        price_path[c] = h2.assign(ma20=ind2["ma20"]).set_index("date")[
            ["open", "high", "low", "close", "ma20"]]

    payload = {
        "sel": sel[["date", "code", "cs_score", "p_ma20"]].copy(),
        "price_path": price_path,
        "start": start_date, "end": main_end,
    }
    with open(CACHE, "wb") as f:
        pickle.dump(payload, f)
    print(f"信号 {len(sel)} 条，缓存写入 {CACHE}，耗时 {time.time()-t0:.0f}s")
    return payload


# ==========================================================
# 手续费
# ==========================================================
def fee_buy(code, price, shares):
    amt = price * shares
    comm = max(amt * COMMISSION, COMMISSION_MIN)
    transfer = shares * TRANSFER_FEE_PER_SHARE if is_sh(code) else 0.0
    return comm + transfer


def fee_sell(code, price, shares):
    amt = price * shares
    comm = max(amt * COMMISSION, COMMISSION_MIN)
    transfer = shares * TRANSFER_FEE_PER_SHARE if is_sh(code) else 0.0
    return comm + transfer + amt * STAMP_TAX


def buy_shares(cash, price):
    lots = int(cash * POS_PCT / (price * 100))
    return max(lots, 0) * 100


# ==========================================================
# 组合模拟（参数化）
# ==========================================================
def simulate(payload: dict, sl: float, tp: float, hold: int, cool: int,
             ma20_stop: bool = False) -> dict:
    sel = payload["sel"]
    price_path = payload["price_path"]
    signals = sel.sort_values(["date", "cs_score"], ascending=[True, False])
    by_date = {d: g for d, g in signals.groupby("date")}
    all_dates = sorted(sel["date"].unique())

    cash = INIT_CASH
    pos = None
    cooldown: dict[str, pd.Timestamp] = {}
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
        })
        cooldown[pos["code"]] = pd.Timestamp(date)
        pos = None

    for d in all_dates:
        if pos is not None:
            pth = price_path.get(pos["code"])
            if pth is not None and d in pth.index:
                row = pth.loc[d]
                lo, hi, cl = float(row["low"]), float(row["high"]), float(row["close"])
                sl_price = pos["buy_price"] * (1 + sl)
                tp_price = pos["buy_price"] * (1 + tp)
                ma20 = row.get("ma20")
                hit_sl = lo <= sl_price
                if ma20_stop and pd.notna(ma20) and cl < float(ma20):
                    hit_sl = True     # 跌破 MA20 也算止损
                if hit_sl:
                    # 若同时跌破止损价，按止损价成交；仅跌破MA20则按收盘
                    px = sl_price if lo <= sl_price else cl
                    close(d, px, "止损")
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
        fee = fee_buy(code, bp, sh)
        cost = bp * sh + fee
        if cost > cash:
            sh -= 100
            if sh <= 0:
                continue
            fee = fee_buy(code, bp, sh)
            cost = bp * sh + fee
        cash -= cost
        pos = {"code": code, "buy_date": bd, "buy_price": bp, "shares": sh,
               "cost": cost, "hold_days": 0}

    if pos is not None and all_dates:
        ld = pd.Timestamp(all_dates[-1])
        pth = price_path.get(pos["code"])
        if pth is not None and ld in pth.index:
            close(ld, float(pth.loc[ld, "close"]), "期末平仓")

    tr = pd.DataFrame(trades)
    if tr.empty:
        return {"trades": tr, "final": cash, "curve": pd.DataFrame()}

    curve = pd.concat([
        pd.DataFrame([{"date": pd.Timestamp(all_dates[0]), "equity": INIT_CASH}]),
        tr[["sell_date", "cash_after"]].rename(columns={"sell_date": "date", "cash_after": "equity"}),
    ]).assign(date=lambda x: pd.to_datetime(x["date"])).sort_values("date").reset_index(drop=True)
    curve["peak"] = curve["equity"].cummax()
    curve["dd"] = (curve["equity"] / curve["peak"] - 1) * 100

    wins = tr[tr["pnl"] > 0]
    return {
        "trades": tr, "final": cash, "curve": curve,
        "n": len(tr), "win_rate": len(wins) / len(tr) * 100,
        "ret": (cash / INIT_CASH - 1) * 100,
        "mdd": curve["dd"].min(),
        "fees": sum(fee_buy(r["code"], r["buy_price"], r["shares"]) + fee_sell(r["code"], r["sell_price"], r["shares"])
                    for _, r in tr.iterrows()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=800)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--reuse", action="store_true", help="复用信号缓存")
    args = ap.parse_args()

    if args.reuse and os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            payload = pickle.load(f)
        print(f"复用缓存：信号 {len(payload['sel'])} 条，"
              f"区间 {str(payload['start'])[:10]} ~ {payload['end']}")
    else:
        payload = build_signals(args.sample, args.days, args.workers)

    years = max((pd.Timestamp(payload["end"]) - pd.Timestamp(payload["start"])).days / 365, 0.01)

    print("\n" + "=" * 110)
    print("截面優選 · 交易参数扫描（初始 30000，单仓 80%，T+1 开盘买入）")
    print(f"区间 {str(payload['start'])[:10]} ~ {payload['end']}  "
          f"（{years:.2f} 年）· 信号 {len(payload['sel'])} 条")
    print("=" * 110)
    print(f"{'方案':<26}{'笔数':>5}{'胜率':>8}{'期末余额':>12}{'总收益':>9}{'年化':>8}{'最大回撤':>10}{'手续费':>10}")
    print("-" * 110)

    results = []
    for sc in SCENARIOS:
        r = simulate(payload, sc["sl"], sc["tp"], sc["hold"], sc["cool"])
        if r.get("n", 0) == 0:
            print(f"{sc['name']:<26}{0:>5}")
            continue
        cagr = ((r["final"] / INIT_CASH) ** (1 / years) - 1) * 100
        results.append((sc, r, cagr))
        print(f"{sc['name']:<26}{r['n']:>5}{r['win_rate']:>7.1f}%{r['final']:>12,.2f}"
              f"{r['ret']:>+8.2f}%{cagr:>+7.2f}%{r['mdd']:>9.2f}%{r['fees']:>10,.0f}")

    if results:
        best = max(results, key=lambda x: x[1]["ret"])
        sc, r, cagr = best
        print("\n" + "=" * 110)
        print(f"最优方案：{sc['name']}  期末 {r['final']:,.2f}  收益 {r['ret']:+.2f}%  "
              f"年化 {cagr:+.2f}%  回撤 {r['mdd']:.2f}%  笔数 {r['n']}  胜率 {r['win_rate']:.1f}%")
        print("=" * 110)

        tr = r["trades"]
        print("\n【平仓原因】")
        for reason, g in tr.groupby("reason"):
            print(f"  {reason:<10} {len(g):>3} 笔  平均 {g['ret_pct'].mean():+.2f}%  "
                  f"合计 {g['pnl'].sum():+,.2f} 元")

        print("\n【开平仓清单】")
        print(f"{'代码':<8}{'买入日':<12}{'买价':>7}{'股数':>7}{'卖出日':<12}{'卖价':>7}"
              f"{'盈亏':>10}{'收益率':>9}{'原因':<10}{'余额':>11}")
        print("-" * 110)
        for _, x in tr.iterrows():
            print(f"{x['code']:<8}{str(x['buy_date'])[:10]:<12}{x['buy_price']:>7.2f}{int(x['shares']):>7}"
                  f"{str(x['sell_date'])[:10]:<12}{x['sell_price']:>7.2f}{x['pnl']:>+10.2f}"
                  f"{x['ret_pct']:>+8.2f}%{x['reason']:<10}{x['cash_after']:>11,.2f}")

        print("\n【收益曲线】")
        print(f"{'日期':<12}{'余额':>12}{'累计':>9}{'回撤':>9}")
        print("-" * 44)
        for _, x in r["curve"].iterrows():
            print(f"{str(x['date'])[:10]:<12}{x['equity']:>12,.2f}"
                  f"{(x['equity']/INIT_CASH-1)*100:>+8.2f}%{x['dd']:>8.2f}%")

        tr.to_csv(os.path.join(BASE, "results", "sweep_best_trades.csv"),
                  index=False, encoding="utf-8-sig")
        r["curve"].to_csv(os.path.join(BASE, "results", "sweep_best_equity.csv"),
                          index=False, encoding="utf-8-sig")
        print(f"\n最优清单已存 results/sweep_best_trades.csv")


if __name__ == "__main__":
    main()
