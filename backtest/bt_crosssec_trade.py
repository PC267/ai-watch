"""截面優選 · 组合级交易回测（含真实手续费、止盈止损）

交易规则（用户指定）：
  1. 初始资金 30000 元，每次开仓使用 80% 可用资金
  2. 止损 -5% 清仓，止盈 +10% 平仓
  3. 手续费：
     上证：买 = 佣金0.1%(最低5元) + 过户费0.06元/100股
           卖 = 佣金0.1%(最低5元) + 过户费0.06元/100股 + 印花税0.1%
     深证：买 = 佣金0.1%(最低5元)
           卖 = 佣金0.1%(最低5元) + 印花税0.1%

信号口径（与生产 engine/screener.py 一致）：
  「截面優選」= 六策略均未命中(hit=0) 且 cs_score >= 当日截面 80% 分位
  T 日收盘出信号 → T+1 开盘买入

持仓规则：
  同一时间只持一只标的（30000 资金）；空仓时取当日信号中 final 最高者
  持有期内逐日检查：当日最低价触及 -5% → 止损；当日最高价触及 +10% → 止盈
  两者同日触发时按「先止损」保守处理；最多持有 MAX_HOLD 日，到期按收盘平仓

用法：
  python bt_crosssec_trade.py --sample 300 --days 800
"""
from __future__ import annotations

import argparse
import os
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
MAX_HOLD = 20              # 最长持有交易日（超过按收盘平仓）
COOLDOWN_DAYS = 5          # 同票冷却：平仓后 N 个自然日内不再买入

# ---- 账户与费率 ----
INIT_CASH = 30000.0
POS_PCT = 0.80
STOP_LOSS = -0.05
TAKE_PROFIT = 0.10
COMMISSION = 0.001         # 佣金 0.1%
COMMISSION_MIN = 5.0       # 佣金最低 5 元
TRANSFER_FEE_PER_SHARE = 0.06 / 100   # 过户费 0.06 元 / 100 股（仅上证）
STAMP_TAX = 0.001          # 印花税 0.1%（仅卖出）


def load_cfg() -> dict:
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()


def is_sh(code: str) -> bool:
    """上证 = 6 开头（含 60/68），sz = 0/3 开头"""
    return str(code).zfill(6).startswith("6")


# ==========================================================
# 逐日回放：产出每日截面優選信号（含 T+1 开盘价与后续价格路径）
# ==========================================================
def sim_one(args: tuple) -> list[dict]:
    code, hist, strategies, days, start_date = args
    if hist is None or len(hist) < START_IDX + MAX_HOLD + 5:
        return []
    hist = hist.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
    # 统一回测区间：只在 [start_date, 末尾] 内回放，避免退市股造成区间错位
    if start_date is not None:
        hist = hist[hist["date"] >= start_date].reset_index(drop=True)
        if len(hist) < START_IDX + MAX_HOLD + 5:
            return []

    ind = add_indicators(hist)
    opens = hist["open"].to_numpy(dtype=float)
    closes = hist["close"].to_numpy(dtype=float)
    highs = hist["high"].to_numpy(dtype=float)
    lows = hist["low"].to_numpy(dtype=float)
    dates = hist["date"].to_numpy()
    n = len(hist)

    recs: list[dict] = []
    for i in range(START_IDX, n - 2):
        sub = ind.iloc[: i + 1]
        sub.attrs.pop("_aw_cols", None)
        last = ind.iloc[i]
        price_c = float(closes[i])
        row = {
            "code": code, "name": "",
            "price": price_c,
            "change_pct": float(sub["pct"].iloc[-1]) if "pct" in sub.columns else 0.0,
            "turnover": 0.0,
            "high": float(last.get("high") or price_c),
            "low": float(last.get("low") or price_c),
        }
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
            "date": dates[i],
            "code": code,
            "hit": 1 if hits else 0,
            "atr_pct": last.get("atr_pct") if pd.notna(last.get("atr_pct")) else np.nan,
            "rsi14": last.get("rsi14") if pd.notna(last.get("rsi14")) else np.nan,
            "p_ma60": (price_c / ma60 - 1) * 100 if ma60 and ma60 > 0 else np.nan,
            "ma60_slope": last.get("ma60_slope") if pd.notna(last.get("ma60_slope")) else np.nan,
            "vol_ratio": last.get("vol_ratio") if pd.notna(last.get("vol_ratio")) else np.nan,
            "ret20": last.get("ret20") if pd.notna(last.get("ret20")) else np.nan,
            # T+1 开盘买入价
            "buy_open": float(opens[i + 1]) if i + 1 < n else np.nan,
        })
    return recs


# ==========================================================
# 手续费计算
# ==========================================================
def fee_buy(code: str, price: float, shares: int) -> float:
    amt = price * shares
    comm = max(amt * COMMISSION, COMMISSION_MIN)
    transfer = shares * TRANSFER_FEE_PER_SHARE if is_sh(code) else 0.0
    return comm + transfer


def fee_sell(code: str, price: float, shares: int) -> float:
    amt = price * shares
    comm = max(amt * COMMISSION, COMMISSION_MIN)
    transfer = shares * TRANSFER_FEE_PER_SHARE if is_sh(code) else 0.0
    stamp = amt * STAMP_TAX
    return comm + transfer + stamp


def buy_shares(cash: float, price: float) -> int:
    """按 80% 资金买整数手（100股/手）"""
    budget = cash * POS_PCT
    lots = int(budget / (price * 100))
    return max(lots, 0) * 100


# ==========================================================
# 主回测
# ==========================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=800)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-hold", type=int, default=MAX_HOLD)
    args = ap.parse_args()

    t0 = time.time()
    allc = [c for c in (list_codes("sh", "day") + list_codes("sz", "day"))
            if c[:2] in ("60", "00", "30")]
    allc = sorted(set(allc))
    step = max(1, len(allc) // args.sample)
    codes = allc[::step][: args.sample]
    print(f"vipdoc {len(allc)} 只 → 取样 {len(codes)} 只，最近 {args.days} 交易日")

    hist_map = read_codes(codes, "day")
    print(f"日线就绪 {len(hist_map)} 只")

    # ---- 统一回测区间：以"最活跃交易日历"为准，剔除退市/停牌造成的区间错位 ----
    import collections
    end_cnt = collections.Counter()
    for h in hist_map.values():
        if len(h):
            end_cnt[str(h.rename(columns={"dt": "date"})["date"].iloc[-1])[:10]] += 1
    # 主流终点（大多数股票共有的最新日期）
    main_end = end_cnt.most_common(1)[0][0] if end_cnt else None
    # 统计到该日仍有数据的股票
    kept = {c: h for c, h in hist_map.items()
            if len(h) and str(h.rename(columns={"dt": "date"})["date"].iloc[-1])[:10] >= main_end}
    # 统一起点：main_end 往前 args.days 个交易日（用任一只完整股票日历近似）
    ref = max(kept.values(), key=len)
    ref_d = ref.rename(columns={"dt": "date"}).sort_values("date")["date"].reset_index(drop=True)
    start_date = ref_d.iloc[max(0, len(ref_d) - args.days)] if args.days else None
    print(f"统一区间：{str(start_date)[:10]} ~ {main_end}，有效股票 {len(kept)}/{len(hist_map)} 只"
          f"（剔除 {len(hist_map)-len(kept)} 只已退市/停牌）")
    hist_map = kept

    strategies = CFG.get("strategies", [])
    jobs = [(c, h, strategies, args.days, start_date) for c, h in hist_map.items()]
    recs: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        done = 0
        for part in ex.map(sim_one, jobs):
            recs.extend(part)
            done += 1
            if done % 50 == 0:
                print(f"  回放 {done}/{len(jobs)}")
    df = pd.DataFrame(recs)
    if df.empty:
        print("无样本")
        return
    df["date"] = pd.to_datetime(df["date"])
    print(f"总信号行 {len(df)}，回放 {time.time()-t0:.0f}s")

    # ---- 每日截面打分 → 挑截面優選 ----
    print("截面打分 ...")
    df["cs_score"] = np.nan
    for d, g in df.groupby("date"):
        panel = g[["code", "atr_pct", "rsi14", "p_ma60",
                   "ma60_slope", "vol_ratio", "ret20"]].copy()
        cs = cross_section_score(panel)
        m = dict(zip(cs["code"], cs["cs_score"]))
        df.loc[g.index, "cs_score"] = g["code"].map(m)

    df["cs_cut"] = df.groupby("date")["cs_score"].transform(lambda s: np.nanquantile(s, CS_TOP_PCT))
    sel = df[(df["hit"] == 0) & (df["cs_score"] >= df["cs_cut"])].copy()

    # final 近似（与生产相同权重）：0.72*截面 + 0.28*形态分
    # 形态分（score）回测里未完整计算，用截面分近似排序，保持单一持仓选择
    sel["rank_key"] = sel["cs_score"]
    print(f"截面優選信号 {len(sel)} 条")

    # ---- 需要每只股票的逐日价格路径（用于止盈止损），同样按统一区间裁剪 ----
    price_path = {}
    for c, h in hist_map.items():
        h2 = h.rename(columns={"dt": "date"}).sort_values("date").reset_index(drop=True)
        if start_date is not None:
            h2 = h2[h2["date"] >= start_date].reset_index(drop=True)
        price_path[c] = h2.set_index("date")[["open", "high", "low", "close"]]

    signals = sel.sort_values(["date", "rank_key"], ascending=[True, False])
    by_date = {d: g for d, g in signals.groupby("date")}
    all_dates = sorted(df["date"].unique())

    # ---- 组合模拟 ----
    cash = INIT_CASH
    pos = None            # 当前持仓
    cooldown: dict[str, pd.Timestamp] = {}   # code -> 上次平仓日
    trades: list[dict] = []
    equity_curve: list[dict] = []

    def close_pos(date, price, reason):
        nonlocal cash, pos
        shares = pos["shares"]
        fee = fee_sell(pos["code"], price, shares)
        proceeds = price * shares - fee
        cash += proceeds
        pnl = proceeds - pos["cost"]
        trades.append({
            "code": pos["code"], "name": pos["name"],
            "buy_date": pos["buy_date"], "buy_price": pos["buy_price"],
            "shares": shares, "buy_cost": round(pos["cost"], 2),
            "sell_date": date, "sell_price": round(price, 3),
            "sell_fee": round(fee, 2),
            "pnl": round(pnl, 2),
            "ret_pct": round(pnl / pos["cost"] * 100, 2),
            "reason": reason,
            "cash_after": round(cash, 2),
        })
        cooldown[pos["code"]] = pd.Timestamp(date)
        pos = None

    for d in all_dates:
        # 1) 有持仓：检查止盈止损（用当日高低）
        if pos is not None:
            pth = price_path.get(pos["code"])
            if pth is not None and d in pth.index:
                row = pth.loc[d]
                lo, hi = float(row["low"]), float(row["high"])
                sl_price = pos["buy_price"] * (1 + STOP_LOSS)
                tp_price = pos["buy_price"] * (1 + TAKE_PROFIT)
                # 保守：同日两者都触发时按止损算
                if lo <= sl_price:
                    close_pos(d, sl_price, "止损-5%")
                elif hi >= tp_price:
                    close_pos(d, tp_price, "止盈+10%")
                elif pos["hold_days"] >= args.max_hold:
                    close_pos(d, float(row["close"]), f"到期{args.max_hold}日")
                else:
                    pos["hold_days"] += 1
            continue   # 持仓日不再开新仓

        # 2) 空仓：看当日有无信号 → T+1 开盘买入
        g = by_date.get(d)
        if g is None or g.empty:
            equity_curve.append({"date": d, "equity": cash, "cash": cash, "holding": 0})
            continue
        # 同票冷却：刚平仓的票 N 日内不再买入（避免止损后立刻重复开仓）
        pick = None
        for _, cand in g.iterrows():
            last_exit = cooldown.get(cand["code"])
            if last_exit is not None and (d - last_exit).days < COOLDOWN_DAYS:
                continue
            pick = cand
            break
        if pick is None:
            equity_curve.append({"date": d, "equity": cash, "cash": cash, "holding": 0})
            continue
        code = pick["code"]
        pth = price_path.get(code)
        if pth is None:
            equity_curve.append({"date": d, "equity": cash, "cash": cash, "holding": 0})
            continue
        # T+1 开盘价
        fut = pth.index[pth.index > d]
        if len(fut) == 0:
            equity_curve.append({"date": d, "equity": cash, "cash": cash, "holding": 0})
            continue
        buy_date = fut[0]
        buy_price = float(pth.loc[buy_date, "open"])
        if buy_price <= 0:
            equity_curve.append({"date": d, "equity": cash, "cash": cash, "holding": 0})
            continue
        shares = buy_shares(cash, buy_price)
        if shares <= 0:
            equity_curve.append({"date": d, "equity": cash, "cash": cash, "holding": 0})
            continue
        fee = fee_buy(code, buy_price, shares)
        cost = buy_price * shares + fee
        if cost > cash:                     # 资金不足，减一手
            shares -= 100
            if shares <= 0:
                equity_curve.append({"date": d, "equity": cash, "cash": cash, "holding": 0})
                continue
            fee = fee_buy(code, buy_price, shares)
            cost = buy_price * shares + fee
        cash -= cost
        pos = {"code": code, "name": code, "buy_date": buy_date,
               "buy_price": buy_price, "shares": shares,
               "cost": cost, "hold_days": 0, "buy_fee": fee}
        equity_curve.append({"date": d, "equity": cash, "cash": cash, "holding": 0})

    # 期末仍有持仓 → 按最后收盘平仓
    if pos is not None and all_dates:
        last_d = pd.Timestamp(all_dates[-1])
        pth = price_path.get(pos["code"])
        if pth is not None and last_d in pth.index:
            close_pos(last_d, float(pth.loc[last_d, "close"]), "期末平仓")

    tr = pd.DataFrame(trades)
    eq = pd.DataFrame(equity_curve).sort_values("date")

    # 用收盘净值重算权益曲线（持仓期间按市值）
    print("\n" + "=" * 96)
    print("截面優選 · 组合交易回测")
    print("=" * 96)
    print(f"初始资金 {INIT_CASH:.0f} 元 · 开仓比例 {POS_PCT*100:.0f}% · "
          f"止损 {STOP_LOSS*100:.0f}% · 止盈 {TAKE_PROFIT*100:.0f}% · 最长持有 {args.max_hold} 日")
    print(f"佣金 {COMMISSION*100:.1f}%(最低{COMMISSION_MIN:.0f}元) · "
          f"上证过户费 0.06元/100股 · 印花税 {STAMP_TAX*100:.1f}%(卖出)")

    if tr.empty:
        print("\n无成交")
        return

    final_cash = cash
    total_pnl = final_cash - INIT_CASH
    wins = tr[tr["pnl"] > 0]
    losses = tr[tr["pnl"] <= 0]
    print(f"\n成交 {len(tr)} 笔 | 盈利 {len(wins)} 笔 | 亏损 {len(losses)} 笔")
    print(f"胜率 {len(wins)/len(tr)*100:.1f}%")
    print(f"期末余额 {final_cash:,.2f} 元 | 总盈亏 {total_pnl:+,.2f} 元 | "
          f"总收益率 {total_pnl/INIT_CASH*100:+.2f}%")
    if len(wins):
        print(f"平均盈利 {wins['pnl'].mean():+,.2f} 元 | 平均亏损 {losses['pnl'].mean() if len(losses) else 0:+,.2f} 元")
    print(f"总手续费 {tr['sell_fee'].sum() + tr['buy_cost'].sum() - (tr['buy_price']*tr['shares']).sum():,.2f} 元")

    # 平仓原因分布
    print("\n【平仓原因分布】")
    for r, g in tr.groupby("reason"):
        print(f"  {r:<12} {len(g):>3} 笔  平均收益 {g['ret_pct'].mean():+.2f}%  "
              f"合计盈亏 {g['pnl'].sum():+,.2f} 元")

    print("\n【开平仓清单】")
    print(f"{'代码':<8}{'买入日':<12}{'买价':>7}{'股数':>7}{'卖出日':<12}{'卖价':>7}"
          f"{'盈亏':>10}{'收益率':>9}{'原因':<10}{'余额':>11}")
    print("-" * 96)
    for _, r in tr.iterrows():
        print(f"{r['code']:<8}{str(r['buy_date'])[:10]:<12}{r['buy_price']:>7.2f}{int(r['shares']):>7}"
              f"{str(r['sell_date'])[:10]:<12}{r['sell_price']:>7.2f}{r['pnl']:>+10.2f}"
              f"{r['ret_pct']:>+8.2f}%{r['reason']:<10}{r['cash_after']:>11,.2f}")

    # ---- 收益曲线（按日，用平仓后余额）----
    curve = tr[["sell_date", "cash_after"]].copy()
    curve.columns = ["date", "equity"]
    curve = pd.concat([pd.DataFrame([{"date": pd.Timestamp(all_dates[0]),
                                      "equity": INIT_CASH}]), curve])
    curve["date"] = pd.to_datetime(curve["date"])
    curve = curve.sort_values("date").reset_index(drop=True)
    curve["peak"] = curve["equity"].cummax()
    curve["drawdown_pct"] = (curve["equity"] / curve["peak"] - 1) * 100

    print("\n【收益曲线】（每笔平仓后的余额）")
    print(f"{'日期':<12}{'余额':>12}{'累计收益':>11}{'回撤':>9}")
    print("-" * 46)
    for _, r in curve.iterrows():
        print(f"{str(r['date'])[:10]:<12}{r['equity']:>12,.2f}"
              f"{(r['equity']/INIT_CASH-1)*100:>+10.2f}%{r['drawdown_pct']:>8.2f}%")

    max_dd = curve["drawdown_pct"].min()
    print(f"\n最大回撤 {max_dd:.2f}%")
    span = (curve["date"].iloc[-1] - curve["date"].iloc[0]).days
    if span > 0:
        cagr = ((final_cash / INIT_CASH) ** (365 / span) - 1) * 100
        print(f"回测跨度 {span} 天 · 年化 {cagr:+.2f}%")

    out_csv = os.path.join(BASE, "results", "crosssec_trades.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    tr.to_csv(out_csv, index=False, encoding="utf-8-sig")
    curve.to_csv(os.path.join(BASE, "results", "crosssec_equity.csv"),
                 index=False, encoding="utf-8-sig")
    print(f"\n清单已存 {out_csv}")
    print(f"总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
