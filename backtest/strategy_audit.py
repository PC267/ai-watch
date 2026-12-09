"""策略去重与模拟测试（统一口径，双方策略同台对比）

目的：
  1. 把我现有 6 策略 与 daily_stock_analysis 的 10 策略 按真实选股逻辑去重
  2. 用同一份历史数据、同一评估口径，测出每个策略的真实 alpha
  3. 按幻方量化标准验收：1日胜率≥50% + 均收益>0 + 盈亏比>1 + 超额>0

评估口径与生产一致：
  - 逐日回放，信号次日/3日/5日前向收益
  - 截面 rank 标准化后的大盘基准
  - 分市场状态（牛/震荡/熊）统计

用法:
  python strategy_audit.py --sample 300 --days 300
  python strategy_audit.py --sample 300 --days 300 --out results/audit.json
"""
from __future__ import annotations

import argparse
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
from engine.strategies import run_strategies  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
HOLD = (1, 3, 5)

# ==========================================================
# 对方策略（daily_stock_analysis）规则实现
# 只实现可用于回测的纯技术/行情部分；PE/PB 依赖外部字段的策略标注
# ==========================================================

def _at(arr, i):
    try:
        v = float(arr[i])
        return np.nan if v != v else v
    except Exception:
        return np.nan


def _cols_full(ind: pd.DataFrame) -> dict:
    out = {}
    for c in ("close", "open", "high", "low", "volume", "pct",
              "ma5", "ma10", "ma20", "ma30", "ma60",
              "vol_ratio", "atr_pct", "ret5", "ret20", "ret60",
              "ma20_slope", "ma60_slope", "hh20", "ll20", "macd", "rsi14"):
        if c in ind.columns:
            out[c] = ind[c].to_numpy(dtype=float, copy=False)
    return out


def dsa_shrink_pullback(co: dict) -> bool:
    """缩量回踩：均线多头 + 价在MA20上 + 量比(20日)≤1.5 + 回踩MA20 -2~8% + ATR≤6.5"""
    c = _at(co.get("close"), -1)
    ma20 = _at(co.get("ma20"), -1)
    c5, c10, c60 = _at(co.get("ma5"), -1), _at(co.get("ma10"), -1), _at(co.get("ma60"), -1)
    if not all(np.isfinite([c, ma20, c5, c10, c60])) or ma20 <= 0:
        return False
    if c <= ma20:                       # require_price_above_ma20
        return False
    # 均线多头（MA5>MA10 且 价>MA20，MA20 需在 MA60 上更佳但不强制）
    if not (c5 > c10):
        return False
    # 量比 20 日：当日量 / 20日均量
    vol = co.get("volume")
    if vol is None or len(vol) < 21:
        return False
    base = float(np.nanmean(vol[-21:-1]))
    if base <= 0:
        return False
    vr20 = float(vol[-1]) / base
    if vr20 > 1.5:                      # volume_ratio_20d_max
        return False
    # 回踩 MA20 幅度 -2% ~ 8%
    dev = (c / ma20 - 1) * 100
    if not (-2.0 <= dev <= 8.0):
        return False
    # ATR ≤ 6.5%
    atr = _at(co.get("atr_pct"), -1)
    if np.isfinite(atr) and atr > 6.5:
        return False
    return True


def dsa_volume_breakout(co: dict) -> bool:
    """放量突破：量比≥2 + 涨幅2~9.9 + 价>MA20 + 破20日高 + 实体≥0.5%"""
    c = _at(co.get("close"), -1)
    o = _at(co.get("open"), -1)
    ma20 = _at(co.get("ma20"), -1)
    if not np.all(np.isfinite([c, o, ma20])) or ma20 <= 0 or c <= 0:
        return False
    if c <= ma20:
        return False
    vr = _at(co.get("vol_ratio"), -1)
    if not np.isfinite(vr) or vr < 2.0:
        return False
    chg = _at(co.get("pct"), -1)
    if not (2.0 <= chg <= 9.9):
        return False
    hh20 = _at(co.get("hh20"), -1)
    if np.isfinite(hh20) and c < hh20 * 0.99:   # breakout_20d_pct_min -1.0
        return False
    body = (c - o) / c * 100
    if body < 0.5:                               # body_pct_min
        return False
    macd = _at(co.get("macd"), -1)
    if np.isfinite(macd) and macd < -0.2:        # macd_status neut/bull
        return False
    return True


def dsa_oversold_reversal(co: dict) -> bool:
    """超跌反转：跌幅 -8~-1 + 换手活跃（用放量代理）+ 未破位"""
    chg = _at(co.get("pct"), -1)
    if not (-8.0 <= chg <= -1.0):
        return False
    c = _at(co.get("close"), -1)
    ma60 = _at(co.get("ma60"), -1)
    if np.isfinite(ma60) and ma60 > 0 and c < ma60 * 0.80:  # 跌幅可控
        return False
    vol = co.get("volume")
    if vol is None or len(vol) < 6:
        return False
    base = float(np.nanmean(vol[-6:-1]))
    if base <= 0:
        return False
    return float(vol[-1]) / base >= 0.8     # 流动性仍在


def dsa_low_volatility_quality(co: dict) -> bool:
    """低波质量：ATR≤4.5 + 20日振幅≤28 + 60日涨幅-10~35 + 回撤≥-8 + 站上MA60"""
    atr = _at(co.get("atr_pct"), -1)
    if not np.isfinite(atr) or atr > 4.5:
        return False
    ret60 = _at(co.get("ret60"), -1)
    if not np.isfinite(ret60) or not (-10.0 <= ret60 <= 35.0):
        return False
    hh, ll = co.get("hh20"), co.get("ll20")
    if hh is None or ll is None or len(hh) < 21:
        return False
    h = float(np.nanmax(hh[-21:]))
    l = float(np.nanmin(ll[-21:]))
    if l <= 0:
        return False
    rng = (h - l) / l * 100
    if rng > 28.0:
        return False
    c = _at(co.get("close"), -1)
    ma60 = _at(co.get("ma60"), -1)
    if np.isfinite(ma60) and ma60 > 0 and c < ma60:
        return False
    # 20日最大回撤 ≥ -8%
    cl = co.get("close")
    if cl is not None and len(cl) >= 21:
        seg = cl[-21:]
        peak = np.maximum.accumulate(seg)
        dd = (seg / peak - 1) * 100
        if float(np.nanmin(dd)) < -8.0:
            return False
    chg = _at(co.get("pct"), -1)
    if not (-3.0 <= chg <= 5.0):
        return False
    return True


def dsa_capital_heat(co: dict) -> bool:
    """资金热度：成交额大 + 量比≥1.5 + 涨幅1~9.5 + 换手活跃"""
    vr = _at(co.get("vol_ratio"), -1)
    if not np.isfinite(vr) or vr < 1.5:
        return False
    chg = _at(co.get("pct"), -1)
    if not (1.0 <= chg <= 9.5):
        return False
    return True


def dsa_momentum_quality(co: dict) -> bool:
    """趋势质量：多头排列 + 涨幅温和 + 趋势未过热"""
    c5, c10, c20, c60 = (_at(co.get("ma5"), -1), _at(co.get("ma10"), -1),
                         _at(co.get("ma20"), -1), _at(co.get("ma60"), -1))
    if not all(np.isfinite([c5, c10, c20, c60])):
        return False
    if not (c5 > c10 > c20 > c60):
        return False
    chg = _at(co.get("pct"), -1)
    if not (-3.5 <= chg <= 7.5):
        return False
    ret60 = _at(co.get("ret60"), -1)
    if np.isfinite(ret60) and ret60 > 40:     # 过热剔除
        return False
    return True


def dsa_balanced_alpha(co: dict) -> bool:
    """均衡多因子：温和涨幅 + 站上MA20 + 波动可控（无 PE/PB 的纯技术近似）"""
    chg = _at(co.get("pct"), -1)
    if not (-4.0 <= chg <= 8.5):
        return False
    c = _at(co.get("close"), -1)
    ma20 = _at(co.get("ma20"), -1)
    if not (np.all(np.isfinite([c, ma20])) and ma20 > 0 and c > ma20 * 0.98):
        return False
    atr = _at(co.get("atr_pct"), -1)
    if np.isfinite(atr) and atr > 7.0:
        return False
    return True


# 需要 PE/PB 的策略：仅标注，回测用纯技术近似或跳过
DSA_STRATEGIES = {
    "dsa_shrink_pullback": dsa_shrink_pullback,
    "dsa_volume_breakout": dsa_volume_breakout,
    "dsa_oversold_reversal": dsa_oversold_reversal,
    "dsa_low_vol_quality": dsa_low_volatility_quality,
    "dsa_capital_heat": dsa_capital_heat,
    "dsa_momentum_quality": dsa_momentum_quality,
    "dsa_balanced_alpha": dsa_balanced_alpha,
}

MY_STRATEGIES = {
    "n_reversal": "N字反转",
    "double_peak": "倍量过左峰",
    "ma_squeeze": "均线粘合",
    "box_break": "箱体突破",
    "duck_head": "老鸭头",
    "strong_trend": "强势趋势",
}


# ==========================================================
# 回测
# ==========================================================
def simulate_one(code: str, hist: pd.DataFrame, start_idx: int) -> list[dict]:
    if hist is None or len(hist) < 140:
        return []
    hist = hist.sort_values("date").reset_index(drop=True)
    ind = add_indicators(hist)
    cl = hist["close"].to_numpy(dtype=float)
    n = len(hist)
    co = _cols_full(ind)
    strats = CFG.get("strategies", [])
    out = []

    for i in range(start_idx, n - max(HOLD) - 1):
        sub = ind.iloc[: i + 1]
        co_i = {k: v[: i + 1] for k, v in co.items()}
        row = {
            "code": code, "name": "",
            "price": float(cl[i]),
            "change_pct": float(sub["pct"].iloc[-1]) if "pct" in sub else 0.0,
            "turnover": 0.0,
            "high": float(sub["high"].iloc[-1]),
            "low": float(sub["low"].iloc[-1]),
        }
        hits = run_strategies(row, sub, strats)
        mine = {h["id"] for h in hits}

        # 对方策略
        dsa_hit = set()
        for sid, fn in DSA_STRATEGIES.items():
            try:
                if fn(co_i):
                    dsa_hit.add(sid)
            except Exception:
                pass

        if not mine and not dsa_hit:
            continue

        rec = {"date": pd.Timestamp(hist["date"].iloc[i]), "code": code,
               "price": float(cl[i]), "mine": tuple(sorted(mine)),
               "dsa": tuple(sorted(dsa_hit))}
        for hd in HOLD:
            rec[f"ret{hd}"] = (cl[i + hd] / cl[i] - 1) * 100
        out.append(rec)
    return out


def run(sample: int = 300, days: int = 300, workers: int = 16, log=print) -> dict:
    uni = fetch_universe(CFG)
    step = max(1, len(uni) // sample) if sample else 1
    codes = uni[::step][:sample] if sample else uni
    log(f"样本 {len(codes)} 只，拉日线 ...")
    hm = fetch_hist_batch(codes, CFG, days=days + 80)
    log(f"日线就绪 {len(hm)} 只")

    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(lambda it: simulate_one(it[0], it[1], 100), list(hm.items())):
            recs.extend(part)
    df = pd.DataFrame(recs)
    if df.empty:
        return {"error": "无信号"}
    log(f"信号日样本 {len(df)}")

    # 市场基准（等权日收益）
    mkt = df.groupby("date")["ret1"].mean().sort_index()
    fm = (1 + mkt / 100.0)
    bench = {hd: float((fm.rolling(hd).apply(np.prod, raw=True) - 1).mean() * 100) for hd in HOLD}
    mdf = pd.DataFrame({"date": mkt.index, "mkt_ret": mkt.to_numpy()})
    mdf["mom10"] = mdf["mkt_ret"].rolling(10).mean()
    mdf["up5"] = (mdf["mkt_ret"] > 0).rolling(5).mean()
    mdf["gate_ok"] = (mdf["mom10"] > 0) & (mdf["up5"] > 0.5)
    df = df.merge(mdf[["date", "gate_ok"]], on="date", how="left")

    def ev(sub: pd.DataFrame, label: str) -> dict:
        r = {hd: sub[f"ret{hd}"].dropna() for hd in HOLD}
        n = len(r[1])
        if n < 40:
            return {"label": label, "n": n, "skip": True}
        row = {"label": label, "n": int(n)}
        for hd in HOLD:
            x = r[hd]
            g, l = x[x > 0], x[x < 0]
            row[f"win{hd}"] = round(float((x > 0).mean() * 100), 2)
            row[f"avg{hd}"] = round(float(x.mean()), 3)
            row[f"pf{hd}"] = round(float(g.mean() / abs(l.mean())), 2) if len(g) and len(l) else 0.0
        row["ex1"] = round(row["avg1"] - bench[1], 3)
        return row

    res = {"mine": {}, "dsa": {}, "combo": {}}
    for sid in MY_STRATEGIES:
        sub = df[df["mine"].apply(lambda t: sid in t)]
        res["mine"][sid] = ev(sub, MY_STRATEGIES[sid])
    for sid in DSA_STRATEGIES:
        sub = df[df["dsa"].apply(lambda t: sid in t)]
        res["dsa"][sid] = ev(sub, sid)
    # 择时过滤后
    for sid in list(MY_STRATEGIES) + list(DSA_STRATEGIES):
        for grp, key in (("mine", "mine"), ("dsa", "dsa")):
            if sid not in res[grp]:
                continue
            sub = df[df[key].apply(lambda t: sid in t)]
            sub = sub[sub["gate_ok"] == True]
            res["combo"][f"{sid}@gate"] = ev(sub, f"{sid}+择时")

    res["bench"] = bench
    res["raw"] = df
    return res


def verdict(r: dict) -> bool:
    """幻方标准：胜率≥50 + 均收>0 + 盈亏比>1 + 超额>0"""
    if r.get("skip"):
        return False
    return (r.get("win1", 0) >= 50 and r.get("avg1", -1) > 0
            and r.get("pf1", 0) > 1.0 and r.get("ex1", -1) > 0)


def show(res: dict):
    print("\n" + "=" * 92)
    print("策略模拟测试 · 幻方量化验收口径")
    print("  (1日胜率≥50% + 1日均收>0 + 盈亏比>1 + 超额>0)")
    print("=" * 92)
    b = res["bench"]
    print(f"大盘基准: 1日 {b[1]:+.3f}%  3日 {b[3]:+.3f}%  5日 {b[5]:+.3f}%")
    hdr = f"{'策略':<26}{'样本':>6}{'1日胜率':>9}{'1日均收':>9}{'盈亏比':>7}{'超额':>8}{'3日均收':>9}{'判定':>6}"
    for title, grp in (("【我的策略（裸用）】", "mine"), ("【对方策略（裸用）】", "dsa"),
                       ("【叠加市场择时】", "combo")):
        print("\n" + title)
        print(hdr)
        print("-" * 92)
        for k, r in res[grp].items():
            if r.get("skip"):
                print(f"{r['label']:<26}{r['n']:>6}   样本不足")
                continue
            ok = verdict(r)
            print(f"{r['label']:<26}{r['n']:>6}{r.get('win1',0):>8.1f}%{r.get('avg1',0):>+9.3f}"
                  f"{r.get('pf1',0):>7.2f}{r.get('ex1',0):>+8.3f}{r.get('avg3',0):>+9.3f}"
                  f"{'  ✅' if ok else '  ❌':>6}")
    print("=" * 92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--days", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/audit.json")
    args = ap.parse_args()

    res = run(args.sample, args.days, args.workers)
    if res.get("error"):
        print("失败:", res["error"])
        return
    show(res)

    out = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "sample": args.sample, "days": args.days,
           "bench": res["bench"], "mine": res["mine"], "dsa": res["dsa"],
           "combo": res["combo"]}
    p = args.out if os.path.isabs(args.out) else os.path.join(BASE, args.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
