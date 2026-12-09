"""方向1 · 事件驱动策略（龙虎榜 + 业绩预告 + 大宗交易）

核心思路：事件是最可能具备信息优势的信号源，不是量价形态。

事件类型：
  E1 龙虎榜净买入（机构/知名游资席位买入）
  E2 龙虎榜上榜但净卖出（做空信号/回避）
  E3 大宗交易溢价成交（折价率>0 为溢价）
  E4 业绩预告预增/扭亏

评估一律严格口径：
  T 日盘后事件 → T+1 开盘买入 → T+1/T+3/T+5 收盘卖出

用法:
  python event_backtest.py --start 20250101 --end 20261205
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）


# ==========================================================
# 数据获取
# ==========================================================
def fetch_lhb(start: str, end: str, log=print) -> pd.DataFrame:
    """龙虎榜明细（按日拉取，避免一次请求过大）"""
    import akshare as ak

    frames = []
    d0 = datetime.strptime(start, "%Y%m%d")
    d1 = datetime.strptime(end, "%Y%m%d")
    cur = d0
    while cur <= d1:
        nxt = min(cur + timedelta(days=20), d1)
        try:
            df = ak.stock_lhb_detail_em(
                start_date=cur.strftime("%Y%m%d"), end_date=nxt.strftime("%Y%m%d")
            )
            if df is not None and not df.empty:
                frames.append(df)
                tot = sum(len(x) for x in frames)
                log(f"  龙虎榜 {cur:%Y%m%d}~{nxt:%Y%m%d}: +{len(df)}，累计 {tot}")
        except Exception as e:
            log(f"  龙虎榜 {cur:%Y%m%d} 拉取失败: {type(e).__name__}")
        cur = nxt + timedelta(days=1)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={
        "代码": "code", "名称": "name", "上榜日": "date", "收盘价": "close",
        "涨跌幅": "chg", "龙虎榜净买额": "net_buy", "龙虎榜买入额": "buy_amt",
        "龙虎榜卖出额": "sell_amt", "龙虎榜成交额": "turnover_amt",
        "市场总成交额": "mkt_amt", "净买额占总成交比": "net_buy_ratio",
        "换手率": "turnover_rate", "流通市值": "float_mv", "上榜原因": "reason",
    })
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "code"])
    for c in ("net_buy", "buy_amt", "sell_amt", "chg", "turnover_rate", "float_mv"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ==========================================================
# 价格与收益
# ==========================================================
def load_prices(codes: list[str], days: int = 600, log=print) -> dict[str, pd.DataFrame]:
    """日线：先批量读 SQLite 缓存，缺失者才联网（大幅提速）"""
    from data.fetcher import cache_get_hist_batch, fetch_hist, to_market_symbol  # noqa
    import yaml
    CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))

    log(f"  读取缓存 {len(codes)} 只 ...")
    out = cache_get_hist_batch(codes, CFG)
    need = [c for c in codes if c not in out or out[c] is None or len(out[c]) < 30]
    log(f"  缓存命中 {len(out)}，需联网 {len(need)}")

    if need:
        from concurrent.futures import ThreadPoolExecutor
        def work(c):
            try:
                return c, fetch_hist(c, days, CFG)
            except Exception:
                return c, None
        with ThreadPoolExecutor(max_workers=12) as ex:
            for c, df in ex.map(work, need):
                if df is not None and not df.empty:
                    out[c] = df
    log(f"  日线就绪 {len(out)} 只")
    return out


def attach_forward(events: pd.DataFrame, prices: dict[str, pd.DataFrame],
                   holds=(1, 3, 5)) -> pd.DataFrame:
    """给每个事件挂上 T+1 开盘买入后的前向收益"""
    rows = []
    for code, g in events.groupby("code"):
        h = prices.get(code)
        if h is None or len(h) < 30:
            continue
        h = h.sort_values("date").reset_index(drop=True)
        dates = pd.to_datetime(h["date"]).to_numpy()
        opens = h["open"].to_numpy(dtype=float)
        closes = h["close"].to_numpy(dtype=float)
        idx = {d: i for i, d in enumerate(dates)}

        for _, ev in g.iterrows():
            d = np.datetime64(ev["date"])
            i = idx.get(d)
            if i is None:
                # 事件日不在行情里（可能停牌），找下一个交易日
                pos = np.searchsorted(dates, d)
                if pos >= len(dates):
                    continue
                i = pos
            # T+1 开盘买入
            bi = i + 1
            if bi >= len(dates):
                continue
            buy = opens[bi]
            if not np.isfinite(buy) or buy <= 0:
                continue
            rec = ev.to_dict()
            rec["_t1_date"] = pd.Timestamp(dates[bi])
            rec["_buy"] = buy
            ok = True
            for hd in holds:
                si = bi + hd - 1
                if si >= len(dates) or not np.isfinite(closes[si]):
                    rec[f"ret{hd}"] = np.nan
                    ok = False
                else:
                    rec[f"ret{hd}"] = (closes[si] / buy - 1) * 100
            if ok:
                rows.append(rec)
    return pd.DataFrame(rows)


# ==========================================================
# 市场基准（同口径，等权）
# ==========================================================
def build_benchmark(prices: dict[str, pd.DataFrame]) -> pd.Series:
    """每日等权市场收益（T+1 开盘买入口径）"""
    frames = []
    for h in prices.values():
        if h is None or len(h) < 30:
            continue
        h = h.sort_values("date").reset_index(drop=True)
        d = pd.to_datetime(h["date"])
        o = h["open"].to_numpy(dtype=float)
        c = h["close"].to_numpy(dtype=float)
        r = np.full(len(h), np.nan)
        # T 日的"次日开盘买-次日收盘卖"收益，标记到 T 日
        if len(h) > 2:
            o1 = np.roll(o, -1)
            c1 = np.roll(c, -1)
            with np.errstate(divide="ignore", invalid="ignore"):
                rr = (c1 / o1 - 1) * 100
            rr[-1] = np.nan
            r = rr
        frames.append(pd.Series(r, index=d))
    if not frames:
        return pd.Series(dtype=float)
    return pd.concat(frames, axis=1, sort=True).mean(axis=1)


def evaluate(sub: pd.DataFrame, label: str, bench: pd.Series) -> dict:
    r = sub["ret1"].dropna()
    if len(r) < 30:
        return {"label": label, "n": int(len(r)), "skip": True}
    g, l = r[r > 0], r[r < 0]
    pf = float(g.mean() / abs(l.mean())) if len(g) and len(l) else 0.0
    b = bench.reindex(sub.loc[r.index, "date"]).mean() if "date" in sub else 0.0
    return {
        "label": label,
        "n": int(len(r)),
        "win1": float((r > 0).mean() * 100),
        "avg1": float(r.mean()),
        "pf1": pf,
        "avg3": float(sub["ret3"].mean()),
        "avg5": float(sub["ret5"].mean()),
        "excess": float(r.mean() - (b if np.isfinite(b) else 0)),
        "pass": bool((r > 0).mean() * 100 >= 50 and r.mean() > 0 and pf > 1.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20250101")
    ap.add_argument("--end", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--out", default="results/event_bt.json")
    a = ap.parse_args()

    log = print
    log(f"=== 方向1 事件驱动回测 {a.start}~{a.end} ===")
    lhb = fetch_lhb(a.start, a.end, log)
    if lhb.empty:
        log("龙虎榜无数据")
        return
    log(f"龙虎榜 {len(lhb)} 行 / {lhb['code'].nunique()} 只 / {lhb['date'].nunique()} 天")

    codes = sorted(lhb["code"].unique().tolist())
    prices = load_prices(codes, 700, log)
    log(f"日线就绪 {len(prices)} 只")

    ev = attach_forward(lhb, prices)
    log(f"可评估事件 {len(ev)} 条")
    if ev.empty:
        return

    bench = build_benchmark(prices)
    results = {}

    print("\n" + "=" * 96)
    print("龙虎榜事件 · 严格口径（T+1 开盘买入）")
    print("=" * 96)
    hdr = f"{'策略':<40}{'样本':>7}{'胜率':>8}{'均收':>9}{'盈亏比':>7}{'3日均':>9}{'5日均':>9}{'判定':>5}"
    print(hdr)
    print("-" * 96)

    def show(m):
        if m.get("skip"):
            print(f"{m['label']:<40}{m['n']:>7}   样本不足")
            return
        print(f"{m['label']:<40}{m['n']:>7}{m['win1']:>7.1f}%{m['avg1']:>+9.3f}"
              f"{m['pf1']:>7.2f}{m['avg3']:>+9.3f}{m['avg5']:>+9.3f}"
              f"{'  ✅' if m['pass'] else '  ❌':>5}")

    # E0 全部上榜
    m = evaluate(ev, "全部上榜", bench); results["all"] = m; show(m)

    # E1 净买入 > 0
    if "net_buy" in ev.columns:
        for th in (0, 3e7, 5e7, 1e8):
            sub = ev[ev["net_buy"] > th]
            m = evaluate(sub, f"净买入 > {th/1e4:.0f}万", bench)
            results[f"net_buy_gt_{th}"] = m; show(m)

    # E2 净卖出
    if "net_buy" in ev.columns:
        sub = ev[ev["net_buy"] < 0]
        m = evaluate(sub, "净卖出（对照）", bench); results["net_sell"] = m; show(m)

    # E3 净买额占比
    if "net_buy_ratio" in ev.columns:
        for th in (5, 10, 20):
            sub = ev[ev["net_buy_ratio"] >= th]
            m = evaluate(sub, f"净买占比 ≥ {th}%", bench)
            results[f"net_ratio_{th}"] = m; show(m)

    # E4 净买入 + 涨幅温和（避免追高）
    if "net_buy" in ev.columns and "chg" in ev.columns:
        sub = ev[(ev["net_buy"] > 0) & ev["chg"].between(-3, 5)]
        m = evaluate(sub, "净买入 + 涨幅 -3%~5%", bench)
        results["net_buy_calm"] = m; show(m)

        sub = ev[(ev["net_buy"] > 0) & (ev["chg"] > 5)]
        m = evaluate(sub, "净买入 + 涨幅 >5%（追高对照）", bench)
        results["net_buy_chase"] = m; show(m)

    # E5 净买入 + 小市值
    if "net_buy" in ev.columns and "float_mv" in ev.columns:
        sub = ev[(ev["net_buy"] > 0) & (ev["float_mv"] < 1e10)]
        m = evaluate(sub, "净买入 + 流通市值<100亿", bench)
        results["net_buy_small"] = m; show(m)

    print("=" * 96)

    p = os.path.join(BASE, a.out)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "range": [a.start, a.end], "results": results},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"已保存 {p}")


if __name__ == "__main__":
    main()
