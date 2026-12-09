"""方向2 · 日内因子（分钟级数据）

核心思路：日线量价已被充分挖掘，日内微观结构（开盘竞价、尾盘异动、
分时强度、量能分布）可能还有未被定价的信息。

因子清单（全部只用 T 日及之前的数据，严格无前视）：
  I1 盘中强度   close / vwap - 1         （收盘相对均价，强于均价=资金承接）
  I2 尾盘异动   最后30分钟收益
  I3 开盘跳空   (开盘 - 昨收) / 昨收
  I4 日内动量   上午涨跌 vs 下午涨跌（下午走强=有资金）
  I5 分时波动   日内分钟收益标准差
  I6 量能集中   尾盘成交量占比（尾盘放量=主力行为）

评估：T 日盘中因子 → T+1 开盘买入 → T+1/T+3 收盘卖出

数据源：东财 5 分钟 K 线（akshare），腾讯分时（备用）

用法:
  python intraday_factors.py --sample 150 --days 60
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

HOLD = (1, 3)


# ==========================================================
# 5分钟数据获取
# ==========================================================
def fetch_min5(code: str, days: int = 40) -> pd.DataFrame:
    """5 分钟 K 线：TdxAiData 主源（Linux 可用，225 交易日），新浪兜底"""
    code = str(code).zfill(6)

    # ---- 主源：TdxAiData ----
    try:
        from tdxaidata import tqs
        suffix = "SH" if code[0] in "6" else ("SZ" if code[0] in "023" else "BJ")
        d = tqs.get_market_data(
            field_list=["Open", "High", "Low", "Close", "Volume", "Amount"],
            stock_list=[f"{code}.{suffix}"],
            period="5m",
            start_time="20250101",
            end_time="20260101",
        )
        if d and "Close" in d and not d["Close"].empty:
            cl = d["Close"].iloc[:, 0]
            out = pd.DataFrame({
                "dt": pd.to_datetime(cl.index),
                "open": d["Open"].iloc[:, 0].to_numpy(dtype=float),
                "high": d["High"].iloc[:, 0].to_numpy(dtype=float),
                "low": d["Low"].iloc[:, 0].to_numpy(dtype=float),
                "close": cl.to_numpy(dtype=float),
                "volume": d["Volume"].iloc[:, 0].to_numpy(dtype=float),
            })
            amt = d.get("Amount")
            out["amount"] = (amt.iloc[:, 0].to_numpy(dtype=float)
                             if amt is not None and not amt.empty
                             else out["volume"] * out["close"])
            out = out.dropna(subset=["close"])
            out["date"] = out["dt"].dt.date
            if len(out) > 50:
                return out.sort_values("dt").reset_index(drop=True)
    except Exception:
        pass

    # ---- 兜底：新浪 ----
    import requests
    sym = ("sh" if code[0] in "6" else ("sz" if code[0] in "023" else "bj")) + code
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol={sym}&scale=5&ma=no&datalen=5000"
    )
    try:
        r = requests.get(
            url, timeout=10,
            headers={"User-Agent": "Mozilla/5.0",
                     "Referer": "https://finance.sina.com.cn"},
        )
        arr = requests.models.complexjson.loads(r.text.strip() or "[]")
        if not arr:
            return pd.DataFrame()
        df = pd.DataFrame(arr).rename(columns={"day": "dt"})
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["amount"] = df["volume"] * df["close"]
        df["dt"] = pd.to_datetime(df["dt"])
        df["date"] = df["dt"].dt.date
        return df.sort_values("dt").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def daily_from_min(df: pd.DataFrame) -> pd.DataFrame:
    """从分钟数据聚合出日线（用于前向收益）"""
    if df is None or df.empty:
        return pd.DataFrame()
    g = df.groupby("date")
    out = pd.DataFrame({
        "date": list(g.groups.keys()),
        "open": g["open"].first().to_numpy(),
        "close": g["close"].last().to_numpy(),
        "high": g["high"].max().to_numpy(),
        "low": g["low"].min().to_numpy(),
        "volume": g["volume"].sum().to_numpy(),
        "amount": g["amount"].sum().to_numpy() if "amount" in df.columns else 0.0,
    })
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values("date").reset_index(drop=True)


# ==========================================================
# 日内因子计算
# ==========================================================
def intraday_factors(df: pd.DataFrame) -> pd.DataFrame:
    """对每个交易日计算日内因子"""
    if df is None or df.empty:
        return pd.DataFrame()
    rows = []
    for d, g in df.groupby("date"):
        g = g.sort_values("dt")
        if len(g) < 20:
            continue
        o = g["open"].to_numpy(dtype=float)
        c = g["close"].to_numpy(dtype=float)
        h = g["high"].to_numpy(dtype=float)
        l = g["low"].to_numpy(dtype=float)
        v = g["volume"].to_numpy(dtype=float)
        amt = g["amount"].to_numpy(dtype=float) if "amount" in g.columns else None

        day_open, day_close = o[0], c[-1]
        day_high, day_low = h.max(), l.max() if False else l.min()
        total_vol = v.sum()
        if total_vol <= 0 or day_close <= 0:
            continue

        # I1 盘中强度：收盘 vs 成交均价
        if amt is not None and amt.sum() > 0:
            vwap = amt.sum() / total_vol
        else:
            vwap = np.average(c, weights=v) if v.sum() > 0 else day_close
        strength = (day_close / vwap - 1) * 100 if vwap > 0 else 0.0

        # I2 尾盘异动：最后 6 根 5分钟 K（30分钟）
        tail_n = min(6, len(c))
        tail_ret = (day_close / c[-tail_n - 1] - 1) * 100 if len(c) > tail_n else 0.0

        # I3 开盘跳空（相对当日开盘价与日内前30分钟）
        first_n = min(6, len(c))
        open_mom = (c[first_n - 1] / day_open - 1) * 100 if day_open > 0 else 0.0

        # I4 日内动量：上午 vs 下午
        mid = len(c) // 2
        am_ret = (c[mid - 1] / day_open - 1) * 100 if mid > 0 and day_open > 0 else 0.0
        pm_ret = (day_close / c[mid - 1] - 1) * 100 if mid > 0 and c[mid - 1] > 0 else 0.0

        # I5 分时波动
        mret = np.diff(c) / np.maximum(c[:-1], 1e-9) * 100
        volatility = float(np.nanstd(mret)) if len(mret) else 0.0

        # I6 量能集中：尾盘成交量占比
        tail_vol_ratio = float(v[-tail_n:].sum() / total_vol) if total_vol > 0 else 0.0

        # I7 日内位置（收盘在日内高低点位置）
        pos = (day_close - day_low) / (day_high - day_low) if day_high > day_low else 0.5

        # I8 振幅
        amp = (day_high - day_low) / day_open * 100 if day_open > 0 else 0.0

        rows.append({
            "date": d,
            "day_open": day_open, "day_close": day_close,
            "strength": strength, "tail_ret": tail_ret, "open_mom": open_mom,
            "am_ret": am_ret, "pm_ret": pm_ret, "volatility": volatility,
            "tail_vol_ratio": tail_vol_ratio, "pos": pos, "amp": amp,
        })
    return pd.DataFrame(rows)


# ==========================================================
# 评估
# ==========================================================
def spearman(a, b):
    x, y = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=150)
    ap.add_argument("--out", default="results/intraday.json")
    a = ap.parse_args()
    log = print

    from data.fetcher import fetch_universe
    import yaml
    CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))

    uni = fetch_universe(CFG)
    step = max(1, len(uni) // a.sample)
    codes = uni[::step][:a.sample]
    log(f"=== 方向2 日内因子测试，样本 {len(codes)} 只 ===")

    parts = []
    ok = 0

    def work(code):
        df = fetch_min5(code)
        if df.empty:
            return None
        f = intraday_factors(df)
        dl = daily_from_min(df)
        if f.empty or dl.empty:
            return None
        f["code"] = code
        # 挂前向收益（T+1 开盘买）
        dl = dl.reset_index(drop=True)
        o = dl["open"].to_numpy(float)
        c = dl["close"].to_numpy(float)
        idx = {d: i for i, d in enumerate(dl["date"])}
        fwd = []
        for _, r in f.iterrows():
            i = idx.get(r["date"])
            if i is None or i + 1 >= len(dl):
                fwd.append((np.nan, np.nan))
                continue
            buy = o[i + 1]
            if buy <= 0:
                fwd.append((np.nan, np.nan))
                continue
            r1 = (c[i + 1] / buy - 1) * 100 if i + 1 < len(dl) else np.nan
            r3 = (c[i + 3] / buy - 1) * 100 if i + 3 < len(dl) else np.nan
            fwd.append((r1, r3))
        f["ret1"] = [x[0] for x in fwd]
        f["ret3"] = [x[1] for x in fwd]
        return f

    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, p in enumerate(ex.map(work, codes)):
            if p is not None and not p.empty:
                parts.append(p)
                ok += 1
            if (i + 1) % 30 == 0:
                log(f"  进度 {i+1}/{len(codes)}，成功 {ok}")

    if not parts:
        log("无分钟数据")
        return
    panel = pd.concat(parts, ignore_index=True)
    log(f"面板 {len(panel)} 行 / {panel['code'].nunique()} 只 / {panel['date'].nunique()} 天")

    factors = ["strength", "tail_ret", "open_mom", "am_ret", "pm_ret",
               "volatility", "tail_vol_ratio", "pos", "amp"]

    print("\n" + "=" * 92)
    print("【1】日内因子截面 IC（对 T+1 开盘买入收益）")
    print("=" * 92)
    print(f"{'因子':<18}{'IC(1日)':>10}{'IC(3日)':>10}{'IC>0天占比':>12}{'天数':>6}")
    print("-" * 92)
    ic_res = {}
    for f in factors:
        ic1, ic3 = [], []
        for _, g in panel.groupby("date"):
            gg = g[[f, "ret1", "ret3"]].dropna()
            if len(gg) < 20:
                continue
            a1 = spearman(gg[f], gg["ret1"])
            if np.isfinite(a1):
                ic1.append(a1)
            a3 = spearman(gg[f], gg["ret3"])
            if np.isfinite(a3):
                ic3.append(a3)
        if len(ic1) < 5:
            print(f"{f:<18}   样本不足")
            continue
        ic1, ic3 = np.array(ic1), np.array(ic3)
        ic_res[f] = {"ic1": float(ic1.mean()), "ic3": float(ic3.mean()),
                     "ic_win": float((ic1 > 0).mean() * 100), "days": len(ic1)}
        print(f"{f:<18}{ic1.mean():>+10.4f}{ic3.mean():>+10.4f}"
              f"{(ic1>0).mean()*100:>11.1f}%{len(ic1):>6}")

    # 分档测试：选 IC 绝对值最大的因子做五档
    print("\n" + "=" * 92)
    print("【2】分档测试（按因子值分5档，看收益单调性）")
    print("=" * 92)
    good = [f for f in ic_res if abs(ic_res[f]["ic1"]) > 0.01]
    if not good:
        good = list(ic_res.keys())[:3]
    for f in good:
        print(f"\n--- {f} (IC1={ic_res[f]['ic1']:+.4f}) ---")
        df = panel[[f, "ret1", "date"]].dropna()
        df["q"] = df.groupby("date")[f].transform(
            lambda s: pd.qcut(s.rank(method="first"), 5, labels=False, duplicates="drop")
        )
        stat = df.groupby("q")["ret1"].agg(["mean", "count"])
        stat["win"] = df.groupby("q")["ret1"].apply(lambda s: (s > 0).mean() * 100)
        for q, row in stat.iterrows():
            print(f"  Q{int(q)}: 均{row['mean']:+.3f}%  胜{row['win']:.1f}%  n={int(row['count'])}")

    p = os.path.join(BASE, a.out)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "sample": a.sample, "ic": ic_res},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
