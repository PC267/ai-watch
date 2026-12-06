"""财务因子引擎（基于 TdxAiData 财务数据）

财务字段（FN 码，来自通达信专业数据）：
  FN134  净利润
  FN183  营业收入增长率(%)
  FN184  净利润增长率(%)
  FN197  净资产收益率 ROE(%)
  FN199  销售净利率(%)
  FN200  总资产净利率(%)
  FN202  销售毛利率(%)
  FN210  资产负债率(%)
  FN206  扣非净利润

因子设计（截面标准化，方向由 IC 检验确定）：
  growth   营收/净利增速   (FN183, FN184)
  quality  ROE/净利率/毛利  (FN197, FN199, FN202)
  leverage 资产负债率       (FN210，负向)
  profit   扣非净利润绝对量  (FN206)

用法:
  python financial_factors.py --test-ic       # 因子 IC 检验
  python financial_factors.py --bt            # 财务因子回测
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

CFG = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))

FIN_FIELDS = ["FN134", "FN183", "FN184", "FN197", "FN199", "FN200", "FN202", "FN206", "FN210"]

# 财务字段中文名
FIN_NAME = {
    "FN134": "净利润", "FN183": "营收增速", "FN184": "净利增速",
    "FN197": "ROE", "FN199": "销售净利率", "FN200": "总资产净利率",
    "FN202": "销售毛利率", "FN206": "扣非净利润", "FN210": "资产负债率",
}


def fetch_financial(codes: list[str], start: str = "20230101",
                    end: str = "20261231", log=print) -> pd.DataFrame:
    """批量拉财务数据，返回长表 [code, tag_time, announce_time, FN*]"""
    from tdxaidata import tqs

    codes = [str(c).zfill(6) for c in codes]
    syms = [f"{c}.{'SH' if c[0]=='6' else ('SZ' if c[0] in '023' else 'BJ')}" for c in codes]
    frames = []
    B = 20
    for i in range(0, len(syms), B):
        chunk = syms[i:i + B]
        try:
            d = tqs.get_financial_data(
                stock_list=chunk, field_list=FIN_FIELDS,
                start_time=start, end_time=end,
            )
        except Exception as e:
            log(f"  批次 {i//B} 失败: {type(e).__name__}")
            continue
        for sym, v in d.items():
            code = sym.split(".")[0]
            if isinstance(v, pd.DataFrame) and not v.empty:
                df = v.copy()
                df["code"] = code
                frames.append(df)
        if (i // B + 1) % 3 == 0:
            log(f"  财务进度 {i+B}/{len(syms)}")
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    for f in FIN_FIELDS:
        if f in out.columns:
            out[f] = pd.to_numeric(out[f], errors="coerce")
    out["tag_time"] = pd.to_datetime(out["tag_time"], errors="coerce")
    return out


# ==========================================================
# 财务因子合成
# ==========================================================
def compute_fin_factors(fin: pd.DataFrame) -> pd.DataFrame:
    """在单个报告期上合成财务因子（0~5 分）"""
    d = fin.copy()
    # 避免除0/异常（容忍缺失字段）
    for f in FIN_FIELDS:
        if f in d.columns:
            d[f] = d[f].replace([np.inf, -np.inf], np.nan)

    def _rank(col, reverse=False):
        if col not in d.columns:
            return pd.Series(0.5, index=d.index)
        r = d[col].rank(pct=True, na_option="keep").fillna(0.5)
        return (1 - r) if reverse else r

    # growth: 营收增速 + 净利增速（越高越好）
    d["g_growth"] = (_rank("FN183") + _rank("FN184")) / 2
    # quality: ROE + 净利率 + 毛利率（越高越好）
    d["g_quality"] = (_rank("FN197") + _rank("FN199") + _rank("FN202")) / 3
    # leverage: 资产负债率（越高越差，负向）
    d["g_leverage"] = _rank("FN210", reverse=True)
    # profit: 扣非净利绝对量（越大越稳）
    d["g_profit"] = _rank("FN206")

    d["fin_score"] = (
        d["g_growth"] * 0.30 + d["g_quality"] * 0.30 +
        d["g_leverage"] * 0.15 + d["g_profit"] * 0.25
    ) * 5
    return d


def fin_factors_for_code(fin_df: pd.DataFrame, code: str, asof: pd.Timestamp) -> dict:
    """取某股票在 asof 日期前最新的财务因子"""
    sub = fin_df[(fin_df["code"] == code) & (fin_df["tag_time"] <= asof)]
    if sub.empty:
        return {}
    # 取最新报告期
    latest = sub.sort_values("tag_time").iloc[-1]
    out = {f"fin_{k}": float(latest[k]) for k in
           ("FN183", "FN184", "FN197", "FN199", "FN200", "FN202", "FN210")}
    out["fin_tag"] = str(latest["tag_time"].date())
    out["fin_score"] = float(latest["fin_score"])
    return out


def load_snapshot(path: str | None = None) -> dict:
    """加载财务快照（最新报告期因子），供页面/扫描展示

    返回 {code: {FN183, FN184, FN197, FN199, FN202, FN210, fin_score, tag}}
    """
    path = path or os.path.join(BASE, "results", "fin_snapshot.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def fin_tags(row: dict) -> dict:
    """把财务因子转成可读的中性描述标签"""
    out = {}
    for k, name in (("FN183", "营收增速"), ("FN184", "净利增速"),
                    ("FN197", "ROE"), ("FN202", "毛利率"), ("FN210", "资产负债率")):
        v = row.get(k)
        if v is not None and isinstance(v, (int, float)) and np.isfinite(v):
            out[name] = round(float(v), 1)
    return out



def fetch_financial_ak(codes: list[str], log=print) -> pd.DataFrame:
    """用 akshare 同花顺接口拉财务历史（免费，绕过 TdxAiData 积分）

    返回长表 [code, tag_time, 净利润, 营收增速, 净利增速, ROE, 毛利率, 资产负债率, ...]
    """
    import akshare as ak

    codes = [str(c).zfill(6) for c in codes]
    frames = []
    for i, code in enumerate(codes):
        try:
            df = ak.stock_financial_abstract(symbol=code)
            if df is None or df.empty:
                continue
            df = df.rename(columns={
                "报告期": "tag_time",
                "净利润同比增长率": "FN184",
                "营业总收入同比增长率": "FN183",
                "净资产收益率": "FN197",
                "销售净利率": "FN199",
                "销售毛利率": "FN202",
                "资产负债率": "FN210",
            })
            keep = [c2 for c2 in ("tag_time", "FN183", "FN184", "FN197", "FN199", "FN202", "FN210")
                    if c2 in df.columns]
            df = df[keep].copy()
            df["code"] = code
            df["tag_time"] = pd.to_datetime(df["tag_time"], errors="coerce")
            for c2 in keep:
                if c2 != "tag_time":
                    df[c2] = pd.to_numeric(df[c2].astype(str).str.replace("%", "", regex=False),
                                           errors="coerce")
            # 净利润同比可能带"亿"等，需处理
            df = df.dropna(subset=["tag_time"])
            frames.append(df)
        except Exception as e:
            if log and i % 20 == 0:
                log(f"  {code} 财务失败: {type(e).__name__}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)

def spearman(a, b) -> float:
    x, y = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--mode", default="ic", choices=["ic", "bt", "full"])
    ap.add_argument("--out", default="results/financial.json")
    a = ap.parse_args()
    log = print

    from data.tdx_local import list_codes
    def is_stock(c):
        return str(c).zfill(6).startswith(
            ("600", "601", "603", "605", "000", "001", "002", "003", "300", "301", "688"))
    allc = [c for c in (list_codes("sh", "day") + list_codes("sz", "day")) if is_stock(c)]
    step = max(1, len(allc) // a.sample)
    codes = allc[::step][: a.sample]
    log(f"样本 {len(codes)} 只，拉取财务数据...")

    t0 = time.time()
    fin = fetch_financial(codes, log=log)
    log(f"财务数据 {len(fin)} 行 / {fin['code'].nunique()} 只 / 耗时 {time.time()-t0:.0f}s")
    if fin.empty:
        return

    # 合成因子
    fin = compute_fin_factors(fin)
    print("\n=== 财务因子样例（最新报告期）===")
    latest_tag = fin["tag_time"].max()
    print(f"最新报告期: {latest_tag.date()}")
    latest = fin[fin["tag_time"] == latest_tag].sort_values("fin_score", ascending=False)
    print(latest[["code", "FN183", "FN184", "FN197", "FN202", "FN210", "fin_score"]].head(8).to_string())

    # 保存
    p = os.path.join(BASE, a.out)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "sample": a.sample, "latest_report": str(latest_tag.date())},
                  f, ensure_ascii=False, indent=2, default=str)
    log(f"\n已保存 {p}")
    print(f"  全样本财务因子已就绪，可用 compute_fin_factors 接入评分")


if __name__ == "__main__":
    main()
