AI 盯盘 MVP 开发方案
1. 项目简介
本项目实现一个 A 股实时盯盘 MVP，链路为：

实时行情获取 → 多因子初筛 → 均线确认 → 结果落盘 → 飞书推送 → Streamlit 网页展示

先跑通规则筛选，后续可迭代为 LLM 归因、模型筛选和回测体系。

2. 项目结构
txt
ai-watch/
├── requirements.txt
├── config.yaml
├── main.py                 # 入口：定时/单次扫描
├── data/
│   └── fetcher.py          # 行情获取（akshare）
├── engine/
│   ├── factors.py          # 因子计算
│   └── screener.py         # 筛选引擎
├── notify/
│   └── Winxin.py           # 微信器人推送
├── results/                # 扫描结果落盘
└── web/
    └── app.py              # Streamlit 展示
3. 依赖安装
requirements.txt

txt
akshare>=1.14.0
pandas>=2.0.0
requests>=2.31.0
pyyaml>=6.0
schedule>=1.2.0
streamlit>=1.35.0
安装命令：

bash
pip install -r requirements.txt
4. 配置文件
config.yaml

yaml
# 实时因子初筛阈值（全部可调）
screen:
  min_volume_ratio: 1.5      # 量比下限
  min_speed: 0.3             # 5分钟涨速下限（%）
  min_turnover: 1.0          # 换手率下限（%）
  max_turnover: 15.0         # 换手率上限（%）
  min_change: 1.0            # 当日涨幅下限（%）
  max_change: 9.0            # 当日涨幅上限（%），避开涨停
  min_float_mv: 2000000000   # 流通市值下限（元），20亿
  exclude_keywords: ["ST", "退", "N", "C"]  # 排除新股/ST

# 均线确认
ma:
  short: 5
  long: 20
  require_bull: true         # 要求 MA5 > MA20

# 扫描频率（分钟）
scan_interval_min: 5

# 飞书机器人 webhook（留空则不推送）
feishu_webhook: ""

# 历史数据并发数
max_workers: 5
5. 数据层
data/fetcher.py

python
import akshare as ak
import pandas as pd
from datetime import datetime, timedelta


def fetch_spot() -> pd.DataFrame:
    """获取全市场 A 股实时行情（东方财富源）"""
    df = ak.stock_zh_a_spot_em()

    rename = {
        "代码": "code",
        "名称": "name",
        "最新价": "price",
        "涨跌幅": "change_pct",
        "涨速": "speed",
        "量比": "volume_ratio",
        "换手率": "turnover",
        "流通市值": "float_mv",
        "成交额": "amount",
    }
    df = df.rename(columns=rename)

    keep = [
        "code", "name", "price", "change_pct", "speed",
        "volume_ratio", "turnover", "float_mv", "amount",
    ]
    return df[[c for c in keep if c in df.columns]]


def fetch_hist(code: str, days: int = 60) -> pd.DataFrame:
    """获取单只股票前复权日线"""
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days * 2)).strftime("%Y%m%d")

    df = ak.stock_zh_a_hist(
        symbol=code,
        period="daily",
        start_date=start,
        end_date=end,
        adjust="qfq",
    )
    return df.rename(columns={"收盘": "close", "日期": "date"})[["date", "close"]]
6. 因子计算层
engine/factors.py

python
import pandas as pd


def add_ma(hist: pd.DataFrame, short: int, long: int) -> pd.DataFrame:
    hist = hist.copy()
    hist["ma_short"] = hist["close"].rolling(short).mean()
    hist["ma_long"] = hist["close"].rolling(long).mean()
    return hist


def ma_bull(hist: pd.DataFrame, short: int, long: int) -> bool:
    """最后一根K线是否满足 MA短 > MA长"""
    if len(hist) < long:
        return False

    h = add_ma(hist, short, long)
    last = h.iloc[-1]

    return (
        pd.notna(last["ma_short"])
        and pd.notna(last["ma_long"])
        and last["ma_short"] > last["ma_long"]
    )
7. 筛选引擎
engine/screener.py

python
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

from data.fetcher import fetch_hist
from engine.factors import ma_bull


def screen_spot(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["screen"]
    df = df.copy()

    # 排除 ST/退市/新股
    mask = ~df["name"].str.contains("|".join(s["exclude_keywords"]), na=False)
    df = df[mask & (df["price"] > 0)]

    cond = (
        (df["volume_ratio"] >= s["min_volume_ratio"])
        & (df["speed"] >= s["min_speed"])
        & (df["turnover"] >= s["min_turnover"])
        & (df["turnover"] <= s["max_turnover"])
        & (df["change_pct"] >= s["min_change"])
        & (df["change_pct"] <= s["max_change"])
        & (df["float_mv"] >= s["min_float_mv"])
    )

    return df[cond].sort_values("volume_ratio", ascending=False)


def confirm_ma(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """对初筛结果逐只拉历史K线，确认均线多头"""
    ma_cfg = cfg["ma"]
    results = []

    def check(row):
        try:
            hist = fetch_hist(row["code"])
            if ma_bull(hist, ma_cfg["short"], ma_cfg["long"]):
                return row.to_dict()
        except Exception:
            return None
        return None

    with ThreadPoolExecutor(max_workers=cfg["max_workers"]) as ex:
        futures = {ex.submit(check, row): row for _, row in df.iterrows()}

        for f in as_completed(futures):
            r = f.result()
            if r:
                results.append(r)

    return pd.DataFrame(results)
8. 飞书推送
notify/feishu.py

python
import requests


def push(webhook: str, rows: list[dict]) -> bool:
    if not webhook or not rows:
        return False

    lines = ["**AI盯盘信号**"]

    for r in rows:
        lines.append(
            f"- {r['code']} {r['name']} | 涨{r['change_pct']:.1f}% "
            f"| 量比{r['volume_ratio']:.1f} | 换手{r['turnover']:.1f}%"
        )

    payload = {
        "msg_type": "text",
        "content": {"text": "\n".join(lines)},
    }

    try:
        resp = requests.post(webhook, json=payload, timeout=5)
        return resp.status_code == 200
    except Exception:
        return False
9. 主入口
main.py

python
import argparse
import json
import os
import time
from datetime import datetime

import schedule
import yaml

from data.fetcher import fetch_spot
from engine.screener import screen_spot, confirm_ma
from notify.feishu import push

BASE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


def scan():
    print(f"[{datetime.now():%H:%M:%S}] 开始扫描...")

    spot = fetch_spot()
    candidates = screen_spot(spot, CFG)
    print(f"  实时初筛：{len(candidates)} 只")

    final = confirm_ma(candidates, CFG) if len(candidates) else candidates
    print(f"  均线确认后：{len(final)} 只")

    # 用 to_json 再 loads，避免 numpy 类型无法序列化
    rows = (
        json.loads(final.to_json(orient="records", force_ascii=False))
        if len(final)
        else []
    )

    out = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(rows),
        "rows": rows,
    }

    os.makedirs(os.path.join(BASE, "results"), exist_ok=True)
    with open(
        os.path.join(BASE, "results", "latest.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    if rows:
        push(CFG["feishu_webhook"], rows)


def is_trading_time():
    now = datetime.now()

    if now.weekday() >= 5:
        return False

    t = now.strftime("%H:%M")
    return ("09:30" <= t <= "11:30") or ("13:00" <= t <= "15:00")


def job():
    if is_trading_time():
        scan()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="只扫描一次")
    args = ap.parse_args()

    if args.once:
        scan()
    else:
        print(
            f"定时扫描已启动，间隔 {CFG['scan_interval_min']} 分钟，"
            "仅交易时段执行"
        )
        schedule.every(CFG["scan_interval_min"]).minutes.do(job)

        while True:
            schedule.run_pending()
            time.sleep(30)
10. 网页展示
web/app.py

python
import json
import os

import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="AI盯盘", layout="wide")
st.title("AI盯盘 · 实时信号")

path = os.path.join(BASE, "results", "latest.json")

if not os.path.exists(path):
    st.info("暂无扫描结果，请先运行 `python main.py --once`")
    st.stop()

with open(path, encoding="utf-8") as f:
    data = json.load(f)

st.caption(f"最近扫描：{data['time']}　命中 {data['count']} 只")

if data["rows"]:
    df = pd.DataFrame(data["rows"])
    st.dataframe(
        df[
            [
                "code", "name", "price", "change_pct", "speed",
                "volume_ratio", "turnover", "float_mv",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.warning("本轮无信号")
11. 运行步骤
bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 单次扫描（先验证链路）
python main.py --once

# 3. 启动定时扫描（交易时段每5分钟）
python main.py

# 4. 另开终端启动网页
streamlit run web/app.py
飞书推送：把 config.yaml 里的 feishu_webhook 填上群机器人地址即可，不填则不推送。

12. 当前 MVP 的边界
已经具备：

全市场实时行情获取

多因子初筛

均线多头确认

结果落盘

飞书推送

Streamlit 网页展示

还缺的，按优先级：

因子持久化与回测

当前只存 latest.json

建议每天收盘把结果追加到 results/history.csv

积累两周后计算每个因子的命中率和次日收益，用于调阈值

AI 归因

筛选出结果后调用 LLM 生成一句简短归因

示例：“放量突破 20 日线，换手温和”

附在飞书消息里，提升“AI”体感

替换筛选逻辑为模型

等历史信号积累够了

把阈值规则换成逻辑回归或 LightGBM 二分类

标签：次日是否上涨

特征：因子值

性能优化

confirm_ma 逐只拉历史 K 线，命中多时偏慢

可每天收盘后批量缓存日线到本地 SQLite

盘中只做增量更新

13. 风险提示
本项目定位为个人研究工具，所有筛选结果仅作为信息参考，不构成交易建议。A 股实时盯盘涉及行情数据稳定性、筛选逻辑过拟合风险以及合规边界，实盘使用前请自行充分验证。

