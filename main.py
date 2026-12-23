"""AI 盯盘 · 主入口

用法:
  python main.py --warm            # 收盘后预热全市场日线缓存（一次性）
  python main.py --once            # 单次扫描（验证链路）
  python main.py                   # 常驻定时扫描（交易时段内生效）
  python main.py --once --no-limit # 单次扫描（全量候选，不截断）

产物:
  results/latest.json     最新一轮结果（页面读取）
  results/signals.csv     当日信号流水（去重累积）
  results/state.json      漏斗统计 / 策略分布 / 运行日志
  logs/run.log            运行日志
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import yaml

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from data.fetcher import fetch_spot, fetch_universe, warm_cache  # noqa: E402
from engine.screener import (  # noqa: E402
    funnel_filter,
    run_pipeline,
    strategy_stats,
)
from notify.pusher import push_all, METRICS as PUSH_METRICS  # noqa: E402
from engine.observe_archive import append_records, prune  # noqa: E402

CFG_PATH = os.environ.get("AW_CONFIG", os.path.join(BASE, "config.yaml"))


def load_cfg() -> dict:
    with open(CFG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_cfg()
USE_INTRADAY = False


# ==========================================================
# 日志
# ==========================================================
class RunLog:
    """环形运行日志：内存 list + 文件追加"""

    def __init__(self, path: str, max_lines: int = 200):
        self.path = path
        self.max_lines = max_lines
        self.lines: list[dict] = []
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def add(self, msg: str, level: str = "info") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        item = {"t": ts, "msg": msg, "level": level}
        self.lines.append(item)
        if len(self.lines) > self.max_lines:
            self.lines = self.lines[-self.max_lines:]
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line)
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


RUNLOG = RunLog(
    os.path.join(BASE, CFG.get("runtime", {}).get("log_file", "logs/run.log")),
    CFG.get("runtime", {}).get("log_lines", 200),
)


# ==========================================================
# 状态落盘
# ==========================================================
def _p(name: str) -> str:
    rt = CFG.get("runtime", {})
    p = rt.get(name, name)
    return p if os.path.isabs(p) else os.path.join(BASE, p)


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_state() -> dict:
    try:
        with open(_p("state_file"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ==========================================================
# 信号流水累积
# ==========================================================
def append_signals(rows: list[dict]) -> int:
    """把本轮信号写入 signals.csv（同日同标的以最新一次为准，覆盖旧记录）。

    规则：
      - 当日同一 code+strategy 多次出现 → 只保留**最新时间**那一条，旧行删除
      - 其他日期与其他标的的记录原样保留（只增不删）
    返回本轮新增/更新的条数。
    """
    import csv

    path = _p("signals_file")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")

    # ---- 读入现有记录，按「日期|代码|策略」建索引 ----
    fieldnames = ["date", "time", "code", "name", "price", "change_pct",
                  "turnover", "strategy", "score", "shape", "reason", "board"]
    existing: dict[str, dict] = {}
    order: list[str] = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                rd = csv.DictReader(f)
                if rd.fieldnames:
                    fieldnames = rd.fieldnames
                for rec in rd:
                    key = f"{rec.get('date','')}|{rec.get('code','')}|{rec.get('strategy','')}"
                    if key not in existing:
                        order.append(key)
                    existing[key] = rec
        except Exception:
            existing, order = {}, []

    # ---- 本轮记录覆盖写入（最新覆盖旧）----
    n_updated = 0
    for r in rows:
        key = f"{today}|{r['code']}|{r['strategy']}"
        rec = {
            "date": today,
            "time": r.get("time", ""),
            "code": r["code"],
            "name": r["name"],
            "price": r["price"],
            "change_pct": r["change_pct"],
            "turnover": r["turnover"],
            "strategy": r["strategy"],
            "score": r["score"],
            "shape": r.get("shape", ""),
            "reason": r.get("reason", ""),
            "board": r.get("board", ""),
        }
        if key not in existing:
            order.append(key)
        existing[key] = rec
        n_updated += 1

    if not n_updated:
        return 0

    # ---- 整表重写（原子替换）----
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for key in order:
            w.writerow(existing[key])
    os.replace(tmp, path)
    return n_updated


# ==========================================================
# 扫描
# ==========================================================
def scan(limit: int | None = None) -> dict:
    t0 = time.time()
    RUNLOG.add("开始扫描 ...", "scan")

    res = run_pipeline(CFG, limit=limit, log=lambda m: RUNLOG.add(m, "funnel"),
                       use_intraday=USE_INTRADAY)

    if res.get("error"):
        RUNLOG.add(f"扫描失败：{res['error']}", "error")
        return res

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for r in res["rows"]:
        r["time"] = now

    # 策略分布
    st_stats = strategy_stats(res["rows"], CFG)

    # 当日累计
    state = _load_state()
    today = datetime.now().strftime("%Y-%m-%d")
    if state.get("date") != today:
        state = {"date": today, "processed": 0, "signals": 0, "rounds": 0, "deleted": 0}
    new_cnt = append_signals(res["rows"])
    state["processed"] = int(state.get("processed", 0)) + int(res.get("checked", 0))
    state["signals"] = int(state.get("signals", 0)) + new_cnt
    state["rounds"] = int(state.get("rounds", 0)) + 1
    state["deleted"] = int(state.get("deleted", 0)) + int(res["stats"].get("funnel_drop", 0))

    # 结果落盘
    latest = {
        "time": now,
        "elapsed": round(time.time() - t0, 2),
        "source": res["stats"].get("source", ""),
        "universe": res.get("universe", 0),
        "funnel": res.get("funnel", 0),
        "checked": res.get("checked", 0),
        "count": len(res["rows"]),
        "stats": res["stats"],
        "rows": res["rows"],
        "strategies": st_stats,
        # metrics 以 .env 为优先源（pusher 已合并 .env 与 config 的回退值）
        "metrics": PUSH_METRICS or CFG.get("metrics", {}),
        "today": {
            "date": today,
            "processed": state["processed"],
            "signals": state["signals"],
            "rounds": state["rounds"],
            "deleted": state["deleted"],
        },
        "log": RUNLOG.lines[-40:],
    }
    # ---- 保护：异常空轮次不覆盖已有当日数据 ----
    # 场景：开盘首轮行情不全、行情源临时故障 → checked=0 或 universe 异常偏小。
    # 此时保留上一轮的 latest.json，避免页面显示被清空。
    keep_prev = False
    if int(res.get("checked", 0)) <= 0 and int(res.get("universe", 0)) < 1000:
        try:
            with open(_p("latest_file"), encoding="utf-8") as f:
                prev = json.load(f)
            if prev.get("today", {}).get("date") == today and prev.get("count", 0) > 0:
                keep_prev = True
        except Exception:
            pass

    if keep_prev:
        RUNLOG.add(
            f"本轮数据异常（候选 {res.get('checked',0)} 只 / 全市场 {res.get('universe',0)} 只），"
            f"保留上一轮结果，不覆盖当日数据", "warn")
    else:
        _write_json(_p("latest_file"), latest)
    _write_json(_p("state_file"), state)

    RUNLOG.add(
        f"本轮完成：命中 {len(res['rows'])} 条 / 候选 {res.get('checked',0)} 只 / "
        f"耗时 {time.time()-t0:.1f}s（新增 {new_cnt}）",
        "done",
    )

    # 观察记录归档（按日增量追加，保留最近 N 天，自动清理最早）
    try:
        n_arc = append_records(res["rows"], log=lambda m: RUNLOG.add(m, "archive"))
        if n_arc:
            RUNLOG.add(f"观察记录归档 +{n_arc} 条", "archive")
        prune(log=lambda m: RUNLOG.add(m, "archive"))
    except Exception as e:
        RUNLOG.add(f"观察记录归档异常：{e}", "error")

    # 滚动 IC：每天收盘后算一次（读 vipdoc 全日线，较慢，用哨兵文件控制频率）
    try:
        _ric_flag = _p("results/rolling_ic_day")
        _today = datetime.now().strftime("%Y-%m-%d")
        _last = ""
        try:
            with open(_ric_flag, encoding="utf-8") as _f:
                _last = _f.read().strip()
        except FileNotFoundError:
            pass
        if _last != _today and datetime.now().hour >= 15:
            from engine.rolling_ic import compute as _ric_compute, save as _ric_save
            _ric = _ric_compute(window=20)
            if not _ric.get("error"):
                _ric_save(_ric)
                os.makedirs(os.path.dirname(_ric_flag), exist_ok=True)
                with open(_ric_flag, "w", encoding="utf-8") as _f:
                    _f.write(_today)
                RUNLOG.add(
                    f"滚动 IC 已更新（{_ric.get('n_days', 0)} 个交易日，"
                    f"{_ric.get('start')} ~ {_ric.get('end')}）", "ic")
    except Exception as e:
        RUNLOG.add(f"滚动 IC 计算异常：{e}", "error")

    # 推送（gate 显式传入：final 已乘 gate，关注度门槛需同比例缩放）
    try:
        _gate = ((res.get("stats") or {}).get("regime") or {}).get("gate")
        push_all(CFG, res["rows"], log=lambda m: RUNLOG.add(m, "push"),
                 gate=_gate)
    except Exception as e:
        RUNLOG.add(f"推送异常：{e}", "error")

    latest["log"] = RUNLOG.lines[-40:]
    _write_json(_p("latest_file"), latest)
    return res


def is_trading_day(dt: datetime | None = None) -> bool:
    """是否交易日（周一至周五；法定节假日由行情源自然体现）"""
    return (dt or datetime.now()).weekday() < 5


def is_trading_time() -> bool:
    """是否在可扫描时段：交易日 09:15–11:35 与 12:55–15:05 两段"""
    now = datetime.now()
    if not is_trading_day(now):
        return False
    hm = now.strftime("%H:%M")
    return ("09:15" <= hm <= "11:35") or ("12:55" <= hm <= "15:05")


# ==========================================================
# CLI
# ==========================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="AI 盯盘 · 六策略工作台")
    ap.add_argument("--once", action="store_true", help="只扫描一次")
    ap.add_argument("--warm", action="store_true", help="预热全市场日线缓存")
    ap.add_argument("--no-limit", action="store_true", help="不截断候选池")
    ap.add_argument("--limit", type=int, default=None, help="候选池上限（调试用）")
    ap.add_argument("--force", action="store_true", help="非交易时段也强制扫描")
    ap.add_argument("--intraday", action="store_true", help="启用日内反向因子（需 TdxAiData）")
    args = ap.parse_args()
    global USE_INTRADAY
    USE_INTRADAY = bool(args.intraday)

    if args.warm:
        spot = fetch_spot(CFG)
        pool = funnel_filter(spot, CFG)
        codes = pool["code"].tolist()
        RUNLOG.add(f"预热开始，目标 {len(codes)} 只", "warm")
        t = time.time()
        n = warm_cache(codes, CFG, log=lambda m: RUNLOG.add(m, "warm"))
        RUNLOG.add(f"预热完成 {n} 只，耗时 {time.time()-t:.1f}s", "warm")
        return

    limit = None if args.no_limit else args.limit

    if args.once or args.force:
        # 非交易时段禁止扫描：行情不完整会污染当日 latest.json / 观察记录
        if not is_trading_time():
            RUNLOG.add(
                "非交易时段（仅交易日 09:15–11:35、12:55–15:05 可扫描），本次跳过；"
                "当日已有数据保留在页面", "warn")
            print("非交易时段，跳过扫描。仅交易日 09:15–11:35、12:55–15:05 执行。")
            return
        scan(limit=limit)
        return

    interval = CFG.get("runtime", {}).get("scan_interval_min", 5)
    RUNLOG.add(
        f"常驻扫描启动，间隔 {interval} 分钟，仅交易日 09:15–11:35、12:55–15:05 执行", "start")
    while True:
        if is_trading_time():
            scan(limit=limit)
            time.sleep(interval * 60)
        else:
            time.sleep(30)


if __name__ == "__main__":
    main()
