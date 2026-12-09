"""观察记录归档 · 按日增量追加，保留最近 N 天

设计：
  - 每天一个文件：logs/observe_YYYY-MM-DD.jsonl（JSONL，一行一条）
  - 每次扫描完成时增量追加（同一 code+strategy 当日只记一次，避免重复刷）
  - 保留策略：最多保留 KEEP_DAYS 天（默认 5），超出自动删除最早日期文件
  - web 侧用 load_records() 合并读取，支持搜索

与 results/signals.csv 的区别：
  signals.csv 是累积流水（不删）；本模块是「最近 5 天可搜索的观察记录」，
  自动滚动清理，供页面展示与检索。
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(BASE, "logs")
KEEP_DAYS = 5
_PREFIX = "observe_"
_SUFFIX = ".jsonl"
_FNAME_RE = re.compile(rf"^{_PREFIX}(\d{{4}}-\d{{2}}-\d{{2}}){_SUFFIX}$")

# 归档字段（精简，够搜索和展示即可）
FIELDS = (
    "date", "time", "code", "name", "price", "change_pct", "turnover",
    "strategy", "strategy_id", "shape", "score", "cs_score", "final",
    "pred_vol", "risk_tag", "board", "reason",
)


def _day_path(date_str: str) -> str:
    return os.path.join(LOGS_DIR, f"{_PREFIX}{date_str}{_SUFFIX}")


def _archive_dates() -> list[str]:
    """列出已归档的日期（升序）"""
    if not os.path.isdir(LOGS_DIR):
        return []
    out = []
    for fn in os.listdir(LOGS_DIR):
        m = _FNAME_RE.match(fn)
        if m:
            out.append(m.group(1))
    return sorted(out)


def _load_day_keys(date_str: str) -> set[str]:
    """读取某日已有记录的去重键（date|code|strategy_id）"""
    keys: set[str] = set()
    p = _day_path(date_str)
    if not os.path.exists(p):
        return keys
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                keys.add(f"{r.get('date','')}|{r.get('code','')}|{r.get('strategy_id','')}")
    except Exception:
        pass
    return keys


def append_records(rows: list[dict], log=print) -> int:
    """把本轮观察记录增量追加到当日文件，返回新增条数。

    同日同 code 同策略只记一次（以首次命中为准）。
    """
    if not rows:
        return 0
    today = datetime.now().strftime("%Y-%m-%d")
    os.makedirs(LOGS_DIR, exist_ok=True)
    seen = _load_day_keys(today)

    new_rows = []
    for r in rows:
        key = f"{today}|{r.get('code','')}|{r.get('strategy_id','')}"
        if key in seen:
            continue
        seen.add(key)
        rec = {k: r.get(k) for k in FIELDS}
        rec["date"] = today
        if not rec.get("time"):
            rec["time"] = datetime.now().strftime("%H:%M:%S")
        new_rows.append(rec)

    if not new_rows:
        return 0
    try:
        with open(_day_path(today), "a", encoding="utf-8") as f:
            for rec in new_rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        log(f"观察记录归档失败：{type(e).__name__}: {e}")
        return 0
    return len(new_rows)


def prune(log=print) -> list[str]:
    """删除超过 KEEP_DAYS 的最早日期文件，返回被删除的日期列表"""
    dates = _archive_dates()
    if len(dates) <= KEEP_DAYS:
        return []
    removed = []
    for d in dates[:-KEEP_DAYS]:
        p = _day_path(d)
        try:
            os.remove(p)
            removed.append(d)
        except Exception:
            pass
    if removed:
        log(f"清理旧观察记录：{', '.join(removed)}")
    return removed


def load_records(days: int | None = None, date_str: str | None = None) -> list[dict]:
    """读取归档记录。

    - date_str 指定：只读该日
    - days 指定：读最近 N 天（N<=KEEP_DAYS）
    - 都不给：读全部（最多 KEEP_DAYS 天）
    """
    all_dates = _archive_dates()
    if date_str:
        targets = [date_str] if date_str in all_dates else []
    elif days:
        targets = all_dates[-days:]
    else:
        targets = all_dates

    out: list[dict] = []
    for d in targets:
        p = _day_path(d)
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        continue
        except Exception:
            continue
    return out


def available_dates() -> list[str]:
    """可用日期（降序，最新在前），供页面下拉选择"""
    return sorted(_archive_dates(), reverse=True)


def stats() -> dict:
    """归档概况：天数、各日条数"""
    dates = _archive_dates()
    per = {}
    for d in dates:
        try:
            with open(_day_path(d), encoding="utf-8") as f:
                per[d] = sum(1 for line in f if line.strip())
        except Exception:
            per[d] = 0
    return {"days": len(dates), "keep": KEEP_DAYS,
            "dates": dates[::-1], "per_day": per}
