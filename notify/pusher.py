"""AI 盯盘 · 推送层

支持飞书 / 企业微信机器人，含去重与分级推送（只推高分信号）。
"""
from __future__ import annotations

import json
import os
import time

import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEDUP_PATH = os.path.join(BASE, "results", "push_dedup.json")


def _load_dedup() -> dict:
    try:
        with open(_DEDUP_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_dedup(d: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_DEDUP_PATH), exist_ok=True)
        with open(_DEDUP_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
    except Exception:
        pass


def filter_dedup(rows: list[dict], dedup_min: int = 30) -> list[dict]:
    """同一标的 N 分钟内不重复推送"""
    now = time.time()
    d = _load_dedup()
    out = []
    for r in rows:
        key = r.get("code", "")
        last = float(d.get(key, 0))
        if now - last < dedup_min * 60:
            continue
        out.append(r)
        d[key] = now
    # 清理 24h 前的记录
    d = {k: v for k, v in d.items() if now - float(v) < 86400}
    _save_dedup(d)
    return out


def _fmt_text(rows: list[dict], title: str = "AI盯盘信号") -> str:
    lines = [f"**{title}**  {time.strftime('%Y-%m-%d %H:%M')}"]
    for r in rows:
        chg = r.get("change_pct", 0)
        sign = "+" if chg >= 0 else ""
        fac = r.get("fac_notes", {}) or {}
        tip = fac.get("capital") or fac.get("pattern") or ""
        lines.append(
            f"- {r.get('code','')} {r.get('name','')} | {sign}{chg:.2f}% "
            f"| {r.get('strategy','')} | 评分{r.get('score',0):.1f}/5 | {r.get('reason','')}"
        )
    return "\n".join(lines)


def push_feishu(webhook: str, rows: list[dict]) -> bool:
    if not webhook or not rows:
        return False
    payload = {"msg_type": "text", "content": {"text": _fmt_text(rows).replace("**", "")}}
    try:
        resp = requests.post(webhook, json=payload, timeout=6)
        return resp.status_code == 200
    except Exception:
        return False


def push_wechat(webhook: str, rows: list[dict]) -> bool:
    if not webhook or not rows:
        return False
    payload = {"msgtype": "text", "text": {"content": _fmt_text(rows)}}
    try:
        resp = requests.post(webhook, json=payload, timeout=6)
        return resp.status_code == 200
    except Exception:
        return False


def push_all(cfg: dict, rows: list[dict], log=print) -> dict:
    n = cfg.get("notify", {})
    min_score = n.get("min_push_score", 0)
    dedup_min = n.get("push_dedup_min", 30)

    picked = [r for r in rows if r.get("score", 0) >= min_score]
    picked = filter_dedup(picked, dedup_min)
    if not picked:
        return {"sent": 0, "feishu": False, "wechat": False}

    ok_f = push_feishu(n.get("feishu_webhook", ""), picked)
    ok_w = push_wechat(n.get("wechat_webhook", ""), picked)
    if ok_f or ok_w:
        log(f"推送 {len(picked)} 条 (飞书={ok_f} 微信={ok_w})")
    return {"sent": len(picked), "feishu": ok_f, "wechat": ok_w}
