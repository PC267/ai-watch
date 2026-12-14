#!/usr/bin/env python3
"""自动刷新 docs/snapshot.js（GitHub Pages 观察记录数据）。

数据源：
  - results/latest.json   —— 服务端扫描结果（策略卡 / today / stats / rows）
  - engine.lt_observation —— 中长期观察（财务快照变化时才重算，否则复用）

用法：
  python3 update_snapshot.py            # 仅刷新本地 docs/snapshot.js
  python3 update_snapshot.py --push     # 刷新 + git 提交 + 推送 GitHub Pages
  python3 update_snapshot.py --force    # 强制重算中长期观察（财务未变也重算）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
LATEST = os.path.join(BASE, "results", "latest.json")
FIN_SNAP = os.path.join(BASE, "results", "fin_snapshot.json")
SNAP_JS = os.path.join(BASE, "docs", "snapshot.js")


def read_latest() -> dict:
    with open(LATEST, encoding="utf-8") as f:
        return json.load(f)


def fin_mtime() -> float:
    try:
        return os.path.getmtime(FIN_SNAP)
    except Exception:
        return 0.0


def read_old_snapshot() -> dict:
    """从现有 docs/snapshot.js 读取 lt 及上次 fin_mtime。"""
    if not os.path.exists(SNAP_JS):
        return {}
    try:
        s = open(SNAP_JS, encoding="utf-8").read()
        start, end = s.find("{"), s.rfind("}") + 1
        return json.loads(s[start:end])
    except Exception:
        return {}


def build_lt(force: bool, log=print) -> tuple[list, float]:
    """返回 (lt, fin_mtime)。财务快照未变且非 force 时复用旧 lt（秒级）。"""
    fm = fin_mtime()
    if force or not os.path.exists(FIN_SNAP):
        log("重算中长期观察（force 或财务快照缺失）...")
        sys.path.insert(0, BASE)
        from engine.lt_observation import build_observation
        lt = build_observation(20, log=log) or []
        log(f"中长期观察 {len(lt)} 条")
        return lt, fm

    old = read_old_snapshot()
    old_fm = old.get("_fin_mtime", 0.0)
    if abs(old_fm - fm) < 1e-6 and old.get("lt"):
        log(f"财务快照未变，复用中长期观察 {len(old['lt'])} 条")
        return old["lt"], fm

    log("财务快照已更新，重算中长期观察 ...")
    sys.path.insert(0, BASE)
    from engine.lt_observation import build_observation
    lt = build_observation(20, log=log) or []
    log(f"中长期观察 {len(lt)} 条")
    return lt, fm


def write_snapshot(payload: dict) -> None:
    js = "window.AW_SNAPSHOT = " + json.dumps(payload, ensure_ascii=False, default=str) + ";"
    with open(SNAP_JS, "w", encoding="utf-8") as f:
        f.write(js)
    print(f"已写入 {SNAP_JS} ({os.path.getsize(SNAP_JS)} bytes)")


def _worktree_dirty() -> list[str]:
    """工作区里除 docs/snapshot.js 之外的未提交改动（只看未暂存部分）。

    `git pull --rebase` 要求工作区干净，只要别处有未提交改动就 exit 128，
    把 snapshot 推送永久卡死（2026-12-14 事故：web/app.py 有未提交改动，
    Pages 停在 12-11 的数据上）。这里单独检查，脏就跳过 rebase 只 push。

    注意只看未暂存改动：porcelain 第 2 列为空的是已暂存（会随 commit 一起走），
    不再阻塞 rebase。无路径的整行状态（如 `?? dir/`）也要认作脏。
    """
    out = subprocess.run(["git", "status", "--porcelain"], cwd=BASE,
                         capture_output=True, text=True).stdout
    dirty: list[str] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        staged, unstaged, path = line[:1], line[1:2], line[3:].strip()
        if path == SNAP_JS or path == "docs/snapshot.js":
            continue
        if staged == "??" or unstaged.strip():
            dirty.append(line)
    return dirty


def git_push(commit_msg: str) -> bool:
    try:
        subprocess.run(["git", "add", SNAP_JS], cwd=BASE, check=True, capture_output=True)
        # 无改动则不提交
        diff = subprocess.run(["git", "diff", "--cached", "--quiet", SNAP_JS],
                              cwd=BASE, capture_output=True)
        if diff.returncode == 0:
            print("docs/snapshot.js 无变化，跳过提交")
            return True
        subprocess.run(["git", "commit", "-q", "-m", commit_msg], cwd=BASE, check=True)

        # git pull --rebase 要求工作区干净，别处有未提交改动就 exit 128，
        # 会把 snapshot 推送永久卡死。这里先 stash 走，rebase+push 完再 pop 还原。
        dirty = _worktree_dirty()
        stashed = False
        if dirty:
            print(f"工作区有 {len(dirty)} 处其他未提交改动，临时 stash 后继续：")
            for d in dirty[:5]:
                print(f"  {d}")
            if len(dirty) > 5:
                print(f"  ... 另 {len(dirty) - 5} 处")
            r = subprocess.run(["git", "stash", "push", "-u", "-m", "aw-snapshot-autostash"],
                               cwd=BASE, capture_output=True, text=True)
            if r.returncode == 0:
                stashed = True
            else:
                print(f"git stash 失败: {r.stderr.strip()}", file=sys.stderr)

        try:
            r = subprocess.run(["git", "pull", "--rebase", "origin", "main"], cwd=BASE,
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f"git pull --rebase 失败（继续尝试 push）: {r.stderr.strip()}",
                      file=sys.stderr)

            r = subprocess.run(["git", "push", "origin", "main"], cwd=BASE,
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f"git push 失败: {r.stderr.strip()}", file=sys.stderr)
                return False
            print("已提交并推送 GitHub Pages")
            return True
        finally:
            # 无论成败都要把临时 stash 还原，否则用户的改动会失踪
            if stashed:
                r = subprocess.run(["git", "stash", "pop"], cwd=BASE,
                                   capture_output=True, text=True)
                if r.returncode == 0:
                    print("已还原临时 stash 的工作区改动")
                else:
                    print(f"git stash pop 失败，改动仍在 stash 中: {r.stderr.strip()}",
                          file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"git 操作失败: {e}", file=sys.stderr)
        return False


def main():
    ap = argparse.ArgumentParser(description="刷新 docs/snapshot.js")
    ap.add_argument("--push", action="store_true", help="刷新后 git 提交并推送")
    ap.add_argument("--force", action="store_true", help="强制重算中长期观察")
    args = ap.parse_args()

    latest = read_latest()
    lt, fm = build_lt(args.force)

    payload = {
        "strategies": latest.get("strategies", []),
        "today": latest.get("today", {}),
        "stats": latest.get("stats", {}),
        "count": latest.get("count", 0),
        "universe": latest.get("universe", 0),
        "funnel": latest.get("funnel", 0),
        "checked": latest.get("checked", 0),
        "source": latest.get("source", ""),
        "elapsed": latest.get("elapsed", "-"),
        "time": latest.get("time", "-"),
        "lt": lt,
        "rows": latest.get("rows", []),
        "_fin_mtime": fm,
    }
    write_snapshot(payload)
    print(f"观察记录 {len(payload['rows'])} 条 · 策略 {len(payload['strategies'])} · "
          f"中长期 {len(lt)} 条 · 扫描时间 {payload['time']}")

    if args.push:
        git_push("自动刷新 docs/snapshot.js（观察记录）")


if __name__ == "__main__":
    main()
