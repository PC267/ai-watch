"""AI 盯盘 · 推送层

飞书推送（应用 API + 自定义机器人 webhook）：
  1. 飞书自定义机器人 webhook（发到群里）
  2. 飞书自建应用 API（tenant_access_token → 发单聊给 open_id，本项目主用）

含去重与分级推送（只推高分信号）。
"""
from __future__ import annotations

import re
import json
import os
import threading
import time

import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEDUP_PATH = os.path.join(BASE, "results", "push_dedup.json")

# ---- 凭据加载：统一从项目根目录 .env 读取（不入库，已 .gitignore）----
# 环境变量优先于 .env，便于 systemd/容器覆盖。
_ENV_PATH = os.path.join(BASE, ".env")


def _load_dotenv(path: str = _ENV_PATH) -> dict:
    """轻量 .env 解析（不引入 python-dotenv 依赖）。

    支持：KEY=VALUE、# 注释（含行内注释）、空行、可选的引号包裹值。
    """
    out: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip()
                # 去行内注释：仅剥「空白 + #」起头的部分（值里的 # 如密码不受影响）
                if not (len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"')):
                    _m = re.search(r"\s+#", v)
                    if _m:
                        v = v[:_m.start()].rstrip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                out[k] = v
    except FileNotFoundError:
        pass
    except Exception:
        pass
    return out


_DOTENV = _load_dotenv()


def _env(key: str, default: str = "") -> str:
    """环境变量优先，其次 .env，最后默认值"""
    v = os.environ.get(key)
    if v is not None and v != "":
        return v
    return _DOTENV.get(key, default) or default


FEISHU_APP_ID = _env("FEISHU_APP_ID")
FEISHU_APP_SECRET = _env("FEISHU_APP_SECRET")
FEISHU_OPEN_ID = _env("FEISHU_OPEN_ID")
FEISHU_CHAT_ID = _env("FEISHU_CHAT_ID")
WECHAT_TARGET = _env("WECHAT_TARGET")
WECHAT_ACCOUNT = _env("WECHAT_ACCOUNT")
FEISHU_TOKEN_URL = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
FEISHU_MSG_URL = "https://open.feishu.cn/open-apis/im/v1/messages"

# tenant_access_token 内存缓存（有效期 7200s，留 300s 提前刷新）
_TOKEN_CACHE: dict = {"token": None, "expire": 0.0}
_TOKEN_LOCK = threading.Lock()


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
            f"| {r.get('strategy','')} | 评分{r.get('score',0):.1f}/5 "
            f"| 预期振幅{r.get('pred_vol',0):.2f}% | {r.get('reason','')}"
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


# ==========================================================
# 飞书自建应用 · 单聊推送（token 缓存 + 增量批量）
# ==========================================================
def _feishu_token() -> str | None:
    """获取 tenant_access_token（内存缓存，7200s 有效，提前 300s 刷新）"""
    with _TOKEN_LOCK:
        now = time.time()
        if _TOKEN_CACHE["token"] and _TOKEN_CACHE["expire"] > now + 300:
            return _TOKEN_CACHE["token"]
        try:
            r = requests.post(
                FEISHU_TOKEN_URL,
                json={"app_id": FEISHU_APP_ID, "app_secret": FEISHU_APP_SECRET},
                timeout=10,
            )
            j = r.json()
            if j.get("code") != 0:
                return None
            _TOKEN_CACHE["token"] = j["tenant_access_token"]
            _TOKEN_CACHE["expire"] = time.time() + int(j.get("expire", 7200))
            return _TOKEN_CACHE["token"]
        except Exception:
            return None


def push_feishu_api(rows: list[dict], open_id: str | None = None,
                    title: str = "AI盯盘信号", log=print,
                    chat_id: str | None = None) -> bool:
    """用飞书自建应用凭据发消息（内容富文本带三个评分）。

    支持两种接收者（优先 chat_id 群聊）：
      - chat_id（oc_ 开头）→ receive_id_type=chat_id，发到群
      - open_id（ou_ 开头）→ receive_id_type=open_id，发单聊
    一次调用只发一条汇总消息（把所有达标标的拼进一条），避免刷屏。
    """
    if not rows:
        return False
    token = _feishu_token()
    if not token:
        log("飞书 API：获取 token 失败")
        return False

    # 决定接收者与类型
    if chat_id:
        receive_id, id_type = chat_id, "chat_id"
    elif open_id:
        receive_id, id_type = open_id, ("chat_id" if open_id.startswith("oc_") else "open_id")
    else:
        receive_id = FEISHU_OPEN_ID
        id_type = "chat_id" if str(receive_id).startswith("oc_") else "open_id"

    _ic = _ic_note(rows)
    _head = f"市场 {rows[0].get('regime','?')} · 命中 {len(rows)} 条"
    if _ic:
        _head += f" · {_ic}"
    lines = [f"📊 **{title}**  {time.strftime('%Y-%m-%d %H:%M')}", _head + "："]
    for r in rows:
        chg = r.get("change_pct", 0)
        sign = "+" if chg >= 0 else ""
        reason = r.get("reason", "") or ""
        _ri, _rc = _strategy_ic(r.get("strategy_id", ""))
        lines.append(
            f"• {r.get('code','')} {r.get('name','')} | {sign}{chg:.2f}%"
            f" | {r.get('strategy','')}"
            f"\n   关注{r.get('final', r.get('score',0)):.2f}"
            f" 形态{r.get('score',0):.2f} 截面{r.get('cs_score',0):.2f}"
            f" 预期振幅{r.get('pred_vol',0):.2f}%"
            f" | 实测IC {_ri} ICIR {_rc}"
            f" | {reason}"
        )
    text = "\n".join(lines)

    payload = {
        "receive_id": receive_id,
        "msg_type": "text",
        "content": json.dumps({"text": text}, ensure_ascii=False),
    }
    try:
        resp = requests.post(
            f"{FEISHU_MSG_URL}?receive_id_type={id_type}",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
        )
        j = resp.json()
        if j.get("code") == 0:
            return True
        log(f"飞书 API 发送失败({id_type}): code={j.get('code')} msg={j.get('msg')}")
        return False
    except Exception as e:
        log(f"飞书 API 异常: {type(e).__name__}: {e}")
        return False


# .env 里各策略 IC/ICIR 的键名映射（sid -> ENV 前缀）
_STRAT_ENV = {
    "duck_head": "DUCK_HEAD",
    "shrink_pullback": "SHRINK_PULLBACK",
    "oversold_reversal": "OVERSOLD_REVERSAL",
    "ma_squeeze": "MA_SQUEEZE",
    "strong_trend": "STRONG_TREND",
    "double_peak": "DOUBLE_PEAK",
    "n_reversal": "N_REVERSAL",
    "box_break": "BOX_BREAK",
}


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _load_metrics() -> dict:
    """读取实测 IC 指标。优先 .env，缺失时回退 config.yaml 的 metrics 段。"""
    m: dict = {}

    # ---- 1) 主源：.env ----
    m["cross_sec_ic"] = _to_float(_env("CROSS_SEC_IC"))
    m["cross_sec_icir"] = _to_float(_env("CROSS_SEC_ICIR"))
    m["vol_ic"] = _to_float(_env("VOL_IC"))
    m["vol_icir"] = _to_float(_env("VOL_ICIR"))
    sid_map: dict = {}
    for sid, pre in _STRAT_ENV.items():
        ic = _to_float(_env(f"{pre}_IC"))
        icir = _to_float(_env(f"{pre}_ICIR"))
        if ic is not None:
            sid_map[sid] = ic
        if icir is not None:
            sid_map[f"{sid}_icir"] = icir
    if sid_map:
        m["strategy_ic"] = sid_map

    # ---- 2) 回退：config.yaml（仅补齐 .env 缺失项）----
    try:
        import yaml

        with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        cm = cfg.get("metrics", {}) or {}
        for k in ("cross_sec_ic", "cross_sec_icir", "vol_ic", "vol_icir"):
            if m.get(k) is None and cm.get(k) is not None:
                m[k] = _to_float(cm.get(k))
        csi = cm.get("strategy_ic") or {}
        cur = m.setdefault("strategy_ic", {})
        for k, v in csi.items():
            if k not in cur:
                cur[k] = _to_float(v)
    except Exception:
        pass
    return m


METRICS = _load_metrics()


def _fmt_ic(v, default: str = "+0.0000") -> str:
    """IC 值统一带正负号（YAML 会把 +0.0495 解析成 float，需补符号）"""
    if v is None:
        return default
    try:
        return f"{float(v):+.4f}"
    except Exception:
        return str(v)


_STRAT_IC = {}

# 达标线：从 .env 读取（IC_MIN / ICIR_MIN），默认按沪深300实测值
#   两项都达标才显示数值
IC_MIN = _to_float(_env("IC_MIN", "0.0127")) or 0.0127
ICIR_MIN = _to_float(_env("ICIR_MIN", "0.0893")) or 0.0893


def _strategy_ic(sid: str) -> tuple[str, str]:
    """取某策略自己的实测 (IC, ICIR)。

    仅在 IC>=0.0127 且 ICIR>=0.0893 双达标时返回数值，否则返回 ("-", "-")。
    门槛按沪深300成分股实测值设定；截面優選用截面因子层，其余用各自实测。
    """
    m = METRICS or {}
    if sid == "cross_sec":
        ic_raw = m.get("cross_sec_ic")
        icir_raw = m.get("cross_sec_icir")
    else:
        s = (m.get("strategy_ic") or {})
        ic_raw = s.get(sid)
        icir_raw = s.get(f"{sid}_icir")

    try:
        ic_f, icir_f = float(ic_raw), float(icir_raw)
    except (TypeError, ValueError):
        return ("-", "-")

    if ic_f >= IC_MIN and icir_f >= ICIR_MIN:
        return (_fmt_ic(ic_f, "-"), _fmt_ic(icir_f, "-"))
    return ("-", "-")


def _ic_note(rows: list[dict]) -> str:
    """表头 IC 标注：单一策略且双达标时显示，否则省略"""
    sids = {r.get("strategy_id") for r in rows if r.get("strategy_id")}
    if len(sids) == 1:
        sid = sids.pop()
        ic, icir = _strategy_ic(sid)
        if ic == "-":
            return ""
        return f"实测IC {ic} / ICIR {icir}"
    return ""


def _fmt_wechat_text(rows: list[dict], title: str = "AI盯盘信号") -> str:
    """微信纯文本消息（不支持 markdown）"""
    _ic = _ic_note(rows)
    _head = f"市场 {rows[0].get('regime','?')} · 命中 {len(rows)} 条"
    if _ic:
        _head += f" · {_ic}"
    lines = [f"{title}  {time.strftime('%Y-%m-%d %H:%M')}", _head]
    for r in rows:
        chg = r.get("change_pct", 0)
        sign = "+" if chg >= 0 else ""
        reason = r.get("reason", "") or ""
        _ri, _rc = _strategy_ic(r.get("strategy_id", ""))
        lines.append(
            f"{r.get('code','')} {r.get('name','')} {sign}{chg:.2f}% "
            f"{r.get('strategy','')}"
        )
        lines.append(
            f"  关注{r.get('final', r.get('score',0)):.2f} "
            f"形态{r.get('score',0):.2f} 截面{r.get('cs_score',0):.2f} "
            f"实测IC {_ri} ICIR {_rc}"
        )
        if reason:
            lines.append(f"  {reason}")
    return "\n".join(lines)


def push_wechat_openclaw(rows: list[dict], target: str,
                         title: str = "AI盯盘信号", log=print) -> bool:
    """【已停用】通过 OpenClaw CLI 发送到微信（openclaw-weixin 通道）。

    停用原因：微信个人号 bot 的登录 token 周期性过期（errcode -14），
    过期后必须人工扫码，且服务端绑定状态残留会导致扫码跳过签发新 token 的死锁。
    现统一改走飞书，本函数保留仅作回滚备用。

    target 形如 o9cq80zU7znZ3Bh_2RN5C0w3YIjo@im.wechat，由扫码绑定后产生。
    """
    if not rows or not target:
        return False
    text = _fmt_wechat_text(rows, title)
    try:
        import subprocess

        cmd = ["openclaw", "message", "send",
               "--channel", "openclaw-weixin"]
        # 多 account 时必须显式指定，否则报 invalid arguments
        if WECHAT_ACCOUNT:
            cmd += ["--account", WECHAT_ACCOUNT]
        # 注意：不要加 --json。OpenClaw 的 --json 输出模式会导致
        # 微信插件报 sendMessage ret=-3 invalid arguments（纯文本模式正常）。
        cmd += ["--target", target, "--message", text]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if r.returncode == 0:
            return True
        log(f"微信(openclaw)发送失败 rc={r.returncode}: "
            f"{(r.stderr or r.stdout or '').strip()[:200]}")
        return False
    except Exception as e:
        log(f"微信(openclaw)异常: {type(e).__name__}: {e}")
        return False


def push_wechat(webhook: str, rows: list[dict],
                title: str = "AI盯盘信号") -> bool:
    """企业微信群机器人 webhook（兜底方案）"""
    if not webhook or not rows:
        return False
    payload = {"msgtype": "text", "text": {"content": _fmt_wechat_text(rows, title)}}
    try:
        resp = requests.post(webhook, json=payload, timeout=6)
        return resp.status_code == 200
    except Exception:
        return False


def push_all(cfg: dict, rows: list[dict], log=print,
             gate: float | None = None) -> dict:
    """推送筛选：按策略分别设门槛，截面優選单独一组。

    分组与标准：
      0. 共同前提
         - 预期振幅 pred_vol < MIN_PRED_VOL (默认 3.0)：只推低波动标的
      1. 「截面優選」组（strategy_id=cross_sec）
         - 只要求振幅，三条打分门槛全不设限
         - 排序置顶（它本就没有形态，不该被形态强度卡住）
      2. 「形态命中」组（其余所有策略，**每个策略各有一套门槛**）
         - 四门槛同时满足才推：
             关注度(final)  >= PUSH_<SID>_FINAL  × gate
             形态强度(score) >  PUSH_<SID>_SHAPE
             截面相对位(cs_score) > PUSH_<SID>_CS
             预期振幅(pred_vol) <  PUSH_<SID>_VOL
         - 没单独配的策略自动回退到全局值
           MIN_PUSH_SCORE / MIN_SHAPE_SCORE / MIN_CS_SCORE / MIN_PRED_VOL
         - <SID> 为策略 id 大写（如 SHRINK_PULLBACK / MA_SQUEEZE /
           OVERSOLD_REVERSAL / N_REVERSAL）
         - 注意形态与截面是严格大于，关注度是大于等于
         - 关注度门槛按市场闸门 gate 缩放：final 本身就乘了 gate（bear 0.82 /
           weak 0.92 / range 1.0 / bull 1.10），不缩放的话 bear 市永远达不到
           3.5（实测 5 天 654 条形态记录里最高 3.53，且 bear 市最高只有 2.93）。
           gate 缺省时按 1.0 处理（等价于不做缩放）。

    两组各自走独立去重（PUSH_DEDUP_MIN 分钟内不重复推），最后合并成一条飞书消息，
    标题按是否含截面優選区分。
    """
    n = cfg.get("notify", {})
    # 推送门槛**一律从 .env 读取**（单一数据源）。
    # .env 缺失时用代码内置默认值兜底，不再依赖 config.yaml（避免两份配置漂移）。
    min_final = _to_float(_env("MIN_PUSH_SCORE")) if _env("MIN_PUSH_SCORE") else 3.0
    min_shape = _to_float(_env("MIN_SHAPE_SCORE")) if _env("MIN_SHAPE_SCORE") else 2.5
    min_cs = _to_float(_env("MIN_CS_SCORE")) if _env("MIN_CS_SCORE") else 2.5
    min_vol = _to_float(_env("MIN_PRED_VOL")) if _env("MIN_PRED_VOL") else 3.0
    dedup_min = int(_to_float(_env("PUSH_DEDUP_MIN"))) if _env("PUSH_DEDUP_MIN") else 30

    # ---- 按策略单独设门槛（.env PUSH_<SID>_FINAL/SHAPE/CS/VOL，缺失回退全局值）----
    # 例：PUSH_SHRINK_PULLBACK_FINAL=2.5 / PUSH_MA_SQUEEZE_SHAPE=3.0
    # 未单独配置的策略自动沿用 MIN_PUSH_SCORE / MIN_SHAPE_SCORE / MIN_CS_SCORE /
    # MIN_PRED_VOL（= 原来「形态命中组」的口径，向后兼容）。
    def _per_sid(sid: str) -> dict:
        if not sid:
            return {"final": min_final, "shape": min_shape,
                    "cs": min_cs, "vol": min_vol}
        pfx = "PUSH_" + sid.upper() + "_"
        out = {}
        for key, glob in (("FINAL", min_final), ("SHAPE", min_shape),
                          ("CS", min_cs), ("VOL", min_vol)):
            raw = _env(pfx + key)
            out[key.lower()] = _to_float(raw) if raw else glob
        return out
    # 推送目标：.env 的 FEISHU_CHAT_ID / FEISHU_OPEN_ID / WECHAT_TARGET 优先，
    # 其次才回退 config.yaml（接收者 ID 不是打分门槛，允许从配置补）
    open_id = FEISHU_OPEN_ID or n.get("feishu_open_id", "")
    chat_id_cfg = FEISHU_CHAT_ID or n.get("feishu_chat_id", "")
    wechat_target_cfg = WECHAT_TARGET or n.get("wechat_target", "")

    # ---- gate 归一化：final 已乘过 gate，门槛也要乘同样的 gate ----
    # 调用方没传时按 regime 字符串反推（行内带 regime，gate 固定四档）
    _GATES = {"bull": 1.10, "range": 1.00, "weak": 0.92, "bear": 0.82}
    if gate is None:
        _rg = next((r.get("regime") for r in rows if r.get("regime")), "")
        gate = _GATES.get(_rg, 1.0)
    try:
        gate = float(gate)
    except Exception:
        gate = 1.0

    def _is_cs(r):
        return r.get("strategy_id") == "cross_sec"

    def _low_vol(r):
        """预期振幅门槛（两组共同前提）。pred_vol 缺失按通过处理。"""
        pv = r.get("pred_vol")
        if pv is None:
            return True
        return float(pv) < min_vol

    def _pass_form(r):
        """形态命中组四门槛（按策略各自的门槛，未配置则=全局值）

        final >= <策略>FINAL × gate，score > <策略>SHAPE，
        cs_score > <策略>CS，pred_vol < <策略>VOL
        """
        sid = str(r.get("strategy_id") or "")
        lim = _per_sid(sid)
        final = r.get("final", r.get("score", 0))
        shape = r.get("score", 0)
        cs = r.get("cs_score", 0)
        pv = r.get("pred_vol")
        vol_ok = True if pv is None else float(pv) < lim["vol"]
        return (final >= lim["final"] * gate and shape > lim["shape"]
                and cs > lim["cs"] and vol_ok)

    cs_picked = [r for r in rows if _is_cs(r) and _low_vol(r)]   # 只需振幅<3.0
    form_picked = [r for r in rows if not _is_cs(r) and _pass_form(r)]

    # 诊断：两组门槛各自淘汰了多少，写日志便于核对标准是否生效
    _cs_all = [r for r in rows if _is_cs(r)]
    if _cs_all:
        log(f"截面優選门槛：共 {len(_cs_all)} 条 → "
            f"振幅<{min_vol:g} 过 {len(cs_picked)} 条")
    _form_all = [r for r in rows if not _is_cs(r)]
    if _form_all:
        # 按策略分别统计（每个策略有自己的一套门槛）
        by_sid: dict[str, list] = {}
        for r in _form_all:
            by_sid.setdefault(str(r.get("strategy_id") or "?"), []).append(r)
        for sid, grp in by_sid.items():
            lim = _per_sid(sid)
            _f_ok = sum(1 for r in grp
                        if r.get("final", r.get("score", 0)) >= lim["final"] * gate)
            _s_ok = sum(1 for r in grp if r.get("score", 0) > lim["shape"])
            _c_ok = sum(1 for r in grp if r.get("cs_score", 0) > lim["cs"])
            _v_ok = sum(1 for r in grp
                        if r.get("pred_vol") is None
                        or float(r.get("pred_vol")) < lim["vol"])
            _pass = sum(1 for r in grp if _pass_form(r))
            log(f"{sid} 门槛(gate={gate:g})：共 {len(grp)} 条 → "
                f"关注度≥{lim['final'] * gate:g} 过 {_f_ok} 条 / "
                f"形态>{lim['shape']:g} 过 {_s_ok} 条 / "
                f"截面>{lim['cs']:g} 过 {_c_ok} 条 / "
                f"振幅<{lim['vol']:g} 过 {_v_ok} 条 → "
                f"四者同时满足 {_pass} 条")

    if not cs_picked and not form_picked:
        return {"sent": 0, "feishu": False, "wechat": False}

    # ---- 全部走飞书（微信个人号 bot 登录态周期过期，已停用）----
    # 两组各自去重后再合并推送，避免某组为空时白吃去重时间戳
    cs_rows = filter_dedup(cs_picked, dedup_min)
    other_rows = filter_dedup(form_picked, dedup_min)
    all_rows = cs_rows + other_rows

    ok_f = ok_w = False
    if all_rows:
        # 标题区分是否含截面優選，方便在飞书里一眼分辨
        _title = "AI盯盘信号 · 截面優選" if cs_rows else "AI盯盘信号 · 形态"
        ok_f = push_feishu_api(all_rows, open_id=open_id, chat_id=chat_id_cfg,
                               title=_title, log=log)
        if n.get("feishu_webhook") and not ok_f:
            ok_f = push_feishu(n.get("feishu_webhook", ""), all_rows)

    if ok_f:
        log(f"推送 {len(all_rows)} 条 → 飞书"
            f"（截面優選 {len(cs_rows)} / 形态 {len(other_rows)}）")
    elif all_rows:
        log(f"推送失败：{len(all_rows)} 条未能送达飞书"
            f"（截面優選 {len(cs_rows)} / 形态 {len(other_rows)}）")
    return {"sent": len(all_rows), "feishu": ok_f, "wechat": False}
