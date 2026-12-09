"""AI 盯盘 · 简单访问口令（Web 登录保护）

设计参考 DSH 的一次性密码，但更贴合本项目：
  - 口令存在项目根 .env（不入库）
  - 两种模式：
      WEB_PASSWORD       固定口令（长期有效）
      WEB_OTP            一次性口令（用后即失效，写入 used 记录）
  - Streamlit 会话级登录（st.session_state），登录后本次会话有效
  - 未配置任何口令时不拦截（向后兼容）

.env 键：
  WEB_PASSWORD=xxx        # 固定口令（可选）
  WEB_OTP=xxxxxx          # 一次性口令（可选，用后失效）
  WEB_AUTH_TITLE=AI盯盘    # 登录页标题（可选）

生成一次性口令：
  .venv/bin/python engine/web_auth.py --gen      # 生成并写入 .env 的 WEB_OTP
  .venv/bin/python engine/web_auth.py --show     # 查看当前口令配置状态
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import string
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE, ".env")
OTP_USED_PATH = os.path.join(BASE, "results", ".web_otp_used")


# ==========================================================
# .env 读写
# ==========================================================
def _load_env(path: str = ENV_PATH) -> dict:
    out: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                out[k] = v
    except FileNotFoundError:
        pass
    except Exception:
        pass
    return out


def _env(key: str, default: str = "") -> str:
    """环境变量优先，其次 .env"""
    v = os.environ.get(key)
    if v is not None and v != "":
        return v
    return _load_env().get(key, default) or default


def _set_env(key: str, value: str, path: str = ENV_PATH) -> None:
    """写入/更新 .env 中的某个键（保持其他行不变）"""
    lines: list[str] = []
    found = False
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith(f"{key}="):
                    lines.append(f"{key}={value}\n")
                    found = True
                else:
                    lines.append(line)
    if not found:
        if lines and not lines[-1].endswith("\n"):
            lines.append("\n")
        lines.append(f"{key}={value}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


# ==========================================================
# 口令校验
# ==========================================================
def _otp_fingerprint(otp: str) -> str:
    """一次性口令的指纹（不存明文）"""
    return hashlib.sha256(otp.encode()).hexdigest()[:32]


def _was_otp_used(otp: str) -> bool:
    """检查该一次性口令是否已被使用（写入已用列表）"""
    fp = _otp_fingerprint(otp)
    try:
        if os.path.exists(OTP_USED_PATH):
            with open(OTP_USED_PATH, encoding="utf-8") as f:
                used = {x.strip() for x in f if x.strip()}
            if fp in used:
                return True
        return False
    except Exception:
        return False


def _mark_otp_used(otp: str) -> None:
    fp = _otp_fingerprint(otp)
    try:
        os.makedirs(os.path.dirname(OTP_USED_PATH), exist_ok=True)
        with open(OTP_USED_PATH, "a", encoding="utf-8") as f:
            f.write(fp + "\n")
    except Exception:
        pass


def auth_enabled() -> bool:
    """是否启用了口令保护"""
    return bool(_env("WEB_PASSWORD") or _env("WEB_OTP"))


def verify(code: str) -> tuple[bool, str]:
    """校验口令。返回 (是否通过, 说明)"""
    code = (code or "").strip()
    if not code:
        return False, "请输入口令"

    pw = _env("WEB_PASSWORD")
    if pw and hmac.compare_digest(code, pw):
        return True, "固定口令通过"

    otp = _env("WEB_OTP")
    if otp:
        if _was_otp_used(code):
            return False, "该一次性口令已使用过，请重新获取"
        if hmac.compare_digest(code, otp):
            _mark_otp_used(code)
            # 用后立即作废（从 .env 移除），下次需重新生成
            try:
                _set_env("WEB_OTP", "")
            except Exception:
                pass
            return True, "一次性口令通过（已作废）"

    return False, "口令错误"


# ==========================================================
# Streamlit 登录门
# ==========================================================
def require_login(st) -> bool:
    """Streamlit 登录门。已登录返回 True；未登录渲染登录页并返回 False。

    用法（在页面最顶部调用一次）：
        from engine.web_auth import require_login
        if not require_login(st):
            st.stop()
    """
    if not auth_enabled():
        return True

    if st.session_state.get("aw_authed"):
        return True

    title = _env("WEB_AUTH_TITLE", "AI 盯盘")
    st.markdown(f"### 🔒 {title} · 访问口令")
    st.caption("本项目为个人研究工具，需口令访问。")
    with st.form("aw_login", clear_on_submit=False):
        code = st.text_input("口令", type="password", placeholder="输入访问口令")
        ok = st.form_submit_button("进入", width="stretch")
    if ok:
        passed, msg = verify(code)
        if passed:
            st.session_state["aw_authed"] = True
            st.success(msg)
            time.sleep(0.3)
            st.rerun()
        else:
            st.error(msg)
    return False


# ==========================================================
# CLI
# ==========================================================
def _gen_otp(n: int = 8) -> str:
    alphabet = string.ascii_uppercase.replace("I", "").replace("O", "") + "23456789"
    return "".join(secrets.choice(alphabet) for _ in range(n))


def main() -> None:
    args = sys.argv[1:]
    if "--gen" in args:
        otp = _gen_otp()
        _set_env("WEB_OTP", otp)
        # 清理旧的已用记录，保证新口令可用
        try:
            if os.path.exists(OTP_USED_PATH):
                os.remove(OTP_USED_PATH)
        except Exception:
            pass
        print(f"已生成一次性口令并写入 .env：\n\n    {otp}\n")
        print("该口令登录一次后自动作废，需重新生成。")
        print("如需长期固定口令，请在 .env 设置 WEB_PASSWORD=你的口令")
        return

    if "--show" in args:
        pw = _env("WEB_PASSWORD")
        otp = _env("WEB_OTP")
        print(f"认证状态：{'已启用' if auth_enabled() else '未启用（无口令时不拦截）'}")
        print(f"  固定口令 WEB_PASSWORD：{'已设置' if pw else '未设置'}")
        print(f"  一次性口令 WEB_OTP：{'已设置' if otp else '未设置'}")
        if otp:
            print(f"    当前值：{otp}")
        if os.path.exists(OTP_USED_PATH):
            with open(OTP_USED_PATH, encoding="utf-8") as f:
                print(f"  已作废一次性口令数：{sum(1 for _ in f)}")
        return

    print(__doc__)


if __name__ == "__main__":
    main()
