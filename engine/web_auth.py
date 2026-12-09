"""AI 盯盘 · Web 访问口令（TOTP 动态码，兼容 Microsoft/Google Authenticator）

参考 streamlit-authenticator 的登录样式，但用轻量 pyotp 实现，
避免老库与 streamlit 1.68 的兼容问题。

口令机制（配置在项目根 .env，不入库）：
  - WEB_TOTP_SECRET    TOTP 密钥（base32，微软/谷歌验证器扫码后生成 6 位动态码）
  - WEB_PASSWORD        固定口令（可选兜底）
  - WEB_USERNAME       登录用户名（可选；默认 admin）

登录流程：
  1. 首次配置：运行 `python engine/web_auth.py --gen` 生成 TOTP secret，
     打印 otpauth:// 链接，用微软验证器扫码
  2. 用户访问页面 → 输入用户名 + 验证器里的 6 位动态码 → 登录
  3. 会话级登录（st.session_state），一次登录本次会话有效

CLI：
  python engine/web_auth.py --gen      # 生成 TOTP secret + 二维码链接
  python engine/web_auth.py --show     # 查看当前配置状态
  python engine/web_auth.py --verify <code>   # 校验一个动态码
"""
from __future__ import annotations

import hashlib
import hmac
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE, ".env")

try:
    import pyotp
except ImportError:
    pyotp = None

_APP_NAME = "AI 盯盘"
_ISSUER = "ai-watch"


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
    v = os.environ.get(key)
    if v is not None and v != "":
        return v
    return _load_env().get(key, default) or default


def _set_env(key: str, value: str, path: str = ENV_PATH) -> None:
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
def auth_enabled() -> bool:
    """是否启用了口令保护"""
    return bool(_env("WEB_TOTP_SECRET") or _env("WEB_PASSWORD"))


def _totp() -> pyotp.TOTP | None:
    secret = _env("WEB_TOTP_SECRET")
    if not secret or pyotp is None:
        return None
    try:
        return pyotp.TOTP(secret, interval=30)
    except Exception:
        return None


def verify(code: str, username: str = "") -> tuple[bool, str]:
    """校验登录。返回 (是否通过, 说明)。

    优先 TOTP 动态码，其次固定口令；用户名可选校验。
    """
    code = (code or "").strip()
    if not code:
        return False, "请输入验证码"

    # 用户名校验（如配置）
    want_user = _env("WEB_USERNAME", "admin")
    if username and username.strip() != want_user:
        return False, "用户名错误"

    # TOTP 动态码
    t = _totp()
    if t is not None:
        if t.verify(code, valid_window=1):   # 允许前后各 1 个时间窗（共 3 个）
            return True, "动态码通过"
        # 若未配固定口令，直接拒绝
        if not _env("WEB_PASSWORD"):
            return False, "动态码错误或已过期"

    # 固定口令兜底
    pw = _env("WEB_PASSWORD")
    if pw and hmac.compare_digest(code, pw):
        return True, "固定口令通过"

    return False, "验证码错误"


def otp_provisioning_uri() -> str:
    """生成 otpauth:// 二维码链接（供验证器扫码）"""
    secret = _env("WEB_TOTP_SECRET")
    if not secret or pyotp is None:
        return ""
    return pyotp.totp.TOTP(secret).provisioning_uri(name=_env("WEB_USERNAME", "admin"),
                                                     issuer_name=_ISSUER)


# ==========================================================
# Streamlit 登录门（Authenticator 风格登录卡片）
# ==========================================================
def require_login(st) -> bool:
    """Streamlit 登录门。已登录返回 True；未登录渲染 Authenticator 风格卡片并返回 False。

    用法（页面顶部调用一次）：
        from engine.web_auth import require_login
        if not require_login(st):
            st.stop()
    """
    if not auth_enabled():
        return True

    if st.session_state.get("aw_authed"):
        return True

    # ---- 居中登录卡片（深色终端风，贴合页面整体）----
    st.markdown("""
    <style>
    /* 登录页白底黑字（覆盖全局深色主题） */
    .aw-login-wrap{display:flex;justify-content:center;padding-top:8vh}
    .aw-login-card{width:360px;background:#ffffff;border:1px solid #e2e8f0;
        border-radius:14px;padding:28px 26px;box-shadow:0 8px 30px rgba(15,23,42,.12)}
    .aw-login-title{font-size:18px;font-weight:700;color:#0f172a;letter-spacing:.5px;margin-bottom:4px}
    .aw-login-sub{color:#475569;font-size:12px;margin-bottom:18px}
    .aw-login-card input{background:#ffffff;border:1px solid #cbd5e1;color:#0f172a}
    .aw-login-hint{color:#64748b;font-size:11.5px;margin-top:14px;line-height:1.6}
    /* 覆盖全局深色控件样式 */
    .aw-login-card label, .aw-login-card p, .aw-login-card span,
    .aw-login-card div, .aw-login-card h1, .aw-login-card h2,
    .aw-login-card h3 { color:#0f172a !important; }
    .aw-login-card [data-testid="stTextInputRootElement"] { background:#fff !important; }
    .aw-login-card .stTextInput input {
        background:#fff !important; color:#0f172a !important; border-color:#cbd5e1 !important;
    }
    .aw-login-card .stFormSubmitButton button {
        background:#0f172a !important; color:#fff !important; border-color:#0f172a !important;
    }
    .aw-login-card .stFormSubmitButton button:hover { background:#1e293b !important; }
    .aw-login-card code { background:#f1f5f9 !important; color:#0f172a !important; }
    .aw-login-hint code { background:#f1f5f9 !important; color:#0f172a !important; }
    .aw-login-hint div, .aw-login-hint span { color:#64748b !important; }
    /* 二维码说明文字 */
    .aw-login-card [data-testid="stCaptionContainer"] p,
    .aw-login-card [data-testid="stCaptionContainer"] span { color:#475569 !important; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="aw-login-wrap"><div class="aw-login-card">',
                unsafe_allow_html=True)
    st.markdown(f'<div class="aw-login-title">🔐 {_APP_NAME}</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="aw-login-sub">请输入验证器中的一次性动态码登录</div>',
                unsafe_allow_html=True)

    if _env("WEB_TOTP_SECRET") and not _env("WEB_TOTP_BOUND"):
        # 仅在首次绑定前显示二维码；成功登录后置 WEB_TOTP_BOUND=1，二维码自动消失
        st.caption("用 Microsoft/Google Authenticator 扫描下方二维码，输入生成的 6 位动态码完成首次绑定：")
        try:
            import qrcode
            from io import BytesIO
            uri = otp_provisioning_uri()
            qr = qrcode.QRCode(box_size=6, border=2)
            qr.add_data(uri)
            qr.make(fit=True)
            img = qr.make_image(fill_color="black", back_color="white")
            buf = BytesIO()
            img.save(buf, format="PNG")
            st.image(buf.getvalue(), width=180, caption="扫描此码绑定验证器（仅首次显示）")
        except Exception as e:
            st.caption(f"二维码生成失败：{e}；请在 .env 查看 WEB_TOTP_SECRET 手动添加")
        st.code(otp_provisioning_uri(), language=None)

    with st.form("aw_login", clear_on_submit=False):
        username = st.text_input("用户名", value=_env("WEB_USERNAME", "admin"),
                                 placeholder="用户名")
        code = st.text_input("一次性验证码", type="password",
                             placeholder="验证器中的 6 位动态码",
                             help="用 Microsoft/Google Authenticator 扫码后输入动态码")
        ok = st.form_submit_button("登录", width="stretch")
    if ok:
        passed, msg = verify(code, username)
        if passed:
            st.session_state["aw_authed"] = True
            # 首次登录成功 → 标记已绑定，二维码之后不再显示
            if _env("WEB_TOTP_SECRET") and not _env("WEB_TOTP_BOUND"):
                _set_env("WEB_TOTP_BOUND", "1")
            st.markdown(f'<div style="color:#39d98a;font-size:13px">✅ {msg}</div>',
                        unsafe_allow_html=True)
            time.sleep(0.4)
            st.rerun()
        else:
            st.markdown(f'<div style="color:#ff6b6b;font-size:13px">❌ {msg}</div>',
                        unsafe_allow_html=True)

    st.markdown("""<div class="aw-login-hint">
        提示：一次性动态码由验证器 App 生成，每 30 秒变化一次。<br>
        未配置时可在 .env 用 <code>WEB_TOTP_SECRET</code> 启用。
        </div>""", unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)
    return False


# ==========================================================
# CLI
# ==========================================================
def main() -> None:
    args = sys.argv[1:]

    if "--gen" in args:
        if pyotp is None:
            print("缺少 pyotp，请先安装：.venv/bin/pip install pyotp")
            return
        secret = pyotp.random_base32()
        _set_env("WEB_TOTP_SECRET", secret)
        if not _env("WEB_USERNAME"):
            _set_env("WEB_USERNAME", "admin")
        uri = otp_provisioning_uri()
        print("已生成 TOTP 密钥并写入 .env：\n")
        print(f"  WEB_TOTP_SECRET = {secret}\n")
        print("请用 Microsoft/Google Authenticator 扫描以下二维码：\n")
        try:
            import qrcode
            qr = qrcode.QRCode(border=1)
            qr.add_data(uri)
            qr.make(fit=True)
            qr.print_ascii(invert=True)
        except ImportError:
            print("（未安装 qrcode，无法显示二维码）")
        print("\n  或手动添加：")
        print(f"    {uri}\n")
        print("登录时输入验证器中的 6 位动态码。")
        print("如需固定口令兜底，可在 .env 设置 WEB_PASSWORD=你的口令")
        return

    if "--verify" in args:
        i = args.index("--verify")
        code = args[i + 1] if i + 1 < len(args) else ""
        ok, msg = verify(code)
        print(f"{'✅' if ok else '❌'} {msg}")
        return

    if "--show" in args:
        print(f"认证状态：{'已启用' if auth_enabled() else '未启用（无口令时不拦截）'}")
        print(f"  用户名 WEB_USERNAME：{_env('WEB_USERNAME', 'admin')}")
        print(f"  TOTP 密钥 WEB_TOTP_SECRET：{'已设置' if _env('WEB_TOTP_SECRET') else '未设置'}")
        print(f"  固定口令 WEB_PASSWORD：{'已设置' if _env('WEB_PASSWORD') else '未设置'}")
        if _env("WEB_TOTP_SECRET"):
            uri = otp_provisioning_uri()
            print(f"  二维码链接：{uri}")
        return

    print(__doc__)


if __name__ == "__main__":
    main()
