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
import re
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE, ".env")
# 「当天有效」记录：记录最近一次成功登录的日期（YYYY-MM-DD）
DAY_PASS_PATH = os.path.join(BASE, "results", ".web_auth_day")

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
                    # 保留原行「 # 行内注释」部分
                    _m = re.search(r"\s+#", line)
                    _c = line[_m.start():].rstrip() if _m else ""
                    lines.append(f"{key}={value}{_c}\n")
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
def _today() -> str:
    return time.strftime("%Y-%m-%d")


def mark_day_pass() -> None:
    """记录「当天已通过验证」"""
    try:
        os.makedirs(os.path.dirname(DAY_PASS_PATH), exist_ok=True)
        with open(DAY_PASS_PATH, "w", encoding="utf-8") as f:
            f.write(_today())
    except Exception:
        pass


def clear_day_pass() -> None:
    """清除「当天有效」记录（手动撤销时用）"""
    try:
        if os.path.exists(DAY_PASS_PATH):
            os.remove(DAY_PASS_PATH)
    except Exception:
        pass


def day_pass_valid() -> bool:
    """今天是否已通过验证（勾选过「当天有效」）"""
    try:
        if not os.path.exists(DAY_PASS_PATH):
            return False
        with open(DAY_PASS_PATH, encoding="utf-8") as f:
            return f.read().strip() == _today()
    except Exception:
        return False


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
def require_login(st, tr=None) -> bool:
    """Streamlit 登录门。已登录返回 True；未登录渲染 Authenticator 风格卡片并返回 False。

    用法（页面顶部调用一次）：
        from engine.web_auth import require_login
        if not require_login(st):
            st.stop()
    """
    _tr = tr if callable(tr) else (lambda s: "" if s is None else str(s))
    if not auth_enabled():
        return True

    if st.session_state.get("aw_authed"):
        return True

    # 「当天有效」：今天已通过验证则直接放行，无需再输入动态码
    if day_pass_valid():
        st.session_state["aw_authed"] = True
        st.session_state["aw_day_pass"] = True
        return True

    # ---- 登录页：暖色系居中卡片（桌面/手机双端适配）----
    st.markdown("""<style>
    header[data-testid="stHeader"],
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"],
    #MainMenu, footer, .stApp > header { display:none !important; }
    .stApp {
        background: linear-gradient(160deg, #fdf6ec 0%, #faecdc 55%, #f5dfc7 100%) !important;
        color: #3b2617 !important;
    }
    section.main > div.block-container,
    div.block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
        max-width: 100% !important;
    }
    /* 登录卡片真正包裹容器：桌面居中 440px，手机自适应满宽留边 */
    .st-key-aw_login_card {
        max-width: 440px !important;
        width: 100% !important;
        margin: 5vh auto 0 !important;
        padding: 28px 28px 24px !important;
        background: #fffdf9 !important;
        border: 1px solid #e4cca8 !important;
        border-radius: 16px !important;
        box-shadow: 0 12px 36px rgba(140, 82, 30, .12) !important;
    }
    .aw-login-head {
        display: flex; align-items: center; gap: 10px; margin-bottom: 6px;
    }
    .aw-login-icon {
        width: 34px; height: 34px; border-radius: 10px; flex-shrink: 0;
        background: linear-gradient(135deg, #9a3412, #c2410c);
        display: inline-flex; align-items: center; justify-content: center;
        color: #ffffff;
    }
    .aw-login-title {
        font-size: 20px; font-weight: 800; color: #7c2d12; letter-spacing: .3px;
        line-height: 1.25;
    }
    .aw-login-sub {
        color: #6b4f39; font-size: 13.5px; margin-bottom: 14px; line-height: 1.5;
    }
    .aw-login-hint {
        color: #6b4f39; font-size: 13px; margin-top: 12px; line-height: 1.6;
        padding-top: 12px; border-top: 1px solid #f0e0ca;
    }
    .aw-login-msg-ok {
        color: #166534; background: #f0fdf4; border: 1px solid #bbf7d0;
        border-radius: 8px; padding: 10px 12px; font-size: 13.5px; font-weight: 600;
    }
    .aw-login-msg-err {
        color: #991b1b; background: #fef2f2; border: 1px solid #fecaca;
        border-radius: 8px; padding: 10px 12px; font-size: 13.5px; font-weight: 600;
    }
    .stTextInput input {
        background: #fffdf9 !important; color: #3b2617 !important;
        border: 1px solid #d9be9d !important; min-height: 44px !important;
        font-size: 15px !important;
    }
    .stTextInput input::placeholder { color: #8c6d52 !important; }
    .stTextInput input:focus {
        border-color: #b45309 !important; box-shadow: 0 0 0 1px #b45309 !important;
    }
    label, [data-testid="stWidgetLabel"] p {
        color: #5c3a21 !important; font-weight: 600 !important; font-size: 14px !important;
    }
    [data-testid="stCheckbox"] {
        min-height: 44px !important; display: flex !important; align-items: center !important;
    }
    [data-testid="stCheckbox"] label { min-height: 44px !important; align-items: center !important; }
    [data-testid="stCheckbox"] label span { color: #4a3525 !important; font-size: 13.5px !important; }
    .stFormSubmitButton button {
        background: linear-gradient(95deg, #c2410c 0%, #9a3412 100%) !important;
        color: #ffffff !important; border: none !important; font-weight: 700 !important;
        min-height: 46px !important; font-size: 15px !important; border-radius: 10px !important;
        box-shadow: 0 4px 12px rgba(154, 52, 18, .25) !important;
    }
    .stFormSubmitButton button:hover { filter: brightness(1.06); }
    .stFormSubmitButton button p { color: #ffffff !important; font-size: 15px !important; }
    [data-testid="stForm"] {
        border: none !important; padding: 0 !important; background: transparent !important;
    }
    .stCaptionContainer p, .stCaptionContainer span {
        color: #6b4f39 !important; font-size: 13px !important;
    }
    .stCode pre {
        background: #f6e6d3 !important; color: #4a2f18 !important; border: 1px solid #e4cca8 !important;
    }
    @media (max-width: 768px) {
        section.main > div.block-container,
        div.block-container {
            padding: 1rem 0.9rem 1.5rem !important;
        }
        .st-key-aw_login_card {
            margin: 2vh auto 0 !important;
            padding: 20px 18px 18px !important;
            border-radius: 14px !important;
        }
        .aw-login-title { font-size: 18px; }
    }
    </style>""", unsafe_allow_html=True)

    _lock_svg = (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="11" width="16" height="10" rx="2"/>'
        '<path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>'
    )
    _has_pw_fallback = bool(_env("WEB_PASSWORD"))

    with st.container(border=True, key="aw_login_card"):
        st.markdown(
            f'<div class="aw-login-head"><span class="aw-login-icon">{_lock_svg}</span>'
            f'<div class="aw-login-title">{_tr(_APP_NAME)}</div></div>'
            f'<div class="aw-login-sub">{_tr("请输入验证器中的 6 位一次性动态码登录")}</div>',
            unsafe_allow_html=True,
        )

        if _env("WEB_TOTP_SECRET") and not _env("WEB_TOTP_BOUND"):
            # 仅在首次绑定前显示二维码；成功登录后置 WEB_TOTP_BOUND=1，二维码自动消失
            st.caption(_tr("用 Microsoft/Google Authenticator 扫描下方二维码，输入 6 位动态码完成首次绑定："))
            try:
                import qrcode
                from io import BytesIO
                uri = otp_provisioning_uri()
                qr = qrcode.QRCode(box_size=6, border=2)
                qr.add_data(uri)
                qr.make(fit=True)
                img = qr.make_image(fill_color="#4a2f18", back_color="white")
                buf = BytesIO()
                img.save(buf, format="PNG")
                st.image(buf.getvalue(), width=180, caption=_tr("扫描此码绑定验证器（仅首次显示）"))
            except Exception as e:
                st.caption(_tr(f"二维码生成失败：{e}；请在 .env 查看 WEB_TOTP_SECRET 手动添加"))
            st.code(otp_provisioning_uri(), language=None)

        with st.form("aw_login", clear_on_submit=False):
            username = st.text_input(
                _tr("用户名"),
                value=_env("WEB_USERNAME", "admin"),
                placeholder=_tr("请输入用户名"),
            )
            code_kwargs: dict = {
                "type": "password",
                "placeholder": _tr("输入 6 位动态码" if not _has_pw_fallback else "输入 6 位动态码或固定口令"),
                "autocomplete": "one-time-code",
            }
            if not _has_pw_fallback:
                code_kwargs["max_chars"] = 6
            code = st.text_input(_tr("一次性验证码"), **code_kwargs)
            day_pass = st.checkbox(_tr("当天有效（今日无需再输入验证码）"), value=False)
            ok = st.form_submit_button(_tr("登录"), width="stretch")

        if ok:
            passed, msg = verify(code, username)
            if passed:
                st.session_state["aw_authed"] = True
                if day_pass:
                    mark_day_pass()
                    st.session_state["aw_day_pass"] = True
                # 首次登录成功 → 标记已绑定，二维码之后不再显示
                if _env("WEB_TOTP_SECRET") and not _env("WEB_TOTP_BOUND"):
                    _set_env("WEB_TOTP_BOUND", "1")
                st.markdown(f'<div class="aw-login-msg-ok">{_tr(f"验证通过：{msg}")}</div>',
                            unsafe_allow_html=True)
                time.sleep(0.4)
                st.rerun()
            else:
                st.markdown(f'<div class="aw-login-msg-err">{_tr(f"登录失败：{msg}")}</div>',
                            unsafe_allow_html=True)

        st.markdown(
            '<div class="aw-login-hint">'
            f'{_tr("提示：动态码由 Microsoft / Google Authenticator 生成，每 30 秒刷新一次。")}'
            '</div>',
            unsafe_allow_html=True,
        )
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
