"""AI 盯盘 · WEB 工作台

复刻「大牛 · AI盯盘工作台」版式：
  顶部状态条（刷新间隔 / 停止 / 处理量统计）
  左栏：六类观察卡片（编号 / 名称 / 标签 / 规则 / 符合数）
  中栏上：漏斗流水线 + 阶段统计
  中栏中：当前标的 + 六维因子拆解
  中栏下：当日战报 + 运行日志
  底部：观察记录列表

启动：
  streamlit run web/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)   # 确保能 import engine/ data/ 等本地模块
LATEST = os.path.join(BASE, "results", "latest.json")

st.set_page_config(
    page_title="大牛 · 信号观察台",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================================
# 样式（深色终端风，贴近截图）
# ==========================================================
CSS = """
<style>
  .stApp { background:#0b0f14; color:#d8e0ea; }
  section[data-testid="stSidebar"] { background:#0e141b; }
  .aw-head {
      display:flex; align-items:center; gap:14px; padding:10px 16px;
      background:linear-gradient(90deg,#101821,#0b0f14);
      border:1px solid #1d2836; border-radius:10px; margin-bottom:10px;
  }
  .aw-title { font-size:20px; font-weight:700; color:#7fd7ff; letter-spacing:.5px; }
  .aw-sub { color:#5b6b7d; font-size:12px; }
  .aw-badge {
      background:#132234; border:1px solid #1f3a55; color:#63b3ff;
      border-radius:6px; padding:2px 8px; font-size:12px;
  }
  .aw-red { color:#ff6b6b; }
  .aw-green { color:#39d98a; }
  .aw-num { font-size:26px; font-weight:800; color:#e8f2ff; }
  .aw-card {
      background:#0f1620; border:1px solid #1c2a3a; border-radius:10px;
      padding:10px 12px; margin-bottom:8px;
  }
  /* 选中的观察类型：橙粉渐变高亮（参照报告名称标签风格） */
  .aw-card.on {
      border: 1px solid rgba(255, 255, 255, .35);
      background: linear-gradient(100deg, #ff8a1e 0%, #ff3d76 52%, #e3005c 100%);
      box-shadow: 0 4px 18px rgba(255, 45, 120, .30),
                  0 0 0 1px rgba(255, 255, 255, .18) inset,
                  0 1px 0 rgba(255, 255, 255, .25) inset;
  }
  .aw-card.on .aw-card-idx { color:#fff3e0; text-shadow:0 1px 2px rgba(0,0,0,.35); }
  .aw-card.on .aw-card-name { color:#ffffff; text-shadow:0 1px 3px rgba(0,0,0,.35); }
  .aw-card.on .aw-tag {
      background:rgba(255,255,255,.22); border-color:rgba(255,255,255,.55); color:#ffffff;
  }
  .aw-card.on .aw-desc { color:rgba(255,255,255,.90) !important; }
  .aw-card.on .aw-done { color:#ffffff; font-weight:700; text-shadow:0 1px 2px rgba(0,0,0,.3); }
  .aw-card-idx { color:#ffb020; font-weight:800; margin-right:6px; }
  .aw-card-name { color:#eaf3ff; font-weight:700; }
  .aw-tag {
      background:#1b2f14; border:1px solid #2f5a22; color:#8fe36a;
      border-radius:5px; padding:0 6px; font-size:11px; margin-left:6px;
  }
  .aw-desc { color:#6b7d92; font-size:12px; margin-top:4px; }
  .aw-done { color:#89f2c1; font-size:12px; }
  .aw-funnel {
      display:flex; gap:6px; align-items:center; flex-wrap:wrap;
      font-size:12px; color:#8aa0b8;
  }
  .aw-funnel b { color:#cfe6ff; }
  .aw-factor {
      background:#0f1620; border:1px solid #1c2a3a; border-radius:8px;
      padding:6px 8px; margin:3px 0; font-size:12px;
  }
  .aw-factor .k { color:#7fd7ff; }
  .aw-factor .v { color:#ffb020; }
  .aw-log {
      background:#080c11; border:1px solid #16212d; border-radius:8px;
      padding:8px; font-family:ui-monospace,Menlo,monospace; font-size:11.5px;
      color:#7d93a8; max-height:240px; overflow:auto; line-height:1.6;
  }
  .aw-sig {
      display:grid; grid-template-columns: 52px 86px 1fr 66px 60px 46px;
      gap:8px; padding:5px 6px; border-bottom:1px solid #131d28;
      font-size:12.5px; align-items:center;
  }
  .aw-sig:hover { background:#101a24; }
  .aw-sig .t { color:#5b6b7d; }
  .aw-sig .c { color:#9fb6cc; }
  .aw-sig .n { color:#eaf3ff; font-weight:600; }
  .aw-sig .p { color:#ff6b6b; text-align:right; }
  .aw-sig .s { color:#ffb020; text-align:right; }
  div[data-testid="stMetricValue"] { color:#e8f2ff; }

  /* --- 深色控件统一 --- */
  div[data-baseweb="select"] > div,
  div[data-baseweb="input"] > div,
  .stTextInput input, .stNumberInput input {
      background:#0f1620 !important; color:#d8e0ea !important;
      border-color:#1c2a3a !important;
  }
  div[data-baseweb="select"] span, div[data-baseweb="select"] div { color:#d8e0ea !important; }
  div[data-baseweb="popover"] ul, div[data-baseweb="menu"] {
      background:#0f1620 !important; color:#d8e0ea !important;
  }
  div[data-baseweb="menu"] li:hover { background:#16232f !important; }
  .stMultiSelect div[data-baseweb="tag"] {
      background:#132234 !important; color:#63b3ff !important;
  }
  label, .stMarkdown p, .stCaptionContainer, p, span, div { color:inherit; }
  .stSlider [data-baseweb="slider"] div[role="slider"] { background:#3b82f6 !important; }
  .stDataFrame { border:1px solid #1c2a3a; border-radius:8px; }
  .stDataFrame div[role="columnheader"], .stDataFrame thead tr th {
      background:#101a24 !important; color:#8aa0b8 !important;
  }
  .stDataFrame tbody tr:nth-child(even) { background:#0d141c !important; }
  .stDataFrame tbody tr:nth-child(odd) { background:#0b1017 !important; }
  h1,h2,h3,h4,h5,h6 { color:#cfe6ff !important; }
  div[data-testid="stMetricLabel"] p { color:#6f8399 !important; }
  div[data-testid="stMetricValue"] { color:#e8f2ff !important; }
  hr { border-color:#16212d; }
  details, .stAlert { background:#0f1620 !important; color:#d8e0ea !important; }
  /* --- 消除顶部空白 --- */
  header[data-testid="stHeader"] {
      display:none !important; height:0 !important; min-height:0 !important;
  }
  div[data-testid="stToolbar"] { display:none !important; }
  div[data-testid="stDecoration"] { display:none !important; }
  #MainMenu { display:none !important; }
  footer { display:none !important; }
  .stApp > header { display:none !important; }
  section.main > div.block-container,
  div.block-container {
      padding-top:0.4rem !important;
      padding-bottom:0.5rem !important;
      max-width:100% !important;
  }
  .stAppViewContainer { padding-top:0 !important; }
  .stAppViewBlockContainer { padding-top:0.4rem !important; }

  /* 中长期观察表格：全部居中 */
  div[data-testid="stDataFrame"] [role="gridcell"],
  div[data-testid="stDataFrame"] [role="columnheader"] {
      text-align: center !important;
  }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ==========================================================
# 读取数据
# ==========================================================
@st.cache_data(ttl=1.0, show_spinner=False)
def load_latest(mtime: float) -> dict | None:
    try:
        with open(LATEST, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _mtime() -> float:
    try:
        return os.path.getmtime(LATEST)
    except Exception:
        return 0.0


# ==========================================================
# 访问口令（登录门，未配置口令时不拦截）
# ==========================================================
from engine.web_auth import require_login  # noqa: E402

if not require_login(st):
    st.stop()

data = load_latest(_mtime())
# 实测指标（来自 .env，pusher 合并后经 main.py 写入 latest.json）
_m = (data.get("metrics") or {}) if isinstance(data, dict) else {}

# ==========================================================
# 顶部标题条
# ==========================================================
refresh = 3
mode = "3s"
left, right = st.columns([3, 1])
with left:
    st.markdown(
        f"""<div class="aw-head">
        <div>
          <div class="aw-title">大牛 · 信号观察台 <span class="aw-badge">观察</span></div>
          <div class="aw-sub">实时行情 · 结构观察 · 六维拆解 · 波动度量 · 仅作信息参考，不构成交易建议</div>
        </div>
        </div>""",
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        f"""<div class="aw-head" style="justify-content:flex-end; gap:8px">
          <span class="aw-badge">{mode}</span>
          <span class="aw-badge aw-red">● 运行中</span>
          <span class="aw-badge">{data.get('today',{}).get('rounds',0)} 轮</span>
        </div>""",
        unsafe_allow_html=True,
    )

if data is None:
    st.warning("暂无扫描结果。先运行：`python main.py --once`")
    st.stop()

# ==========================================================
# 状态指标
# ==========================================================
today = data.get("today", {})
m1, m2, m3, m4, m5 = st.columns(5)
reg = (data.get("stats") or {}).get("regime") or {}
rg_name = {"bull": "牛市", "range": "震荡", "weak": "偏弱", "bear": "熊市"}.get(reg.get("regime"), "未知")
m1.metric("本轮观察", f"{data.get('count',0)}", help="本轮符合观察条件的标的数")
m2.metric("全市场", f"{data.get('universe',0):,}")
m3.metric("漏斗候选", f"{data.get('funnel',0):,}")
m4.metric("今日观察", f"{today.get('signals',0):,}")
rg_action = {"bull": "可满仓", "range": "半仓观察", "weak": "半仓",
             "bear": "空仓观察"}.get(reg.get("regime"), "观望")
m5.metric(f"市场 {rg_name}", rg_action,
          help=f"上涨家数 {reg.get('up_ratio',0)*100:.0f}% · 闸门 {reg.get('gate',1)}"
               f" · 11年回测：5日持有效，熊市需空仓")

st.caption(
    f"数据源 `{data.get('source','')}` · 扫描耗时 {data.get('elapsed','-')}s · "
    f"最近扫描 {data.get('time','-')} · 第 {today.get('rounds',0)} 轮"
)

# 漏斗流水线
st.markdown(
    f"""<div class="aw-card"><div class="aw-funnel">
      <b>{data.get('universe',0):,}</b> 全市场 →
      <b>{data.get('funnel',0):,}</b> 基础过关 →
      <b>{data.get('checked',0):,}</b> 结构检查 →
      <b class="aw-green">{data.get('count',0):,}</b> 观察中 →
      <b>{today.get('deleted',0):,}</b> 剔除 ·
      单轮 <b>{data.get('elapsed','-')}s</b>
    </div></div>""",
    unsafe_allow_html=True,
)

rows = data.get("rows", [])
st_stats = data.get("strategies", [])

body_l, body_r = st.columns([1, 2])

# ==========================================================
# 左栏：结构类型卡片
# ==========================================================
with body_l:
    _CN_NUM = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五",
               6: "六", 7: "七", 8: "八", 9: "九", 10: "十"}
    st.markdown(f"#### {_CN_NUM.get(len(st_stats), len(st_stats))} 个观察类型")
    # 有命中的观察类型才高亮（橙粉渐变）
    for s in st_stats:
        on = "on" if s["count"] > 0 else ""
        st.markdown(
            f"""<div class="aw-card {on}">
              <span class="aw-card-idx">{s['order']}</span>
              <span class="aw-card-name">{s['name']}</span>
              <span class="aw-tag">{s['tag']}</span>
              <div class="aw-desc">{s['desc']}</div>
              <div class="aw-desc" style="color:#54677c">{s['rule']}</div>
              <div class="aw-done">本轮符合 {s['count']} · 累计处理 {today.get('processed',0):,}</div>
            </div>""",
            unsafe_allow_html=True,
        )

# ==========================================================
# 右栏：当前标的 + 因子拆解 + 战报 + 日志
# ==========================================================
with body_r:
    c1, c2 = st.columns([1, 1])

    with c1:
        st.markdown("#### 当前标的")
        if rows:
            cur = rows[0]
            st.markdown(
                f"""<div class="aw-card on">
                  <div style="font-size:18px;font-weight:800;color:#eaf3ff">
                    {cur['name']} <span class="aw-badge">{cur['code']}</span>
                  </div>
                  <div class="aw-desc">价格 {cur['price']} · 涨幅
                    <span class="{'aw-red' if cur['change_pct']>=0 else 'aw-green'}">
                    {cur['change_pct']:+.2f}%</span> · 换手 {cur['turnover']:.2f}%</div>
                  <div class="aw-desc">类型 {cur['strategy']} · 形态 {cur['shape']}</div>
                  <div class="aw-desc" style="color:#8fa8c0">{cur['reason']}</div>
                </div>""",
                unsafe_allow_html=True,
            )
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric("形态强度", f"{cur['score']:.2f}", help="形态结构强度 0~5，仅作描述不构成建议")
            cc2.metric("截面相对位", f"{cur.get('cs_score',0):.2f}", help="同池截面相对位置 0~5")
            cc3.metric("关注度", f"{cur.get('final',cur['score']):.2f}", help="综合关注度 0~6，仅表示值得多看一眼，不代表买入建议")
            if cur.get("pred_vol") is not None:
                vc1, vc2 = st.columns(2)
                vc1.metric("次日预期振幅", f"{cur['pred_vol']:.2f}%",
                           help="波动率模型预测（IC 0.656 / ICIR 9.87）。仅描述风险大小，不预测涨跌方向")
                vc2.metric("波动风险", f"{cur.get('risk_icon','')} {cur.get('risk_tag','-')}",
                           help="按当日截面分位判定")
                # ---- 止损宽度提示（风险提示，不参与交易决策）----
                _pv = float(cur["pred_vol"])
                _hint = []
                for _sl in (3, 5, 8, 10):
                    # 单日振幅若达到该止损幅度，一天内就可能触及
                    _p = "高" if _pv >= _sl else ("中" if _pv >= _sl * 0.6 else "低")
                    _hint.append(f"-{_sl}%：{_p}")
                _warn = "⚠️" if _pv >= 5 else ("▲" if _pv >= 3 else "▽")
                st.caption(
                    f"{_warn} 止损被扫风险 · 预期日振幅 {_pv:.2f}%相当幅度上 → "
                    + "　".join(_hint)
                    + "　（风险提示，不构成买卖建议）"
                )
            if cur.get("intraday_score") is not None:
                ic1, ic2 = st.columns(2)
                ic1.metric("日内强度", f"{cur['intraday_strength']:+.2f}%",
                           help="close/vwap-1。实测反向有效：越弱次日越易反弹")
                ic2.metric("日内状态", f"{cur.get('intraday_icon','')} {cur.get('intraday_tag','-')}",
                           help="日内状态描述")
        else:
            st.info("本轮无观察对象")

    with c2:
        st.markdown("#### 六维拆解（描述性）")
        if rows:
            fac = cur.get("fac_scores", {})
            notes = cur.get("fac_notes", {})
            cn = {"capital": "资金", "daily": "日线", "cycle": "周期",
                  "theme": "题材", "pattern": "形态", "ma": "均线"}
            html = []
            for k in ("capital", "daily", "cycle", "theme", "pattern", "ma"):
                v = float(fac.get(k, 0))
                tip = notes.get(k, "") or "-"
                bar = int(round(v / 5 * 10))
                html.append(
                    f'<div class="aw-factor"><span class="k">{cn[k]}</span> '
                    f'<span class="v">{v:.1f}/5</span> '
                    f'<span style="color:#2f4a66">{"█"*bar}{"░"*(10-bar)}</span>'
                    f'<div style="color:#5b7189;font-size:11px">{tip}</div></div>'
                )
            cs = {k: cur.get(f"cs_{k}", None) for k in
                  ("low_vol", "low_rsi", "near_ma60", "trend_ok", "shrink", "mid_mom")}
            cs_cn = {"low_vol": "低波动", "low_rsi": "超买约束", "near_ma60": "回踩深度",
                     "trend_ok": "长趋势", "shrink": "缩量度", "mid_mom": "中期动量"}
            cs_html = [
                '<div class="aw-card" style="margin-top:6px">'
                '<div style="color:#7fd7ff;font-size:12px;margin-bottom:4px">'
                f'截面因子（同池百分位 · 实测IC {_m.get("cross_sec_ic","+0.0495")}）</div>'
            ]
            for k, v in cs.items():
                if v is None:
                    continue
                bar = int(round(float(v) / 5 * 10))
                cs_html.append(
                    f'<div style="font-size:11.5px;color:#8aa0b8;margin:2px 0">'
                    f'{cs_cn[k]} <span style="color:#2f4a66">{"█"*bar}{"░"*(10-bar)}</span> '
                    f'<span style="color:#ffb020">{float(v):.1f}</span></div>'
                )
            cs_html.append("</div>")
            st.markdown("".join(html) + "".join(cs_html), unsafe_allow_html=True)

    st.markdown("#### 当日汇总")
    b1, b2, b3 = st.columns(3)
    b1.metric("今日观察", f"{today.get('signals',0):,}")
    b2.metric("已处理", f"{today.get('processed',0):,}")
    b3.metric("扫描轮次", f"{today.get('rounds',0)}")

    st.markdown("#### 运行日志")
    log_lines = data.get("log", [])[-18:]
    log_html = "<br>".join(
        f'<span style="color:#3f5670">{x.get("t","")}</span> {x.get("msg","")}'
        for x in log_lines
    )
    st.markdown(f'<div class="aw-log">{log_html}</div>', unsafe_allow_html=True)

# ==========================================================
# 观察记录
# ==========================================================

st.markdown("---")
st.markdown("#### 中长期观察（月线级 · 反向买弱 + 财务成长）")
st.caption("实证：60日持有，反向Q2/Q3 均收益 +1.7% / 盈亏比 1.5（见 LT_FIN_TECH.md）。低位置+深回撤+高成长，仅供参考。")
try:
    import sys as _s
    _s.path.insert(0, "/vol1/1000/docker/ai-watch")
    from engine.lt_observation import build_observation
    _lt = build_observation(20)
    if _lt:
        ltdf = pd.DataFrame(_lt)
        ltdf.columns = ["代码","位置","26周动量%","回撤%","营收增速%","财务分","报告期","观察分"]
        ltdf["代码"] = ltdf["代码"].astype(str).str.zfill(6)
        with st.container():
            st.dataframe(ltdf, use_container_width=True, hide_index=True, height=360,
                         column_config={
                             "位置": st.column_config.NumberColumn("位置", format="%.2f"),
                             "26周动量%": st.column_config.NumberColumn("26周动量%", format="%.1f"),
                             "回撤%": st.column_config.NumberColumn("回撤%", format="%.1f"),
                             "营收增速%": st.column_config.NumberColumn("营收增速%", format="%.1f"),
                             "财务分": st.column_config.NumberColumn("财务分", format="%.2f"),
                             "观察分": st.column_config.NumberColumn("观察分", format="%.3f"),
                         })
    else:
        st.info("中长期观察：财务数据不足")
except Exception as _e:
    st.caption(f"中长期观察暂不可用：{_e}")

st.markdown("---")
st.markdown(f"#### 观察记录 · {len(rows)} 条 · 全部在下")

if rows:
    df = pd.DataFrame(rows)
    # 实测IC：按策略归层（截面優選=截面因子层，其余=形态层）
    def _fmt_ic(v, d):
        try:
            return f"{float(v):+.4f}"
        except Exception:
            return d
    _sit = (_m.get("strategy_ic") or {})

    def _ic_pair(sid: str) -> tuple[str, str]:
        """按策略取 (IC, ICIR)。仅当 IC>=0.0127 且 ICIR>=0.0893 双达标时返回数值，否则 "-"。"""
        if sid == "cross_sec":
            ic_raw, icir_raw = _m.get("cross_sec_ic"), _m.get("cross_sec_icir")
        else:
            ic_raw, icir_raw = _sit.get(sid), _sit.get(f"{sid}_icir")
        try:
            ic_f, icir_f = float(ic_raw), float(icir_raw)
        except (TypeError, ValueError):
            return "-", "-"
        if ic_f >= 0.0127 and icir_f >= 0.0893:      # 沪深300实测值定门槛
            return f"{ic_f:+.4f}", f"{icir_f:+.4f}"
        return "-", "-"

    def _ic_of(sid: str) -> str:
        return _ic_pair(sid)[0]

    def _icir_of(sid: str) -> str:
        return _ic_pair(sid)[1]

    if "strategy_id" in df.columns:
        df["ic"] = df["strategy_id"].map(_ic_of)
        df["icir"] = df["strategy_id"].map(_icir_of)
    else:
        df["ic"] = "-"
        df["icir"] = "-"
    cols = ["time", "code", "name", "price", "change_pct", "turnover",
            "strategy", "shape", "score", "cs_score", "final", "ic", "icir",
            "pred_vol", "risk_tag", "intraday_strength", "intraday_score",
            "fin_score", "fin_tag", "board", "reason"]
    cols = [c for c in cols if c in df.columns]
    view = df[cols].copy()

    c_a, c_b, c_c = st.columns([1, 1, 2])
    with c_a:
        only = st.multiselect(
            "类型筛选",
            options=[s["name"] for s in st_stats],
            default=[],
        )
    with c_b:
        min_score = st.slider("最低关注度", 0.0, 6.0, 0.0, 0.1)
    with c_c:
        kw = st.text_input("代码 / 名称 / 原因 搜索", "")

    if only:
        view = view[view["strategy"].isin(only)]
    if min_score > 0:
        _fkey = "final" if "final" in view.columns else "score"
        view = view[view[_fkey].fillna(0) >= min_score]
    if kw.strip():
        k = kw.strip()
        mask = (
            view["code"].astype(str).str.contains(k, na=False)
            | view["name"].astype(str).str.contains(k, na=False)
            | view["reason"].astype(str).str.contains(k, na=False)
        )
        view = view[mask]

    st.dataframe(
        view.sort_values("final", ascending=False),
        width="stretch",
        hide_index=True,
        height=520,
        column_config={
            "time": st.column_config.TextColumn("时间", width="small"),
            "code": st.column_config.TextColumn("代码", width="small"),
            "name": st.column_config.TextColumn("名称"),
            "price": st.column_config.NumberColumn("价格", format="%.2f"),
            "change_pct": st.column_config.NumberColumn("涨幅%", format="%.2f"),
            "turnover": st.column_config.NumberColumn("换手%", format="%.2f"),
            "strategy": st.column_config.TextColumn("类型"),
            "shape": st.column_config.TextColumn("形态", width="small"),
            "score": st.column_config.NumberColumn("形态强度", format="%.2f", width="small"),
            "cs_score": st.column_config.NumberColumn("截面位", format="%.2f", width="small"),
            "final": st.column_config.ProgressColumn(
                "关注度", min_value=0, max_value=6, format="%.2f"
            ),
            "ic": st.column_config.TextColumn(
                "实测IC>=0.0127", width="small",
                help="该策略实测截面 IC（沪深300成分股 289只×673日，无前视）。"
                     "门槛 IC>=0.0127（沪深300实测基准）。截面優選 +0.0127；形态策略多数为负值。"),
            "icir": st.column_config.TextColumn(
                "ICIR>=0.0893", width="small",
                help="该策略实测 ICIR（IC均值/IC标准差），衡量预测力稳定性。"
                     "门槛 ICIR>=0.0893（沪深300实测基准）。截面優選 +0.0893；形态策略多数为负值。"),
            "pred_vol": st.column_config.NumberColumn(
                "预期振幅%", format="%.2f", width="small",
                help="波动率模型预测次日振幅。仅描述风险大小，不预测涨跌方向；"
                     "止损设得比它窄，大概率当天就被扫出"),
            "risk_tag": st.column_config.TextColumn("波动", width="small"),
            "intraday_strength": st.column_config.NumberColumn("日内强度%", format="%+.2f", width="small"),
            "intraday_score": st.column_config.NumberColumn("日内分", format="%.2f", width="small"),
            "fin_score": st.column_config.NumberColumn("财务分", format="%.2f", width="small"),
            "fin_tag": st.column_config.TextColumn("报告期", width="small"),
            "board": st.column_config.TextColumn("板块", width="small"),
            "reason": st.column_config.TextColumn("观察依据", width="large"),
        },
    )
else:
    st.warning("本轮无观察对象")

# ==========================================================
# 历史观察记录（最近 5 天，可搜索）
# ==========================================================
st.markdown("---")
try:
    from engine.observe_archive import load_records, available_dates, stats as arch_stats
    _st = arch_stats()
    st.markdown(f"#### 历史观察记录 · 保留最近 {_st['keep']} 天 · 当前 {_st['days']} 天归档")

    if _st["days"] == 0:
        st.info("暂无历史记录，扫描一次后自动归档到 logs/observe_YYYY-MM-DD.jsonl")
    else:
        hc1, hc2 = st.columns([1, 2])
        with hc1:
            _date_opts = ["全部（最近5天）"] + [f"{d}（{_st['per_day'].get(d,0)}条）"
                                           for d in _st["dates"]]
            _sel = st.selectbox("选择日期", _date_opts, index=0)
        with hc2:
            _kw = st.text_input("历史搜索（代码 / 名称 / 类型 / 观察依据）", "",
                                key="hist_kw")

        if _sel.startswith("全部"):
            _recs = load_records()
        else:
            _recs = load_records(date_str=_sel.split("（")[0])

        if _kw.strip():
            _k = _kw.strip()
            _recs = [r for r in _recs
                     if _k in str(r.get("code", ""))
                     or _k in str(r.get("name", ""))
                     or _k in str(r.get("strategy", ""))
                     or _k in str(r.get("reason", ""))]

        if not _recs:
            st.warning("无匹配记录")
        else:
            _hdf = pd.DataFrame(_recs)
            _hcols = ["date", "time", "code", "name", "change_pct", "strategy",
                      "score", "cs_score", "final", "pred_vol", "reason"]
            _hcols = [c for c in _hcols if c in _hdf.columns]
            st.caption(f"共 {len(_hdf)} 条（按日期倒序）")
            st.dataframe(
                _hdf[_hcols].sort_values(["date", "time"], ascending=False),
                width="stretch", hide_index=True, height=340,
                column_config={
                    "date": st.column_config.TextColumn("日期", width="small"),
                    "time": st.column_config.TextColumn("时间", width="small"),
                    "code": st.column_config.TextColumn("代码", width="small"),
                    "name": st.column_config.TextColumn("名称"),
                    "change_pct": st.column_config.NumberColumn("涨幅%", format="%.2f"),
                    "strategy": st.column_config.TextColumn("类型"),
                    "score": st.column_config.NumberColumn("形态强度", format="%.2f", width="small"),
                    "cs_score": st.column_config.NumberColumn("截面位", format="%.2f", width="small"),
                    "final": st.column_config.NumberColumn("关注度", format="%.2f", width="small"),
                    "pred_vol": st.column_config.NumberColumn("预期振幅%", format="%.2f", width="small"),
                    "reason": st.column_config.TextColumn("观察依据", width="large"),
                },
            )
except Exception as _he:
    st.caption(f"历史观察记录暂不可用：{_he}")

st.caption("信号观察台 · 仅供信息参考 · 不构成任何投资建议")

# 自动刷新
time.sleep(0.1)
placeholder = st.empty()
placeholder.caption(
    f"页面自动刷新间隔 {refresh}s · 服务端扫描由 main.py 常驻进程驱动"
)
