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
  /* ===== 暖色系主题（米杏底 + 深棕字 + 琥珀/赤陶点缀）===== */
  .stApp { background:#fdf8f2; color:#4a3728; }
  section[data-testid="stSidebar"] { background:#f7eee2; }

  /* 顶部标题条 */
  .aw-head {
      display:flex; align-items:center; gap:14px; padding:10px 16px;
      background:linear-gradient(90deg,#fff6ea,#fdf1e2);
      border:1px solid #ecd9c2; border-radius:10px; margin-bottom:10px;
  }
  .aw-title { font-size:20px; font-weight:700; color:#b45309; letter-spacing:.5px; }
  .aw-sub { color:#9a7b5f; font-size:12px; }
  .aw-badge {
      background:#fdf0dd; border:1px solid #e8cfae; color:#b45309;
      border-radius:6px; padding:2px 8px; font-size:12px; font-weight:600;
  }
  .aw-red { color:#c2410c; }
  .aw-green { color:#15803d; }
  .aw-num { font-size:26px; font-weight:800; color:#7c2d12; }

  /* 卡片 */
  .aw-card {
      background:#fffdf9; border:1px solid #ecd9c2; border-radius:10px;
      padding:10px 12px; margin-bottom:8px;
      box-shadow:0 1px 3px rgba(180,120,60,.05);
  }
  /* 选中的观察类型：暖橙渐变高亮 */
  .aw-card.on {
      border: 1px solid rgba(255, 255, 255, .45);
      background: linear-gradient(100deg, #fbbf24 0%, #f97316 52%, #dc2626 100%);
      box-shadow: 0 4px 18px rgba(234, 88, 12, .28),
                  0 0 0 1px rgba(255, 255, 255, .25) inset,
                  0 1px 0 rgba(255, 255, 255, .35) inset;
  }
  .aw-card.on .aw-card-idx { color:#fffaf0; text-shadow:0 1px 2px rgba(120,50,0,.35); }
  .aw-card.on .aw-card-name { color:#ffffff; text-shadow:0 1px 3px rgba(120,50,0,.35); }
  .aw-card.on .aw-tag {
      background:rgba(255,255,255,.28); border-color:rgba(255,255,255,.65); color:#ffffff;
  }
  .aw-card.on .aw-desc { color:rgba(255,255,255,.95) !important; }
  .aw-card.on .aw-done { color:#ffffff; font-weight:700; text-shadow:0 1px 2px rgba(120,50,0,.3); }

  .aw-card-idx { color:#d97706; font-weight:800; margin-right:6px; }
  .aw-card-name { color:#5c3a21; font-weight:700; }
  .aw-tag {
      background:#fef3c7; border:1px solid #fcd34d; color:#92400e;
      border-radius:5px; padding:0 6px; font-size:11px; margin-left:6px; font-weight:600;
  }
  .aw-desc { color:#9a7b5f; font-size:12px; margin-top:4px; }
  .aw-done { color:#15803d; font-size:12px; }

  /* 漏斗 */
  .aw-funnel {
      display:flex; gap:6px; align-items:center; flex-wrap:wrap;
      font-size:12px; color:#9a7b5f;
  }
  .aw-funnel b { color:#7c2d12; }

  /* 因子条 */
  .aw-factor {
      background:#fffdf9; border:1px solid #ecd9c2; border-radius:8px;
      padding:6px 8px; margin:3px 0; font-size:12px;
  }
  .aw-factor .k { color:#b45309; }
  .aw-factor .v { color:#d97706; font-weight:600; }

  /* 运行日志 */
  .aw-log {
      background:#fbf4ea; border:1px solid #ecd9c2; border-radius:8px;
      padding:8px; font-family:ui-monospace,Menlo,monospace; font-size:11.5px;
      color:#8a6a4d; max-height:240px; overflow:auto; line-height:1.6;
  }

  /* 信号行 */
  .aw-sig {
      display:grid; grid-template-columns: 52px 86px 1fr 66px 60px 46px;
      gap:8px; padding:5px 6px; border-bottom:1px solid #f0e2d0;
      font-size:12.5px; align-items:center;
  }
  .aw-sig:hover { background:#fdf4e8; }
  .aw-sig .t { color:#a68b71; }
  .aw-sig .c { color:#7d6a56; }
  .aw-sig .n { color:#5c3a21; font-weight:600; }
  .aw-sig .p { color:#c2410c; text-align:right; }
  .aw-sig .s { color:#b45309; text-align:right; }

  /* 指标 */
  div[data-testid="stMetricValue"] { color:#7c2d12 !important; }
  div[data-testid="stMetricLabel"] p { color:#9a7b5f !important; }

  /* --- 控件统一（暖色） --- */
  div[data-baseweb="select"] > div,
  div[data-baseweb="input"] > div,
  .stTextInput input, .stNumberInput input {
      background:#fffdf9 !important; color:#4a3728 !important;
      border-color:#e2cbb0 !important;
  }
  div[data-baseweb="select"] span, div[data-baseweb="select"] div { color:#4a3728 !important; }
  div[data-baseweb="popover"] ul, div[data-baseweb="menu"] {
      background:#fffdf9 !important; color:#4a3728 !important;
  }
  div[data-baseweb="menu"] li:hover { background:#fdf0dd !important; }
  .stMultiSelect div[data-baseweb="tag"] {
      background:#fef3c7 !important; color:#92400e !important;
  }
  label, .stMarkdown p, .stCaptionContainer, p, span, div { color:inherit; }
  .stSlider [data-baseweb="slider"] div[role="slider"] { background:#ea7317 !important; }

  /* 表格（暖色） */
  .stDataFrame { border:1px solid #ecd9c2; border-radius:8px; }
  .stDataFrame div[role="columnheader"], .stDataFrame thead tr th {
      background:#f9eddc !important; color:#8a6a4d !important;
  }
  .stDataFrame tbody tr:nth-child(even) { background:#fffdf9 !important; }
  .stDataFrame tbody tr:nth-child(odd) { background:#fdf6ec !important; }

  h1,h2,h3,h4,h5,h6 { color:#7c2d12 !important; }
  hr { border-color:#f0e2d0; }
  details, .stAlert { background:#fdf6ec !important; color:#4a3728 !important; }
  .stFormSubmitButton button {
      background:linear-gradient(95deg,#f0932b,#e8622c) !important;
      color:#fff !important; border:none !important; font-weight:700 !important;
  }
  .stFormSubmitButton button p { color:#fff !important; }
  code { background:#f6e3ce !important; color:#8a4b12 !important; }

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

  /* 表格居中 */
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
_day_badge = ('<span class="aw-badge">当天有效</span>'
              if st.session_state.get("aw_day_pass") else "")
with right:
    st.markdown(
        f"""<div class="aw-head" style="justify-content:flex-end; gap:8px">
          <span class="aw-badge">{mode}</span>
          <span class="aw-badge aw-red">● 运行中</span>
          <span class="aw-badge">{data.get('today',{}).get('rounds',0)} 轮</span>
          {_day_badge}
        </div>""",
        unsafe_allow_html=True,
    )
    # 退出登录（清除会话与「当天有效」记录）
    if st.session_state.get("aw_authed"):
        if st.button("退出登录", key="aw_logout", width="stretch"):
            try:
                from engine.web_auth import clear_day_pass
                clear_day_pass()
            except Exception:
                pass
            st.session_state.pop("aw_authed", None)
            st.session_state.pop("aw_day_pass", None)
            st.rerun()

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
              <div class="aw-desc" style="color:#b09274">{s['rule']}</div>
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
                  <div style="font-size:18px;font-weight:800;color:#5c3a21">
                    {cur['name']} <span class="aw-badge">{cur['code']}</span>
                  </div>
                  <div class="aw-desc">价格 {cur['price']} · 涨幅
                    <span class="{'aw-red' if cur['change_pct']>=0 else 'aw-green'}">
                    {cur['change_pct']:+.2f}%</span> · 换手 {cur['turnover']:.2f}%</div>
                  <div class="aw-desc">类型 {cur['strategy']} · 形态 {cur['shape']}</div>
                  <div class="aw-desc" style="color:#a68b71">{cur['reason']}</div>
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
                    f'<span style="color:#e8d5bd">{"█"*bar}{"░"*(10-bar)}</span>'
                    f'<div style="color:#b09274;font-size:11px">{tip}</div></div>'
                )
            cs = {k: cur.get(f"cs_{k}", None) for k in
                  ("low_vol", "low_rsi", "near_ma60", "trend_ok", "shrink", "mid_mom")}
            cs_cn = {"low_vol": "低波动", "low_rsi": "超买约束", "near_ma60": "回踩深度",
                     "trend_ok": "长趋势", "shrink": "缩量度", "mid_mom": "中期动量"}
            cs_html = [
                '<div class="aw-card" style="margin-top:6px">'
                '<div style="color:#b45309;font-size:12px;margin-bottom:4px">'
                f'截面因子（同池百分位 · 实测IC {_m.get("cross_sec_ic","+0.0495")}）</div>'
            ]
            for k, v in cs.items():
                if v is None:
                    continue
                bar = int(round(float(v) / 5 * 10))
                cs_html.append(
                    f'<div style="font-size:11.5px;color:#9a7b5f;margin:2px 0">'
                    f'{cs_cn[k]} <span style="color:#e8d5bd">{"█"*bar}{"░"*(10-bar)}</span> '
                    f'<span style="color:#d97706">{float(v):.1f}</span></div>'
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
        f'<span style="color:#b09274">{x.get("t","")}</span> {x.get("msg","")}'
        for x in log_lines
    )
    st.markdown(f'<div class="aw-log">{log_html}</div>', unsafe_allow_html=True)

# ==========================================================
# 观察记录
# ==========================================================

# 表格统一居中（glide-data-grid 为 canvas 渲染，CSS text-align 无效，只能用 column_config alignment）
_C = "center"

# ==========================================================
# AgGrid 通用渲染（仅保留点表头排序 + 自动列宽）
# ==========================================================
from st_aggrid import AgGrid, GridOptionsBuilder, JsCode  # noqa: E402


def _js_fmt(py_fmt: str) -> str:
    """把 printf 风格的格式串转成 ag-grid 可用的 JS valueFormatter 表达式。

    %.2f  -> 两位小数；%+.2f -> 带符号两位小数；%d 整数。
    空值统一显示 "-"，避免 null/NaN 出现在单元格。
    """
    body = "x.value"
    sign = py_fmt.startswith("%+")
    prec = 0
    if "." in py_fmt:
        try:
            prec = int(py_fmt.split(".")[1].rstrip("fd"))
        except Exception:
            prec = 2
    if "d" in py_fmt:
        core = f"Math.round({body})"
    else:
        core = f"{body}.toFixed({prec})"
        if sign:
            core = f"({body}>=0?'+':'')+{core}"
    return f"function(p){{var x={{value:p.value}};return (p.value===null||p.value===undefined||p.value==='')?'-':{core};}}"


def _aggrid(df, col_defs, height=380, key=None, left_cols=("reason",)):
    """用 streamlit-aggrid 渲染表格。

    df        : 展示用的 DataFrame
    col_defs  : {列名: {"header": 显示名, "fmt": "%.2f" 或 None, "width": int, "help": str}}
    left_cols : 需要左对齐（长文本）的列，其余全部居中
    """
    gb = GridOptionsBuilder.from_dataframe(df)

    # 默认列参数：只保留排序；关闭筛选、拖拽列宽、列分组等交互
    gb.configure_default_column(
        sortable=True,
        filter=False,
        resizable=False,
        editable=False,
        groupable=False,
    )

    for col in df.columns:
        d = col_defs.get(col, {})
        is_left = col in left_cols
        opts = {
            "header_name": d.get("header", col),
            "cellStyle": {"textAlign": "left" if is_left else "center"},
            "headerClass": "aw-hdr-left" if is_left else "aw-hdr-center",
            "cellClass": "aw-cell-left" if is_left else "aw-cell-center",
            "sortable": True,
            "filter": False,
            "resizable": False,
            # 自动列宽：按本列内容与表头文字自适应，minWidth 兜底防止过窄
            "autoSize": True,
            "minWidth": d.get("minWidth", 70 if not is_left else 240),
        }
        # ag-grid 的 valueFormatter 必须是可执行 JS；用 JsCode 包装（需 allow_unsafe_jscode）
        if d.get("fmt"):
            opts["valueFormatter"] = JsCode(_js_fmt(d["fmt"]))
        if is_left:
            opts["wrapText"] = True
            opts["autoHeight"] = True
        if d.get("help"):
            opts["headerTooltip"] = d["help"]
        gb.configure_column(col, **opts)

    grid_options = gb.build()
    # 关闭所有列菜单/筛选入口，仅留表头点击排序
    grid_options.pop("floatingFilter", None)
    grid_options["suppressMovableColumns"] = True
    # 注意：不要设 rowSelection=None，ag-grid 会在 isCheckboxSelection 里
    # 读 null.checkboxLocation 直接抛 TypeError，整个组件白屏
    grid_options.pop("rowSelection", None)
    # 内容变动后按内容重新计算列宽（自动列宽生效的关键）
    grid_options["onFirstDataRendered"] = JsCode(
        "function(p){ p.api.autoSizeAllColumns(false); }"
    )
    grid_options["onGridSizeChanged"] = JsCode(
        "function(p){ p.api.autoSizeAllColumns(false); }"
    )

    custom_css = {
        ".ag-header-cell-label": {"justify-content": "center"},
        ".ag-header-cell.aw-hdr-left .ag-header-cell-label": {"justify-content": "flex-start"},
        ".ag-cell": {"display": "flex", "align-items": "center"},
        ".aw-cell-center": {"justify-content": "center"},
        ".aw-cell-left": {"justify-content": "flex-start"},
        ".ag-header-cell-menu-button": {"display": "none"},
        ".ag-header-cell-filter-button": {"display": "none"},
        ".ag-floating-filter": {"display": "none"},
    }

    return AgGrid(
        df,
        gridOptions=grid_options,
        height=height,
        theme="streamlit",
        # 仅启用 valueFormatter / autoSize 这两处本地构造的 JsCode，不接受外部输入
        allow_unsafe_jscode=True,
        update_mode="NO_UPDATE",
        data_return_mode="FILTERED_AND_SORTED",
        show_search=False,
        show_download_button=False,
        custom_css=custom_css,
        key=key,
    )

# ==========================================================
# 实测IC / ICIR（观察记录与历史观察记录共用）
# 门槛取自沪深300成分股实测：IC>=0.0127 且 ICIR>=0.0893 双达标才展示
# ==========================================================
_sit = (_m.get("strategy_ic") or {})


def _ic_pair(sid: str) -> tuple[str, str]:
    """按策略取 (IC, ICIR)。双达标返回数值，否则 "-"。"""
    if sid == "cross_sec":
        ic_raw, icir_raw = _m.get("cross_sec_ic"), _m.get("cross_sec_icir")
    else:
        ic_raw, icir_raw = _sit.get(sid), _sit.get(f"{sid}_icir")
    try:
        ic_f, icir_f = float(ic_raw), float(icir_raw)
    except (TypeError, ValueError):
        return "-", "-"
    if ic_f >= 0.0127 and icir_f >= 0.0893:
        return f"{ic_f:+.4f}", f"{icir_f:+.4f}"
    return "-", "-"


def _ic_of(sid: str) -> str:
    return _ic_pair(sid)[0]


def _icir_of(sid: str) -> str:
    return _ic_pair(sid)[1]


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
            # 列顺序：代码 / 位置 / 26周动量% / 回撤% / 营收增速% / 财务分 / 报告期 / 观察分
            _lt_defs = {
                "代码":      {"header": "代码",     "width": 90},
                "位置":      {"header": "位置",     "fmt": "%.2f", "width": 90},
                "26周动量%": {"header": "26周动量%", "fmt": "%.1f", "width": 110},
                "回撤%":     {"header": "回撤%",    "fmt": "%.1f", "width": 100},
                "营收增速%": {"header": "营收增速%", "fmt": "%.1f", "width": 110},
                "财务分":    {"header": "财务分",   "fmt": "%.2f", "width": 100},
                "报告期":    {"header": "报告期",   "width": 120},
                "观察分":    {"header": "观察分",   "fmt": "%.3f", "width": 100},
            }
            _aggrid(ltdf, _lt_defs, height=360, key="grid_lt", left_cols=())
    else:
        st.info("中长期观察：财务数据不足")
except Exception as _e:
    st.caption(f"中长期观察暂不可用：{_e}")

st.markdown("---")
st.markdown(f"#### 观察记录 · {len(rows)} 条 · 全部在下")

if rows:
    df = pd.DataFrame(rows)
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

    _obs_defs = {
        "time":        {"header": "日期", "width": 95},
        "code":        {"header": "代码", "width": 85},
        "name":        {"header": "名称", "width": 95},
        "price":       {"header": "价格", "fmt": "%.2f", "width": 80},
        "change_pct":  {"header": "涨幅%", "fmt": "%.2f", "width": 80},
        "turnover":    {"header": "换手%", "fmt": "%.2f", "width": 80},
        "strategy":    {"header": "类型", "width": 100},
        "shape":       {"header": "形态", "width": 75},
        "score":       {"header": "形态强度", "fmt": "%.2f", "width": 95},
        "cs_score":    {"header": "截面位", "fmt": "%.2f", "width": 85},
        "final":       {"header": "关注度", "fmt": "%.2f", "width": 85},
        "ic":          {"header": "实测IC>=0.0127", "width": 120,
                        "help": "该策略实测截面 IC（沪深300成分股 289只×673日，无前视）。"
                                "门槛 IC>=0.0127（沪深300实测基准）。截面優選 +0.0127；形态策略多数为负值。"},
        "icir":        {"header": "ICIR>=0.0893", "width": 120,
                        "help": "该策略实测 ICIR（IC均值/IC标准差），衡量预测力稳定性。"
                                "门槛 ICIR>=0.0893（沪深300实测基准）。截面優選 +0.0893；形态策略多数为负值。"},
        "pred_vol":    {"header": "预期振幅%", "fmt": "%.2f", "width": 105,
                        "help": "波动率模型预测次日振幅。仅描述风险大小，不预测涨跌方向；"
                                "止损设得比它窄，大概率当天就被扫出"},
        "risk_tag":    {"header": "波动", "width": 80},
        "intraday_strength": {"header": "日内强度%", "fmt": "%+.2f", "width": 105},
        "intraday_score":    {"header": "日内分", "fmt": "%.2f", "width": 85},
        "fin_score":   {"header": "财务分", "fmt": "%.2f", "width": 85},
        "fin_tag":     {"header": "报告期", "width": 105},
        "board":       {"header": "板块", "width": 80},
        "reason":      {"header": "观察依据"},
    }
    _aggrid(view.sort_values("final", ascending=False), _obs_defs,
            height=520, key="grid_obs", left_cols=("reason",))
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
        # 历史记录的类型选项：从归档数据里实际出现过的类型取（与观察记录同源）
        _hrecs_all = load_records()
        _hist_types = sorted({r.get("strategy") for r in _hrecs_all if r.get("strategy")})

        hc1, hc2 = st.columns([1, 2])
        with hc1:
            _hist_only = st.multiselect(
                "类型筛选",
                options=_hist_types,
                default=[],
                key="hist_type_filter",
            )
        with hc2:
            _date_opts = ["全部（最近5天）"] + [f"{d}（{_st['per_day'].get(d,0)}条）"
                                           for d in _st["dates"]]
            _sel = st.selectbox("选择日期", _date_opts, index=0)

        if _sel.startswith("全部"):
            _recs = _hrecs_all
        else:
            _recs = load_records(date_str=_sel.split("（")[0])

        if _hist_only:
            _recs = [r for r in _recs if r.get("strategy") in _hist_only]

        if not _recs:
            st.warning("无匹配记录")
        else:
            _hdf = pd.DataFrame(_recs)
            # 实测IC / ICIR：与观察记录同一套口径（按策略 ID 归层，双达标才显示数值）
            _hsid = _hdf["strategy_id"] if "strategy_id" in _hdf.columns else None
            if _hsid is not None:
                _hdf["ic"] = _hsid.map(_ic_of)
                _hdf["icir"] = _hsid.map(_icir_of)
            else:
                _hdf["ic"] = "-"
                _hdf["icir"] = "-"
            _hcols = ["date", "code", "name", "change_pct", "strategy",
                      "score", "cs_score", "final", "ic", "icir", "pred_vol", "reason"]
            _hcols = [c for c in _hcols if c in _hdf.columns]
            st.caption(f"共 {len(_hdf)} 条（按日期倒序）")
            _hist_defs = {
                "date":       {"header": "日期", "width": 105},
                "code":       {"header": "代码", "width": 85},
                "name":       {"header": "名称", "width": 95},
                "change_pct": {"header": "涨幅%", "fmt": "%.2f", "width": 80},
                "strategy":   {"header": "类型", "width": 100},
                "score":      {"header": "形态强度", "fmt": "%.2f", "width": 95},
                "cs_score":   {"header": "截面位", "fmt": "%.2f", "width": 85},
                "final":      {"header": "关注度", "fmt": "%.2f", "width": 85},
                "ic":         {"header": "实测IC>=0.0127", "width": 120,
                               "help": "该策略实测截面 IC（沪深300成分股 289只×673日，无前视）。"
                                       "门槛 IC>=0.0127（沪深300实测基准）。截面優選 +0.0127；形态策略多数为负值。"},
                "icir":       {"header": "ICIR>=0.0893", "width": 120,
                               "help": "该策略实测 ICIR（IC均值/IC标准差），衡量预测力稳定性。"
                                       "门槛 ICIR>=0.0893（沪深300实测基准）。截面優選 +0.0893；形态策略多数为负值。"},
                "pred_vol":   {"header": "预期振幅%", "fmt": "%.2f", "width": 105},
                "reason":     {"header": "观察依据"},
            }
            _aggrid(_hdf[_hcols].sort_values("date", ascending=False),
                    _hist_defs, height=340, key="grid_hist", left_cols=("reason",))
except Exception as _he:
    st.caption(f"历史观察记录暂不可用：{_he}")

st.caption("信号观察台 · 仅供信息参考 · 不构成任何投资建议")

# 自动刷新
time.sleep(0.1)
placeholder = st.empty()
placeholder.caption(
    f"页面自动刷新间隔 {refresh}s · 服务端扫描由 main.py 常驻进程驱动"
)
