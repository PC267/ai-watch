"""AI 盯盘 · WEB 工作台（桌面宽屏 + 移动窄屏双套 UI）

启动：
  streamlit run web/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
"""
from __future__ import annotations

import html as _html
import json
import math
import os
import sys
from datetime import datetime
from functools import lru_cache

import pandas as pd
import streamlit as st
from st_aggrid import AgGrid, GridOptionsBuilder, JsCode

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
LATEST = os.path.join(BASE, "results", "latest.json")

LANG_HANS = "zh-Hans"
LANG_HANT = "zh-Hant"
_VIEW_MODE_LABELS = {"auto": "自动适配", "desktop": "桌面宽表", "mobile": "手机卡片"}
_MOBILE_SORT_LABELS = {
    "final_desc": "关注度降序",
    "chg_desc": "涨幅降序",
    "score_desc": "形态强度降序",
    "vol_asc": "预期振幅升序",
}


@lru_cache(maxsize=4)
def _get_opencc(lang: str):
    try:
        from opencc import OpenCC
        return OpenCC("s2tw" if lang == LANG_HANT else "t2s")
    except Exception:
        return None


@lru_cache(maxsize=4096)
def _convert_str(text: str, lang: str) -> str:
    if not text:
        return ""
    cc = _get_opencc(lang)
    if cc is None:
        return text
    try:
        return cc.convert(text)
    except Exception:
        return text


def _cur_lang() -> str:
    lang = st.session_state.get("aw_lang", LANG_HANS)
    return LANG_HANT if lang == LANG_HANT else LANG_HANS


def _t(val: object, lang: str | None = None) -> str:
    if val is None:
        return ""
    s = str(val)
    if not s:
        return ""
    return _convert_str(s, lang or _cur_lang())


def _init_lang() -> str:
    if "aw_lang" not in st.session_state:
        qp = ""
        try:
            qp = str(st.query_params.get("lang", "") or "").strip().lower()
        except Exception:
            qp = ""
        st.session_state["aw_lang"] = (
            LANG_HANT if qp in ("zh-hant", "hant", "tc", "tw", "hk", "trad", "繁") else LANG_HANS
        )
    lang = _cur_lang()
    if st.session_state.get("aw_lang_ctrl") not in (LANG_HANS, LANG_HANT):
        st.session_state["aw_lang_ctrl"] = lang
    return lang


def _on_lang_ctrl_change() -> None:
    picked = st.session_state.get("aw_lang_ctrl")
    if picked in (LANG_HANS, LANG_HANT):
        st.session_state["aw_lang"] = picked
    else:
        st.session_state["aw_lang_ctrl"] = _cur_lang()


def _on_view_mode_change(ctrl_key: str) -> None:
    picked = st.session_state.get(ctrl_key)
    if picked in _VIEW_MODE_LABELS:
        st.session_state["aw_view_mode"] = picked
    else:
        st.session_state[ctrl_key] = st.session_state.get("aw_view_mode", "auto")


st.set_page_config(
    page_title=_t("大牛 · 信号观察台"),
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
_init_lang()

# ==========================================================
# 样式（暖杏双端主题：桌面 >=769px 宽屏 / 移动 <=768px 窄屏）
# 所有主/次文字对比度 >= 4.5:1（WCAG AA），UI 图形 >= 3:1
# ==========================================================
CSS = """<style>
  :root {
    --aw-bg: #fdf8f2;
    --aw-surface: #fffdf9;
    --aw-surface-alt: #f9f0e4;
    --aw-border: #e6d2b8;
    --aw-border-strong: #d4b692;
    --aw-text: #3b2617;
    --aw-text-sub: #6b4f39;
    --aw-text-muted: #75573e;
    --aw-accent: #9a3412;
    --aw-accent-mid: #b45309;
    --aw-bar-fill: #c2590a;
    --aw-bar-track: #ead9c5;
    --aw-up-text: #b91c1c;
    --aw-up-bg: #fef2f2;
    --aw-up-bd: #fecaca;
    --aw-dn-text: #15803d;
    --aw-dn-bg: #f0fdf4;
    --aw-dn-bd: #bbf7d0;
  }

  .stApp { background: var(--aw-bg); color: var(--aw-text); }
  section[data-testid="stSidebar"] { background: #f7eee2; }

  /* 隐藏 Streamlit 顶栏与标题旁 16px 锚点图标 */
  header[data-testid="stHeader"],
  div[data-testid="stToolbar"],
  div[data-testid="stDecoration"],
  #MainMenu, footer, .stApp > header,
  [data-testid="stHeaderActionElements"] { display: none !important; }

  section.main > div.block-container,
  div.block-container {
    padding: 0.75rem 1.25rem 1.25rem !important;
    max-width: 100% !important;
  }
  .stAppViewContainer { padding-top: 0 !important; }
  .stAppViewBlockContainer { padding-top: 0.75rem !important; }

  /* ===== 顶部标题与状态条 ===== */
  .aw-topbar {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 10px 16px;
    padding: 12px 16px; margin-bottom: 8px;
    background: linear-gradient(95deg, #fff8ee 0%, #fcf1e3 100%);
    border: 1px solid var(--aw-border); border-radius: 12px;
    box-shadow: 0 1px 4px rgba(130, 80, 30, .05);
  }
  .aw-brand { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
  .aw-title-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .aw-title {
    font-size: 20px; font-weight: 800; color: var(--aw-accent);
    letter-spacing: .3px; line-height: 1.25;
  }
  .aw-sub { color: var(--aw-text-sub); font-size: 13px; line-height: 1.4; }
  .aw-status-group {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    justify-content: flex-end;
  }
  .aw-badge {
    display: inline-flex; align-items: center; gap: 5px;
    background: #fdf0dd; border: 1px solid var(--aw-border-strong);
    color: var(--aw-accent); border-radius: 999px;
    padding: 3px 10px; font-size: 12.5px; font-weight: 600;
    white-space: nowrap; line-height: 1.35;
  }
  .aw-badge-live {
    background: var(--aw-dn-bg); border-color: var(--aw-dn-bd);
    color: var(--aw-dn-text);
  }
  .aw-badge-snap {
    background: #fef3c7; border-color: #f59e0b;
    color: #92400e;
  }
  .aw-badge-neutral {
    background: var(--aw-surface); border-color: var(--aw-border);
    color: var(--aw-text-sub);
  }

  /* ===== 工具条（视图模式 + 自动刷新 + 退出） ===== */
  .st-key-aw_ctrl_bar {
    margin-bottom: 6px !important;
  }
  .st-key-aw_ctrl_bar [data-testid="stBaseButton-secondary"],
  .st-key-aw_ctrl_bar button {
    min-height: 38px !important;
  }

  /* ===== 紧凑响应式 KPI 栅格 ===== */
  .aw-kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin: 4px 0 8px;
  }
  .aw-kpi-card {
    background: var(--aw-surface);
    border: 1px solid var(--aw-border);
    border-radius: 10px;
    padding: 10px 14px;
    min-width: 0;
    box-shadow: 0 1px 2px rgba(130, 80, 30, .04);
  }
  .aw-kpi-card.aw-kpi-regime {
    background: linear-gradient(120deg, #fffaf2 0%, #fdf1e0 100%);
    border-color: var(--aw-border-strong);
  }
  .aw-kpi-label {
    font-size: 12.5px; font-weight: 600; color: var(--aw-text-sub);
    line-height: 1.3; margin-bottom: 4px;
  }
  .aw-kpi-val {
    font-size: 24px; font-weight: 800; color: #7c2d12;
    font-variant-numeric: tabular-nums; line-height: 1.2;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .aw-kpi-sub {
    font-size: 12.5px; color: var(--aw-text-muted); margin-top: 3px;
    line-height: 1.35;
  }

  /* ===== 漏斗与扫描元信息条 ===== */
  .aw-funnel-bar {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 6px 14px;
    background: var(--aw-surface); border: 1px solid var(--aw-border);
    border-radius: 10px; padding: 8px 14px; margin-bottom: 10px;
    font-size: 13px; color: var(--aw-text-sub); line-height: 1.45;
  }
  .aw-funnel-steps { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; }
  .aw-funnel-bar b { color: #7c2d12; font-variant-numeric: tabular-nums; }
  .aw-funnel-bar .aw-hit { color: var(--aw-dn-text); font-weight: 700; }
  .aw-funnel-meta { font-size: 12.5px; color: var(--aw-text-muted); }

  /* ===== 涨跌幅高对比胶囊 ===== */
  .aw-chg {
    display: inline-flex; align-items: center; justify-content: center;
    padding: 2px 8px; border-radius: 6px; font-weight: 700;
    font-size: 13px; font-variant-numeric: tabular-nums;
    white-space: nowrap; line-height: 1.35;
  }
  .aw-chg-up { background: var(--aw-up-bg); color: var(--aw-up-text); border: 1px solid var(--aw-up-bd); }
  .aw-chg-dn { background: var(--aw-dn-bg); color: var(--aw-dn-text); border: 1px solid var(--aw-dn-bd); }
  .aw-chg-flat { background: #f5efe6; color: #5c4330; border: 1px solid var(--aw-border); }

  /* ===== 通用卡片与高亮标的卡（深赤陶琥珀渐变 + 纯白字 >=5.0:1） ===== */
  .aw-card {
    background: var(--aw-surface); border: 1px solid var(--aw-border);
    border-radius: 12px; padding: 12px 14px; margin-bottom: 10px;
    box-shadow: 0 1px 3px rgba(130, 80, 30, .05);
  }
  .aw-hero-card {
    background: linear-gradient(115deg, #9a3412 0%, #b45309 60%, #7c2d12 100%);
    border: 1px solid #7c2d12; border-radius: 12px;
    padding: 14px 16px; margin-bottom: 12px; color: #ffffff;
    box-shadow: 0 6px 20px rgba(154, 52, 18, .22);
  }
  .aw-hero-top {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 8px; margin-bottom: 8px;
  }
  .aw-hero-name {
    font-size: 20px; font-weight: 800; color: #ffffff;
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .aw-hero-code {
    background: rgba(255, 255, 255, .18); border: 1px solid rgba(255, 255, 255, .4);
    color: #ffffff; border-radius: 6px; padding: 1px 8px;
    font-size: 13px; font-weight: 700; font-family: ui-monospace, Menlo, monospace;
  }
  .aw-hero-price-box {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .aw-hero-price {
    font-size: 20px; font-weight: 800; color: #ffffff;
    font-variant-numeric: tabular-nums;
  }
  .aw-hero-meta {
    font-size: 13px; color: rgba(255, 255, 255, .94);
    line-height: 1.55; margin-top: 4px;
  }
  .aw-hero-reason {
    margin-top: 8px; padding-top: 8px;
    border-top: 1px solid rgba(255, 255, 255, .24);
    font-size: 13px; color: #ffffff; line-height: 1.5;
  }

  /* ===== 标的拆解明细网格 ===== */
  .aw-detail-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px; margin-bottom: 10px;
  }
  .aw-detail-item {
    background: var(--aw-surface); border: 1px solid var(--aw-border);
    border-radius: 10px; padding: 9px 11px; min-width: 0;
  }
  .aw-detail-k { font-size: 12.5px; color: var(--aw-text-sub); font-weight: 600; }
  .aw-detail-v {
    font-size: 18px; font-weight: 800; color: #7c2d12;
    font-variant-numeric: tabular-nums; margin-top: 2px; line-height: 1.25;
  }
  .aw-detail-sub { font-size: 12px; color: var(--aw-text-muted); margin-top: 2px; line-height: 1.35; }

  .aw-risk-box {
    background: #fef7eb; border: 1px solid #e6c697; border-left: 4px solid var(--aw-accent-mid);
    border-radius: 8px; padding: 10px 12px; margin-bottom: 10px;
    font-size: 13px; color: #4a2f18; line-height: 1.55;
  }
  .aw-risk-box b { color: var(--aw-accent); }

  /* ===== 六维因子拆解 ===== */
  .aw-factor-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  .aw-factor {
    background: var(--aw-surface); border: 1px solid var(--aw-border);
    border-radius: 10px; padding: 9px 11px; min-width: 0;
  }
  .aw-factor-head {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 13px; margin-bottom: 5px;
  }
  .aw-factor-k { color: var(--aw-accent); font-weight: 700; }
  .aw-factor-v { color: #7c2d12; font-weight: 700; font-variant-numeric: tabular-nums; }
  .aw-bar-track {
    width: 100%; height: 8px; background: var(--aw-bar-track);
    border-radius: 999px; overflow: hidden; margin-bottom: 5px;
  }
  .aw-bar-fill {
    height: 100%; background: var(--aw-bar-fill); border-radius: 999px;
  }
  .aw-factor-tip {
    color: var(--aw-text-sub); font-size: 12.5px; line-height: 1.45;
  }

  /* ===== 财务因子条 ===== */
  .aw-fin-grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 6px; margin-top: 8px;
  }
  .aw-fin-chip {
    background: var(--aw-surface-alt); border: 1px solid var(--aw-border);
    border-radius: 8px; padding: 6px 8px; font-size: 12.5px;
  }
  .aw-fin-chip .fk { color: var(--aw-text-sub); display: block; }
  .aw-fin-chip .fv { color: #7c2d12; font-weight: 700; font-variant-numeric: tabular-nums; }

  /* ===== 策略卡片栅格 ===== */
  .aw-strat-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px; margin: 6px 0 10px;
  }
  .aw-strat-card {
    background: var(--aw-surface); border: 1px solid var(--aw-border);
    border-radius: 12px; padding: 12px 14px; min-width: 0;
    box-shadow: 0 1px 3px rgba(130, 80, 30, .05);
  }
  .aw-strat-card.on {
    border-color: #9a3412;
    background: linear-gradient(120deg, #9a3412 0%, #b45309 75%, #7c2d12 100%);
    color: #ffffff;
    box-shadow: 0 4px 14px rgba(154, 52, 18, .22);
  }
  .aw-strat-head {
    display: flex; align-items: center; justify-content: space-between;
    gap: 6px; flex-wrap: wrap; margin-bottom: 5px;
  }
  .aw-strat-title {
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
    font-size: 15px; font-weight: 800; color: var(--aw-text);
  }
  .aw-strat-card.on .aw-strat-title { color: #ffffff; }
  .aw-strat-idx {
    display: inline-flex; align-items: center; justify-content: center;
    min-width: 22px; height: 22px; border-radius: 6px;
    background: #fef3c7; color: #92400e; font-size: 12px; font-weight: 800;
  }
  .aw-strat-card.on .aw-strat-idx {
    background: rgba(255, 255, 255, .2); color: #ffffff;
  }
  .aw-strat-tag {
    background: #fef3c7; border: 1px solid #f59e0b; color: #92400e;
    border-radius: 6px; padding: 1px 7px; font-size: 12px; font-weight: 700;
  }
  .aw-strat-card.on .aw-strat-tag {
    background: rgba(255, 255, 255, .2); border-color: rgba(255, 255, 255, .5); color: #ffffff;
  }
  .aw-strat-count {
    font-size: 13px; font-weight: 700; color: var(--aw-dn-text);
    white-space: nowrap;
  }
  .aw-strat-card.on .aw-strat-count { color: #ffffff; }
  .aw-strat-desc { font-size: 13px; color: var(--aw-text); margin-top: 3px; line-height: 1.45; }
  .aw-strat-rule { font-size: 12.5px; color: var(--aw-text-sub); margin-top: 4px; line-height: 1.45; }
  .aw-strat-card.on .aw-strat-desc,
  .aw-strat-card.on .aw-strat-rule { color: rgba(255, 255, 255, .94); }

  /* ===== 移动端 / 卡片视图：标的卡片列表 ===== */
  .aw-stock-list {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin: 6px 0 10px;
  }
  .aw-stock-card {
    background: var(--aw-surface); border: 1px solid var(--aw-border);
    border-radius: 12px; padding: 12px 13px; min-width: 0;
    box-shadow: 0 1px 3px rgba(130, 80, 30, .05);
  }
  .aw-sc-top {
    display: flex; align-items: flex-start; justify-content: space-between;
    gap: 8px; margin-bottom: 8px;
  }
  .aw-sc-id { min-width: 0; }
  .aw-sc-name-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .aw-sc-name { font-size: 16px; font-weight: 800; color: var(--aw-text); line-height: 1.25; }
  .aw-sc-code {
    font-size: 12.5px; color: var(--aw-text-sub);
    font-family: ui-monospace, Menlo, monospace; font-weight: 600;
  }
  .aw-sc-strat {
    display: inline-block; margin-top: 4px;
    background: #fef3c7; border: 1px solid #f59e0b; color: #92400e;
    border-radius: 6px; padding: 1px 7px; font-size: 12px; font-weight: 700;
  }
  .aw-sc-price-col {
    display: flex; flex-direction: column; align-items: flex-end; gap: 4px; flex-shrink: 0;
  }
  .aw-sc-price {
    font-size: 16px; font-weight: 800; color: var(--aw-text);
    font-variant-numeric: tabular-nums; line-height: 1.2;
  }
  .aw-sc-metrics {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 6px; padding: 8px 0;
    border-top: 1px solid #f2e4d3; border-bottom: 1px solid #f2e4d3;
    margin-bottom: 8px;
  }
  .aw-sc-m { min-width: 0; }
  .aw-sc-mk { font-size: 12px; color: var(--aw-text-sub); line-height: 1.25; }
  .aw-sc-mv {
    font-size: 14px; font-weight: 800; color: #7c2d12;
    font-variant-numeric: tabular-nums; line-height: 1.3; margin-top: 2px;
  }
  .aw-sc-tags {
    display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 7px;
  }
  .aw-sc-pill {
    background: var(--aw-surface-alt); border: 1px solid var(--aw-border);
    color: var(--aw-text-sub); border-radius: 6px;
    padding: 2px 7px; font-size: 12px; font-weight: 600; line-height: 1.35;
  }
  .aw-sc-reason {
    font-size: 13px; color: #4a3525; line-height: 1.5;
    word-break: break-word;
  }

  /* ===== 运行日志 ===== */
  .aw-log {
    background: #fbf3e8; border: 1px solid var(--aw-border); border-radius: 10px;
    padding: 10px 12px; font-family: ui-monospace, Menlo, monospace;
    font-size: 12.5px; color: #4a3525; max-height: 280px; overflow: auto;
    line-height: 1.65;
  }
  .aw-log-t { color: var(--aw-text-muted); margin-right: 6px; }

  /* ===== 页脚 ===== */
  .aw-footer {
    margin-top: 14px; padding-top: 10px; border-top: 1px solid var(--aw-border);
    font-size: 12.5px; color: var(--aw-text-muted); line-height: 1.55;
  }

  /* ===== Streamlit 原生控件暖色统一（消除默认鲜红 #ff4b4b） ===== */
  div[data-baseweb="select"] > div,
  div[data-baseweb="input"] > div,
  .stTextInput input, .stNumberInput input {
    background: var(--aw-surface) !important;
    color: var(--aw-text) !important;
    border-color: var(--aw-border-strong) !important;
    font-size: 14px !important;
  }
  div[data-baseweb="select"] span, div[data-baseweb="select"] div { color: var(--aw-text) !important; }
  div[data-baseweb="popover"] ul, div[data-baseweb="menu"] {
    background: var(--aw-surface) !important; color: var(--aw-text) !important;
  }
  div[data-baseweb="menu"] li:hover { background: #fdf0dd !important; }
  .stMultiSelect div[data-baseweb="tag"] {
    background: #fef3c7 !important; color: #92400e !important;
  }
  .stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #b45309 !important; border-color: #9a3412 !important;
  }
  .stSlider [data-testid="stSliderThumbValue"] { color: #9a3412 !important; font-weight: 700 !important; }
  /* Segmented control 暖色选中态 */
  [data-testid="stBaseButton-segmented_controlActive"],
  [data-testid="stSegmentedControl"] button[aria-pressed="true"] {
    background: #fef3c7 !important;
    color: #9a3412 !important;
    border-color: #b45309 !important;
    font-weight: 700 !important;
  }
  [data-testid="stBaseButton-segmented_controlActive"] p,
  [data-testid="stSegmentedControl"] button[aria-pressed="true"] p {
    color: #9a3412 !important;
  }
  /* Toggle 开关暖色激活态 */
  [data-testid="stToggle"] label > div:first-child:has(input:checked),
  [data-testid="stCheckbox"] label > div:first-child:has(input:checked) {
    background-color: #b45309 !important;
  }
  label, [data-testid="stWidgetLabel"] p {
    color: #5c3a21 !important; font-weight: 600 !important; font-size: 13.5px !important;
  }
  .stCaptionContainer p, .stCaptionContainer span {
    color: var(--aw-text-muted) !important; font-size: 13px !important;
  }
  h1, h2, h3, h4, h5, h6 { color: #7c2d12 !important; }
  hr { border-color: var(--aw-border); }
  details, .stAlert { background: #fbf4ea !important; color: var(--aw-text) !important; }
  code { background: #f6e3ce !important; color: #7c2d12 !important; }

  /* Tabs 暖色统一（Streamlit 1.68 使用 [role="tab"]） */
  [role="tab"] {
    min-height: 44px !important;
    padding: 8px 12px !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    color: var(--aw-text-sub) !important;
  }
  [role="tab"][aria-selected="true"],
  [role="tab"][aria-selected="true"] p {
    color: var(--aw-accent) !important;
  }
  [data-baseweb="tab-highlight"] {
    background-color: var(--aw-accent) !important;
  }

  /* ===== 双套 UI 自动响应式切换（默认自动模式） ===== */
  @media (max-width: 768px) {
    [class*="st-key-aw_desktop_"] { display: none !important; }

    section.main > div.block-container,
    div.block-container {
      padding: 0.45rem 0.7rem 1.2rem !important;
    }
    .stAppViewBlockContainer { padding-top: 0.45rem !important; }

    /* 手机顶栏紧凑 */
    .aw-topbar { padding: 9px 12px; gap: 5px; margin-bottom: 4px; }
    .aw-title { font-size: 17px; }
    .aw-sub { display: none; }
    .aw-status-group { justify-content: flex-start; gap: 6px; }
    .aw-badge { font-size: 12.5px; padding: 2px 8px; }

    /* 手机 2 列超紧凑 KPI（卡片 1-4 省去冗余副标题，第 5 卡保留实时上涨/闸门数据） */
    .aw-kpi-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px; margin: 2px 0 6px;
    }
    .aw-kpi-card { padding: 7px 10px; }
    .aw-kpi-card:not(.aw-kpi-regime) .aw-kpi-sub { display: none; }
    .aw-kpi-label { font-size: 12.5px; margin-bottom: 2px; }
    .aw-kpi-val { font-size: 20px; }
    .aw-kpi-sub { font-size: 12.5px; }
    .aw-kpi-card.aw-kpi-regime {
      grid-column: 1 / -1;
      display: flex; align-items: center; justify-content: space-between;
      flex-wrap: wrap; gap: 6px; padding: 8px 11px;
    }
    .aw-kpi-card.aw-kpi-regime .aw-kpi-label { margin-bottom: 0; }
    .aw-kpi-card.aw-kpi-regime .aw-kpi-val { font-size: 17px; }
    .aw-kpi-card.aw-kpi-regime .aw-kpi-sub { margin-top: 0; }

    /* 手机漏斗条精简紧凑 */
    .aw-funnel-bar { padding: 7px 10px; font-size: 12.5px; gap: 3px; margin-bottom: 6px; }
    .aw-funnel-meta { font-size: 12.5px; }

    /* 手机单列卡片（4 项核心指标同行展示，单卡更紧凑） */
    .aw-stock-list { grid-template-columns: minmax(0, 1fr); gap: 9px; }
    .aw-sc-metrics { grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 4px; padding: 7px 0; }
    .aw-sc-mk { font-size: 12px; }
    .aw-sc-mv { font-size: 13.5px; }
    .aw-detail-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .aw-factor-grid { grid-template-columns: minmax(0, 1fr); }
    .aw-strat-grid { grid-template-columns: minmax(0, 1fr); }
    .aw-fin-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }

    /* 手机 4 个 Tab 齐平不溢出 */
    [data-baseweb="tab-list"] { gap: 4px !important; }
    [role="tab"] {
      min-height: 44px !important;
      padding: 6px 6px !important;
      font-size: 13px !important;
    }

    /* 手机触控目标 >= 44px & 字号 >= 13px */
    .stButton button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stExpander"] summary,
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    .stTextInput input {
      min-height: 44px !important;
      font-size: 14px !important;
    }
    [data-testid="stSegmentedControl"] button {
      min-height: 40px !important;
      padding: 4px 9px !important;
      font-size: 13px !important;
    }
    [data-testid="stToggle"] {
      min-height: 40px !important;
      display: flex !important;
      align-items: center !important;
    }
    .aw-log { font-size: 13px; }
  }

  @media (min-width: 769px) {
    [class*="st-key-aw_mobile_"] { display: none !important; }
  }
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


# ==========================================================
# 数据与工具函数（仅做展示辅助，不改动策略/数据口径）
# ==========================================================
def _esc(val: object) -> str:
    return _html.escape(_t(val))


def _num(val: object, fmt: str = "{:.2f}", default: str = "-") -> str:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return fmt.format(f)
    except (TypeError, ValueError):
        return default


def _chg_pill(val: object) -> str:
    try:
        f = float(val)
        if math.isnan(f):
            return '<span class="aw-chg aw-chg-flat">-</span>'
    except (TypeError, ValueError):
        return '<span class="aw-chg aw-chg-flat">-</span>'
    if f > 0:
        cls = "aw-chg-up"
    elif f < 0:
        cls = "aw-chg-dn"
    else:
        cls = "aw-chg-flat"
    return f'<span class="aw-chg {cls}">{f:+.2f}%</span>'


def _freshness_badge(scan_time: str) -> str:
    """诚实反映数据新鲜度：15 分钟内标「近期更新」，否则标「快照」+ 时间。"""
    short_t = scan_time[5:16] if len(scan_time) >= 16 else (scan_time or "-")
    if scan_time:
        try:
            dt = datetime.strptime(scan_time[:19], "%Y-%m-%d %H:%M:%S")
            age = abs((datetime.now() - dt).total_seconds())
            if age <= 900:
                return f'<span class="aw-badge aw-badge-live">● {_esc("近期更新")} {_esc(short_t)}</span>'
        except Exception:
            pass
    return f'<span class="aw-badge aw-badge-snap">● {_esc("快照")} {_esc(short_t)}</span>'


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


def _sync_state(src: str, dst: str) -> None:
    st.session_state[dst] = st.session_state[src]


# ==========================================================
# AgGrid 桌面宽表渲染（修复列宽读取、固定首列、零无故溢宽）
# ==========================================================
def _js_fmt(py_fmt: str) -> str:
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
    return (
        "function(p){var x={value:Number(p.value)};"
        "return (p.value===null||p.value===undefined||p.value===''||isNaN(x.value))?'-':"
        f"{core};}}"
    )


_CHG_STYLE_JS = JsCode(
    "function(p){"
    "var v=Number(p.value);"
    "if(p.value===null||p.value===undefined||p.value===''||isNaN(v))return {textAlign:'center'};"
    "if(v>0)return {textAlign:'center',color:'#b91c1c',fontWeight:'700'};"
    "if(v<0)return {textAlign:'center',color:'#15803d',fontWeight:'700'};"
    "return {textAlign:'center',color:'#5c4330'};"
    "}"
)


def _df_to_lang(df: pd.DataFrame, lang: str) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(lambda v: _t(v, lang) if isinstance(v, str) else v)
    return out


def _aggrid(
    df: pd.DataFrame,
    col_defs: dict,
    height: int = 440,
    key: str | None = None,
    left_cols: tuple[str, ...] = ("reason",),
    chg_cols: tuple[str, ...] = ("change_pct",),
):
    lang = _cur_lang()
    view_df = _df_to_lang(df, lang)
    gb = GridOptionsBuilder.from_dataframe(view_df)
    gb.configure_default_column(
        sortable=True,
        filter=False,
        resizable=True,
        editable=False,
        groupable=False,
    )

    for col in view_df.columns:
        d = col_defs.get(col, {})
        is_left = col in left_cols
        opts: dict = {
            "header_name": _t(d.get("header", col), lang),
            "headerClass": "aw-hdr-left" if is_left else "aw-hdr-center",
            "cellClass": "aw-cell-left" if is_left else "aw-cell-center",
            "sortable": True,
            "filter": False,
            "resizable": True,
        }
        if col in chg_cols:
            opts["cellStyle"] = _CHG_STYLE_JS
        else:
            opts["cellStyle"] = {"textAlign": "left" if is_left else "center"}

        if d.get("flex"):
            opts["flex"] = d["flex"]
            opts["minWidth"] = d.get("minWidth", 220 if is_left else 80)
        elif d.get("width"):
            opts["width"] = d["width"]
            opts["minWidth"] = d.get("minWidth", min(d["width"], 68))
        else:
            opts["minWidth"] = d.get("minWidth", 220 if is_left else 78)

        if d.get("pinned"):
            opts["pinned"] = d["pinned"]
        if d.get("fmt"):
            opts["valueFormatter"] = JsCode(_js_fmt(d["fmt"]))
        if is_left:
            opts["wrapText"] = True
            opts["autoHeight"] = True
        if d.get("help"):
            opts["headerTooltip"] = _t(d["help"], lang)
        gb.configure_column(col, **opts)

    grid_options = gb.build()
    grid_options.pop("floatingFilter", None)
    grid_options["suppressMovableColumns"] = True
    grid_options["headerHeight"] = 40
    grid_options["rowHeight"] = 38
    # 不要设 rowSelection=None，避免 ag-grid 在 isCheckboxSelection 抛 TypeError
    grid_options.pop("rowSelection", None)

    custom_css = {
        ".ag-root-wrapper": {
            "border": "1px solid #e6d2b8",
            "border-radius": "10px",
            "background-color": "#fffdf9",
        },
        ".ag-header": {
            "background-color": "#f7ead8",
            "border-bottom": "1px solid #e6d2b8",
        },
        ".ag-header-cell-text": {
            "color": "#5c3a21",
            "font-weight": "700",
            "font-size": "13px",
        },
        ".ag-header-cell-label": {"justify-content": "center"},
        ".ag-header-cell.aw-hdr-left .ag-header-cell-label": {"justify-content": "flex-start"},
        ".ag-row": {"background-color": "#fffdf9", "color": "#3b2617", "font-size": "13px"},
        ".ag-row-odd": {"background-color": "#fdf7ef"},
        ".ag-cell": {"display": "flex", "align-items": "center", "line-height": "1.45"},
        ".aw-cell-center": {"justify-content": "center"},
        ".aw-cell-left": {"justify-content": "flex-start", "padding-top": "6px", "padding-bottom": "6px"},
        ".ag-header-cell-menu-button": {"display": "none"},
        ".ag-header-cell-filter-button": {"display": "none"},
        ".ag-floating-filter": {"display": "none"},
    }

    return AgGrid(
        view_df,
        gridOptions=grid_options,
        height=height,
        theme="streamlit",
        allow_unsafe_jscode=True,
        update_mode="NO_UPDATE",
        data_return_mode="FILTERED_AND_SORTED",
        show_search=False,
        show_download_button=False,
        custom_css=custom_css,
        key=f"{key}_{lang}" if key else None,
    )


# ==========================================================
# 移动端 / 卡片列表 HTML 生成器
# ==========================================================
def _render_obs_cards(records: list[dict], page_key: str, page_size: int = 20) -> None:
    total = len(records)
    if total == 0:
        st.info(_t("当前筛选条件下无匹配标的"))
        return

    pages = max(1, math.ceil(total / page_size))
    cur_page = int(st.session_state.get(page_key, 1))
    cur_page = max(1, min(cur_page, pages))
    st.session_state[page_key] = cur_page

    start = (cur_page - 1) * page_size
    end = min(total, start + page_size)
    chunk = records[start:end]

    cards: list[str] = ['<div class="aw-stock-list">']
    for r in chunk:
        name = _esc(r.get("name", "-"))
        code = _esc(r.get("code", ""))
        strat = _esc(r.get("strategy", "-"))
        price = _num(r.get("price"), "{:.2f}")
        chg_html = _chg_pill(r.get("change_pct"))
        att = _num(r.get("final", r.get("score")), "{:.2f}")
        score = _num(r.get("score"), "{:.2f}")
        pvol = _num(r.get("pred_vol"), "{:.2f}%")
        turn = _num(r.get("turnover"), "{:.2f}%")
        reason = _esc(r.get("reason", ""))

        pills: list[str] = []
        if r.get("risk_tag"):
            pills.append(
                f'<span class="aw-sc-pill">{_esc(r.get("risk_icon", ""))} {_esc(r.get("risk_tag"))}</span>'
            )
        if r.get("intraday_tag"):
            istr = _num(r.get("intraday_strength"), "{:+.2f}%", "")
            pills.append(
                f'<span class="aw-sc-pill">{_esc(r.get("intraday_icon", ""))} '
                f'{_esc(r.get("intraday_tag"))} {istr}</span>'
            )
        if r.get("fin_score") is not None and not pd.isna(r.get("fin_score")):
            pills.append(f'<span class="aw-sc-pill">{_esc("财务")} {_num(r.get("fin_score"), "{:.2f}")}</span>')
        if r.get("board"):
            pills.append(f'<span class="aw-sc-pill">{_esc(r.get("board"))}</span>')
        if r.get("ic") and r.get("ic") != "-":
            pills.append(f'<span class="aw-sc-pill">IC {_esc(r.get("ic"))}</span>')

        pills_html = f'<div class="aw-sc-tags">{"".join(pills)}</div>' if pills else ""
        reason_html = f'<div class="aw-sc-reason">{reason}</div>' if reason else ""

        cards.append(
            '<div class="aw-stock-card">'
            '<div class="aw-sc-top">'
            '<div class="aw-sc-id">'
            f'<div class="aw-sc-name-row"><span class="aw-sc-name">{name}</span>'
            f'<span class="aw-sc-code">{code}</span></div>'
            f'<span class="aw-sc-strat">{strat}</span>'
            '</div>'
            '<div class="aw-sc-price-col">'
            f'<span class="aw-sc-price">{price}</span>{chg_html}'
            '</div></div>'
            '<div class="aw-sc-metrics">'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("关注度")}</div><div class="aw-sc-mv">{att}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("形态强度")}</div><div class="aw-sc-mv">{score}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("预期振幅")}</div><div class="aw-sc-mv">{pvol}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("换手率")}</div><div class="aw-sc-mv">{turn}</div></div>'
            '</div>'
            f'{pills_html}{reason_html}'
            '</div>'
        )
    cards.append("</div>")
    st.markdown("".join(cards), unsafe_allow_html=True)

    if pages > 1:
        st.caption(_t(f"当前第 {cur_page} / {pages} 页（展示第 {start + 1}–{end} 条，共 {total} 条）"))
        p1, p2 = st.columns(2)
        with p1:
            if st.button(_t("上一页"), key=f"{page_key}_prev", disabled=(cur_page <= 1), width="stretch"):
                st.session_state[page_key] = cur_page - 1
                st.rerun()
        with p2:
            if st.button(_t("下一页"), key=f"{page_key}_next", disabled=(cur_page >= pages), width="stretch"):
                st.session_state[page_key] = cur_page + 1
                st.rerun()


def _format_datetime(r: dict) -> str:
    """统一格式化日期时间，确保显示为 YYYY-MM-DD HH:MM:SS"""
    date_val = str(r.get("date", "")).strip()
    time_val = str(r.get("time", "")).strip()
    if not date_val and not time_val:
        return ""
    if time_val and time_val.startswith(date_val):
        return time_val
    if date_val and time_val:
        return f"{date_val} {time_val}"
    return date_val or time_val


def _render_hist_cards(records: list[dict], page_key: str, page_size: int = 20) -> None:
    total = len(records)
    if total == 0:
        st.info(_t("无匹配历史记录"))
        return

    pages = max(1, math.ceil(total / page_size))
    cur_page = max(1, min(int(st.session_state.get(page_key, 1)), pages))
    st.session_state[page_key] = cur_page

    start = (cur_page - 1) * page_size
    end = min(total, start + page_size)
    chunk = records[start:end]

    cards: list[str] = ['<div class="aw-stock-list">']
    for r in chunk:
        name = _esc(r.get("name", "-"))
        code = _esc(r.get("code", ""))
        _rd = str(r.get("date", "-"))
        _rt = str(r.get("time", "") or "")
        dt = _esc(_format_datetime(r) or _rd)
        strat = _esc(r.get("strategy", "-"))
        chg_html = _chg_pill(r.get("change_pct"))
        att = _num(r.get("final", r.get("score")), "{:.2f}")
        score = _num(r.get("score"), "{:.2f}")
        cs = _num(r.get("cs_score"), "{:.2f}")
        pvol = _num(r.get("pred_vol"), "{:.2f}%")
        reason = _esc(r.get("reason", ""))

        cards.append(
            '<div class="aw-stock-card">'
            '<div class="aw-sc-top">'
            '<div class="aw-sc-id">'
            f'<div class="aw-sc-name-row"><span class="aw-sc-name">{name}</span>'
            f'<span class="aw-sc-code">{code}</span></div>'
            f'<span class="aw-sc-strat">{strat}</span> '
            f'<span class="aw-sc-pill">{dt}</span>'
            '</div>'
            f'<div class="aw-sc-price-col">{chg_html}</div>'
            '</div>'
            '<div class="aw-sc-metrics">'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("关注度")}</div><div class="aw-sc-mv">{att}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("形态强度")}</div><div class="aw-sc-mv">{score}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("截面位")}</div><div class="aw-sc-mv">{cs}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("预期振幅")}</div><div class="aw-sc-mv">{pvol}</div></div>'
            '</div>'
            f'<div class="aw-sc-reason">{reason}</div>'
            '</div>'
        )
    cards.append("</div>")
    st.markdown("".join(cards), unsafe_allow_html=True)

    if pages > 1:
        st.caption(_t(f"历史记录第 {cur_page} / {pages} 页（第 {start + 1}–{end} 条，共 {total} 条）"))
        p1, p2 = st.columns(2)
        with p1:
            if st.button(_t("上一页"), key=f"{page_key}_prev", disabled=(cur_page <= 1), width="stretch"):
                st.session_state[page_key] = cur_page - 1
                st.rerun()
        with p2:
            if st.button(_t("下一页"), key=f"{page_key}_next", disabled=(cur_page >= pages), width="stretch"):
                st.session_state[page_key] = cur_page + 1
                st.rerun()


def _render_lt_cards(df_lt: pd.DataFrame) -> None:
    cards: list[str] = ['<div class="aw-stock-list">']
    for _, row in df_lt.iterrows():
        code = _esc(row.get("代码", "-"))
        period = _esc(row.get("报告期", "-"))
        lt_score = _num(row.get("观察分"), "{:.3f}")
        pos = _num(row.get("位置"), "{:.2f}")
        mom26 = _num(row.get("26周动量%"), "{:+.1f}%")
        dd = _num(row.get("回撤%"), "{:.1f}%")
        growth = _num(row.get("营收增速%"), "{:+.1f}%")
        fin = _num(row.get("财务分"), "{:.2f}")

        cards.append(
            '<div class="aw-stock-card">'
            '<div class="aw-sc-top">'
            '<div class="aw-sc-id">'
            f'<div class="aw-sc-name-row"><span class="aw-sc-name">{code}</span>'
            f'<span class="aw-sc-pill">{_esc("报告期")} {period}</span></div>'
            '</div>'
            '<div class="aw-sc-price-col">'
            f'<span class="aw-sc-strat">{_esc("观察分")} {lt_score}</span>'
            '</div></div>'
            '<div class="aw-sc-metrics">'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("位置")}</div><div class="aw-sc-mv">{pos}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("26周动量")}</div><div class="aw-sc-mv">{mom26}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("回撤")}</div><div class="aw-sc-mv">{dd}</div></div>'
            f'<div class="aw-sc-m"><div class="aw-sc-mk">{_esc("营收增速")}</div><div class="aw-sc-mv">{growth}</div></div>'
            '</div>'
            f'<div class="aw-sc-tags"><span class="aw-sc-pill">{_esc("财务分")} {fin}</span></div>'
            '</div>'
        )
    cards.append("</div>")
    st.markdown("".join(cards), unsafe_allow_html=True)


# ==========================================================
# 访问口令（登录门，未配置口令时不拦截）
# ==========================================================
from engine.web_auth import require_login  # noqa: E402

if not require_login(st, tr=_t):
    st.stop()


# ==========================================================
# 核心渲染函数（品牌顶栏置于最上方，紧接工具条与四分区内容）
# ==========================================================
if "aw_auto_refresh" not in st.session_state:
    st.session_state["aw_auto_refresh"] = True


def _render_dashboard(is_auto_refresh: bool, rendered_lang: str) -> None:
    data = load_latest(_mtime())
    _m = (data.get("metrics") or {}) if isinstance(data, dict) else {}

    # 1) 顶部品牌与状态条（置顶，无缩进多行 HTML，彻底消除 </div> 泄漏）
    rounds = (data.get("today") or {}).get("rounds", 0) if isinstance(data, dict) else 0
    scan_time = data.get("time", "") if isinstance(data, dict) else ""
    day_badge = (
        f'<span class="aw-badge aw-badge-neutral">{_esc("当天有效")}</span>'
        if st.session_state.get("aw_day_pass")
        else ""
    )
    status_badge = _freshness_badge(scan_time) if isinstance(data, dict) else f'<span class="aw-badge">{_esc("无数据")}</span>'
    st.markdown(
        '<div class="aw-topbar">'
        '<div class="aw-brand">'
        '<div class="aw-title-row">'
        f'<span class="aw-title">{_esc("大牛 · 信号观察台")}</span>'
        f'<span class="aw-badge">{_esc("观察")}</span>'
        '</div>'
        f'<div class="aw-sub">{_esc("实时行情 · 结构观察 · 六维拆解 · 波动度量 · 仅作信息参考，不构成交易建议")}</div>'
        '</div>'
        '<div class="aw-status-group">'
        f'{status_badge}'
        f'<span class="aw-badge">{_esc(f"第 {rounds} 轮")}</span>'
        f'{day_badge}'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 2) 紧凑工具条（视图切换 + 简/繁切换 + 自动刷新开关 + 手动刷新 + 退出登录）
    cur_lang = _cur_lang()
    if st.session_state.get("aw_view_mode") not in _VIEW_MODE_LABELS:
        st.session_state["aw_view_mode"] = "auto"
    view_ctrl_key = f"aw_view_mode_ctrl_{cur_lang}"
    if st.session_state.get(view_ctrl_key) != st.session_state["aw_view_mode"]:
        st.session_state[view_ctrl_key] = st.session_state["aw_view_mode"]

    with st.container(key="aw_ctrl_bar", horizontal=True, wrap=True,
                      horizontal_alignment="distribute", vertical_alignment="center"):
        st.segmented_control(
            _t("布局视图"),
            options=list(_VIEW_MODE_LABELS.keys()),
            format_func=lambda m: _t(_VIEW_MODE_LABELS[m]),
            key=view_ctrl_key,
            on_change=_on_view_mode_change,
            args=(view_ctrl_key,),
            label_visibility="collapsed",
        )
        mode = st.session_state.get("aw_view_mode", "auto")

        with st.container(horizontal=True, wrap=True, vertical_alignment="center", gap="small"):
            st.segmented_control(
                _t("简繁切换"),
                options=[LANG_HANS, LANG_HANT],
                format_func=lambda x: "简" if x == LANG_HANS else "繁",
                key="aw_lang_ctrl",
                on_change=_on_lang_ctrl_change,
                label_visibility="collapsed",
            )
            if _cur_lang() != rendered_lang:
                st.rerun(scope="app")
            want_auto = st.toggle(_t("自动刷新 15s"), key="aw_auto_refresh")
            if want_auto != is_auto_refresh:
                st.rerun(scope="app")
            if st.button(_t("立即刷新"), key="aw_refresh_now"):
                load_latest.clear()
                st.rerun(scope="app")
            if st.session_state.get("aw_authed"):
                if st.button(_t("退出登录"), key="aw_logout"):
                    try:
                        from engine.web_auth import clear_day_pass
                        clear_day_pass()
                    except Exception:
                        pass
                    st.session_state.pop("aw_authed", None)
                    st.session_state.pop("aw_day_pass", None)
                    st.rerun(scope="app")

    if data is None:
        st.warning(_t("暂无扫描结果。先运行：`python main.py --once`"))
        return

    today = data.get("today", {}) or {}
    reg = (data.get("stats") or {}).get("regime") or {}
    rg_name = {"bull": "牛市", "range": "震荡", "weak": "偏弱", "bear": "熊市"}.get(
        reg.get("regime"), "未知"
    )
    rg_action = {
        "bull": "可满仓",
        "range": "半仓观察",
        "weak": "半仓",
        "bear": "空仓观察",
    }.get(reg.get("regime"), "观望")
    up_pct = f"{float(reg.get('up_ratio', 0) or 0) * 100:.0f}%"
    gate = reg.get("gate", 1)

    # 紧凑响应式 KPI 栅格（桌面 5 列 / 手机 2×2 + 市场状态横条）
    st.markdown(
        '<div class="aw-kpi-grid">'
        '<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">{_esc("本轮观察")}</div>'
        f'<div class="aw-kpi-val">{int(data.get("count", 0) or 0):,}</div>'
        f'<div class="aw-kpi-sub">{_esc("本轮符合观察条件")}</div>'
        '</div>'
        '<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">{_esc("全市场")}</div>'
        f'<div class="aw-kpi-val">{int(data.get("universe", 0) or 0):,}</div>'
        f'<div class="aw-kpi-sub">{_esc("扫描覆盖标的")}</div>'
        '</div>'
        '<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">{_esc("漏斗候选")}</div>'
        f'<div class="aw-kpi-val">{int(data.get("funnel", 0) or 0):,}</div>'
        f'<div class="aw-kpi-sub">{_esc("基础条件过关")}</div>'
        '</div>'
        '<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">{_esc("今日观察")}</div>'
        f'<div class="aw-kpi-val">{int(today.get("signals", 0) or 0):,}</div>'
        f'<div class="aw-kpi-sub">{_esc("当日累计命中")}</div>'
        '</div>'
        '<div class="aw-kpi-card aw-kpi-regime">'
        f'<div class="aw-kpi-label">{_esc("市场")} · {_esc(rg_name)}</div>'
        f'<div class="aw-kpi-val">{_esc(rg_action)}</div>'
        f'<div class="aw-kpi-sub">{_esc("上涨")} {up_pct} · {_esc("闸门")} {_esc(gate)}</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 合并后的漏斗 + 扫描元信息条（去重原 caption + 漏斗 + 当日汇总）
    st.markdown(
        '<div class="aw-funnel-bar">'
        '<div class="aw-funnel-steps">'
        f'<b>{int(data.get("universe", 0) or 0):,}</b> {_esc("全市场")} → '
        f'<b>{int(data.get("funnel", 0) or 0):,}</b> {_esc("基础过关")} → '
        f'<b>{int(data.get("checked", 0) or 0):,}</b> {_esc("结构检查")} → '
        f'<span class="aw-hit">{int(data.get("count", 0) or 0):,}</span> {_esc("观察中")}'
        f'（{_esc("剔除")} <b>{int(today.get("deleted", 0) or 0):,}</b>）'
        '</div>'
        '<div class="aw-funnel-meta">'
        f'{_esc("累计处理")} <b>{int(today.get("processed", 0) or 0):,}</b> · '
        f'{_esc("源")} {_esc(data.get("source", "-"))} · '
        f'{_esc("耗时")} {_esc(data.get("elapsed", "-"))}s'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    rows: list[dict] = data.get("rows", []) or []
    st_stats: list[dict] = data.get("strategies", []) or []

    # 实测 IC / ICIR 口径（双达标才展示）
    _sit = _m.get("strategy_ic") or {}

    def _ic_pair(sid: str) -> tuple[str, str]:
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

    # ==========================================================
    # 四个顶层分区 Tabs（精简标签确保 360px 手机四栏全显无滚动箭头）
    # ==========================================================
    tab_obs, tab_detail, tab_lt, tab_hist = st.tabs([
        _t(f"观察 ({len(rows)})"),
        _t("拆解 & 策略"),
        _t("中长期"),
        _t("历史 & 日志"),
    ])

    show_desktop = mode in ("auto", "desktop")
    show_mobile = mode in ("auto", "mobile")
    d_key_prefix = "aw_desktop_" if mode == "auto" else "aw_force_d_"
    m_key_prefix = "aw_mobile_" if mode == "auto" else "aw_force_m_"

    # ----------------------------------------------------------
    # Tab 1: 观察记录（桌面宽表 + 手机卡片双套 UI）
    # ----------------------------------------------------------
    with tab_obs:
        if not rows:
            st.warning(_t("本轮无观察对象"))
        else:
            df = pd.DataFrame(rows)
            if "strategy_id" in df.columns:
                df["ic"] = df["strategy_id"].map(_ic_of)
                df["icir"] = df["strategy_id"].map(_icir_of)
            else:
                df["ic"] = "-"
                df["icir"] = "-"

            strat_opts = [s["name"] for s in st_stats if s.get("name")]

            # 同步双端筛选状态，切换屏幕尺寸不丢筛选条件
            for base_k, init_v in (("obs_only", []), ("obs_min", 0.0), ("obs_kw", "")):
                if f"d_{base_k}" not in st.session_state:
                    st.session_state[f"d_{base_k}"] = init_v
                if f"m_{base_k}" not in st.session_state:
                    st.session_state[f"m_{base_k}"] = init_v

            def _apply_obs_filters(base_df: pd.DataFrame, only_v, min_v, kw_v) -> pd.DataFrame:
                v = base_df.copy()
                if only_v:
                    v = v[v["strategy"].isin(only_v)]
                if min_v > 0:
                    fkey = "final" if "final" in v.columns else "score"
                    v = v[v[fkey].fillna(0) >= min_v]
                if kw_v and kw_v.strip():
                    k_norm = _t(kw_v.strip(), LANG_HANS).lower()
                    mask = (
                        v["code"].astype(str).str.lower().str.contains(k_norm, regex=False, na=False)
                        | v["name"].map(lambda x: k_norm in _t(x, LANG_HANS).lower())
                        | v["reason"].map(lambda x: k_norm in _t(x, LANG_HANS).lower())
                    )
                    v = v[mask]
                return v

            # ----- 桌面端：内联筛选条 + 精简/完整专业列 AgGrid -----
            if show_desktop:
                with st.container(key=f"{d_key_prefix}obs"):
                    fc1, fc2, fc3, fc4 = st.columns([1.25, 0.9, 1.35, 0.95], vertical_alignment="bottom")
                    with fc1:
                        d_only = st.multiselect(
                            _t("类型筛选"),
                            options=strat_opts,
                            format_func=_t,
                            key="d_obs_only",
                            placeholder=_t("全部类型（可多选）"),
                            on_change=_sync_state,
                            args=("d_obs_only", "m_obs_only"),
                        )
                    with fc2:
                        d_min = st.slider(
                            _t("最低关注度"),
                            0.0, 6.0, step=0.1,
                            key="d_obs_min",
                            on_change=_sync_state,
                            args=("d_obs_min", "m_obs_min"),
                        )
                    with fc3:
                        d_kw = st.text_input(
                            _t("搜索代码 / 名称 / 依据"),
                            key="d_obs_kw",
                            placeholder=_t("输入代码、简称或关键词"),
                            on_change=_sync_state,
                            args=("d_obs_kw", "m_obs_kw"),
                        )
                    with fc4:
                        show_all_cols = st.toggle(_t("全部专业列"), value=False, key="d_obs_all_cols")

                    d_view = _apply_obs_filters(df, d_only, d_min, d_kw)
                    sort_col = "final" if "final" in d_view.columns else "score"
                    d_view = d_view.sort_values(sort_col, ascending=False)

                    st.caption(_t(
                        f"数据时间 {scan_time or '-'} · 共 {len(d_view)} / {len(rows)} 条 · "
                        + ("已展开全部专业列（名称列已左固定，可横向滚动）"
                           if show_all_cols else "当前为默认 9 核心列（打开「全部专业列」可查看 IC / ICIR / 日内 / 财务）")
                    ))

                    compact_cols = [
                        "name", "code", "price", "change_pct", "final",
                        "pred_vol", "strategy", "score", "reason",
                    ]
                    full_cols = [
                        "name", "code", "price", "change_pct", "turnover",
                        "strategy", "shape", "score", "cs_score", "final",
                        "ic", "icir", "pred_vol", "risk_tag",
                        "intraday_strength", "intraday_score",
                        "fin_score", "fin_tag", "board", "reason",
                    ]
                    pick_cols = [c for c in (full_cols if show_all_cols else compact_cols) if c in d_view.columns]

                    obs_defs = {
                        "name":       {"header": "名称", "width": 94, "pinned": "left" if show_all_cols else None},
                        "code":       {"header": "代码", "width": 84},
                        "price":      {"header": "价格", "fmt": "%.2f", "width": 76},
                        "change_pct": {"header": "涨幅%", "fmt": "%+.2f", "width": 82},
                        "turnover":   {"header": "换手%", "fmt": "%.2f", "width": 78},
                        "strategy":   {"header": "类型", "width": 96},
                        "shape":      {"header": "形态", "width": 72},
                        "score":      {"header": "形态强度", "fmt": "%.2f", "width": 88},
                        "cs_score":   {"header": "截面位", "fmt": "%.2f", "width": 78},
                        "final":      {"header": "关注度", "fmt": "%.2f", "width": 80},
                        "ic":         {"header": "实测IC", "width": 88,
                                       "help": "策略实测截面 IC，双达标（IC>=0.0127 且 ICIR>=0.0893）才展示数值"},
                        "icir":       {"header": "ICIR", "width": 88,
                                       "help": "策略实测 ICIR（IC均值/标准差），门槛 >=0.0893"},
                        "pred_vol":   {"header": "预期振幅%", "fmt": "%.2f", "width": 96,
                                       "help": "波动率模型预测次日振幅，仅描述风险大小，不预测方向"},
                        "risk_tag":   {"header": "波动", "width": 78},
                        "intraday_strength": {"header": "日内强度%", "fmt": "%+.2f", "width": 96},
                        "intraday_score":    {"header": "日内分", "fmt": "%.2f", "width": 78},
                        "fin_score":  {"header": "财务分", "fmt": "%.2f", "width": 78},
                        "fin_tag":    {"header": "报告期", "width": 102},
                        "board":      {"header": "板块", "width": 78},
                        "reason":     {"header": "观察依据", "flex": 1, "minWidth": 260}
                                      if not show_all_cols else {"header": "观察依据", "width": 320},
                    }
                    _aggrid(
                        d_view[pick_cols],
                        obs_defs,
                        height=500,
                        key="grid_obs_full" if show_all_cols else "grid_obs_compact",
                        left_cols=("reason",),
                    )

            # ----- 移动端：折叠筛选条 + 零横滑分页标的卡片列表 -----
            if show_mobile:
                with st.container(key=f"{m_key_prefix}obs"):
                    m_pre_view = _apply_obs_filters(
                        df,
                        st.session_state["m_obs_only"],
                        st.session_state["m_obs_min"],
                        st.session_state["m_obs_kw"],
                    )
                    if st.session_state.get("m_obs_sort") not in _MOBILE_SORT_LABELS:
                        st.session_state["m_obs_sort"] = "final_desc"
                    with st.expander(_t(f"筛选与排序（匹配 {len(m_pre_view)} / {len(rows)} 条）"), expanded=False):
                        m_kw = st.text_input(
                            _t("搜索代码 / 名称 / 依据"),
                            key="m_obs_kw",
                            placeholder=_t("输入代码、简称或关键词"),
                            on_change=_sync_state,
                            args=("m_obs_kw", "d_obs_kw"),
                        )
                        m_only = st.multiselect(
                            _t("类型筛选"),
                            options=strat_opts,
                            format_func=_t,
                            key="m_obs_only",
                            placeholder=_t("全部类型（可多选）"),
                            on_change=_sync_state,
                            args=("m_obs_only", "d_obs_only"),
                        )
                        m_min = st.slider(
                            _t("最低关注度"),
                            0.0, 6.0, step=0.1,
                            key="m_obs_min",
                            on_change=_sync_state,
                            args=("m_obs_min", "d_obs_min"),
                        )
                        m_sort = st.selectbox(
                            _t("排序方式"),
                            options=list(_MOBILE_SORT_LABELS.keys()),
                            format_func=lambda k: _t(_MOBILE_SORT_LABELS[k]),
                            key="m_obs_sort",
                        )

                    m_view = _apply_obs_filters(df, m_only, m_min, m_kw)
                    sort_map = {
                        "final_desc": ("final" if "final" in m_view.columns else "score", False),
                        "chg_desc": ("change_pct", False),
                        "score_desc": ("score", False),
                        "vol_asc": ("pred_vol", True),
                    }
                    scol, sasc = sort_map.get(m_sort, ("final", False))
                    if scol in m_view.columns:
                        m_view = m_view.sort_values(scol, ascending=sasc, na_position="last")

                    _render_obs_cards(m_view.to_dict("records"), page_key="m_obs_page", page_size=20)

    # ----------------------------------------------------------
    # Tab 2: 标的拆解 & 策略（可切换任意标的 + 折叠 0 命中策略）
    # ----------------------------------------------------------
    with tab_detail:
        if rows:
            sorted_rows = sorted(
                rows,
                key=lambda x: float(x.get("final", x.get("score", 0)) or 0),
                reverse=True,
            )
            labels = [
                _t(
                    f"{r.get('name', '-')} ({r.get('code', '')}) · "
                    f"关注度 {_num(r.get('final', r.get('score')))} · {r.get('strategy', '-')}"
                )
                for r in sorted_rows
            ]
            sel_idx = st.selectbox(
                _t("选择观察标的"),
                options=list(range(len(sorted_rows))),
                format_func=lambda i: labels[i],
                index=0,
                key="aw_detail_target",
            )
            cur = sorted_rows[sel_idx]

            dl, dr = st.columns([1.05, 1], gap="medium")
            with dl:
                st.markdown(f"#### {_t('当前标的')}")
                st.markdown(
                    '<div class="aw-hero-card">'
                    '<div class="aw-hero-top">'
                    f'<div class="aw-hero-name">{_esc(cur.get("name", "-"))}'
                    f'<span class="aw-hero-code">{_esc(cur.get("code", ""))}</span></div>'
                    '<div class="aw-hero-price-box">'
                    f'<span class="aw-hero-price">{_num(cur.get("price"))}</span>'
                    f'{_chg_pill(cur.get("change_pct"))}'
                    '</div></div>'
                    f'<div class="aw-hero-meta">{_esc("类型")} {_esc(cur.get("strategy", "-"))} · '
                    f'{_esc("形态")} {_esc(cur.get("shape", "-"))} · {_esc("换手")} {_num(cur.get("turnover"), "{:.2f}%")}'
                    + (f' · {_esc("板块")} {_esc(cur.get("board"))}' if cur.get("board") else "")
                    + '</div>'
                    f'<div class="aw-hero-reason">{_esc(cur.get("reason", "-"))}</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

                detail_items = [
                    (_esc("形态强度"), _num(cur.get("score")), _esc("结构强度 0~5")),
                    (_esc("截面相对位"), _num(cur.get("cs_score", 0)), _esc("同池截面位置 0~5")),
                    (_esc("综合关注度"), _num(cur.get("final", cur.get("score"))), _esc("综合 0~6 · 仅供参考")),
                ]
                if cur.get("pred_vol") is not None:
                    detail_items.append((
                        _esc("次日预期振幅"),
                        _num(cur.get("pred_vol"), "{:.2f}%"),
                        f"{_esc(cur.get('risk_icon', ''))} {_esc(cur.get('risk_tag', '-'))} · {_esc('仅度量风险')}",
                    ))
                if cur.get("intraday_score") is not None:
                    detail_items.append((
                        _esc("日内强度"),
                        _num(cur.get("intraday_strength"), "{:+.2f}%"),
                        f"{_esc(cur.get('intraday_icon', ''))} {_esc(cur.get('intraday_tag', '-'))} · {_esc('分')} {_num(cur.get('intraday_score'))}",
                    ))
                if cur.get("fin_score") is not None:
                    detail_items.append((
                        _esc("财务综合分"),
                        _num(cur.get("fin_score")),
                        f"{_esc('报告期')} {_esc(cur.get('fin_tag', '-'))}",
                    ))
                elif cur.get("amount") is not None:
                    amt_yi = float(cur.get("amount") or 0) / 1e8
                    detail_items.append((
                        _esc("当日成交额"),
                        f"{amt_yi:.2f}{_esc('亿')}",
                        f"{_esc('换手率')} {_num(cur.get('turnover'), '{:.2f}%')}",
                    ))

                grid_html = ['<div class="aw-detail-grid">']
                for dk, dv, ds in detail_items:
                    grid_html.append(
                        '<div class="aw-detail-item">'
                        f'<div class="aw-detail-k">{dk}</div>'
                        f'<div class="aw-detail-v">{dv}</div>'
                        f'<div class="aw-detail-sub">{ds}</div>'
                        '</div>'
                    )
                grid_html.append("</div>")
                st.markdown("".join(grid_html), unsafe_allow_html=True)

                if cur.get("pred_vol") is not None:
                    pv = float(cur["pred_vol"])
                    hints = []
                    for sl in (3, 5, 8, 10):
                        lvl = "高" if pv >= sl else ("中" if pv >= sl * 0.6 else "低")
                        hints.append(_esc(f"-{sl}%：{lvl}"))
                    warn_txt = "偏高波动" if pv >= 5 else ("中等波动" if pv >= 3 else "低波动")
                    st.markdown(
                        '<div class="aw-risk-box">'
                        f'<b>{_esc(f"止损被扫风险（{warn_txt}）")}</b>：{_esc("预期日振幅")} <b>{pv:.2f}%</b>，'
                        f'{_esc("单日触及各档止损概率参考")} → {" · ".join(hints)}{_esc("（风险提示，不构成买卖建议）")}'
                        '</div>',
                        unsafe_allow_html=True,
                    )

            with dr:
                st.markdown(f"#### {_t('六维拆解（描述性）')}")
                fac = cur.get("fac_scores") or {}
                notes = cur.get("fac_notes") or {}
                cn = {
                    "capital": "资金", "daily": "日线", "cycle": "周期",
                    "theme": "题材", "pattern": "形态", "ma": "均线",
                }
                f_html = ['<div class="aw-factor-grid">']
                for k in ("capital", "daily", "cycle", "theme", "pattern", "ma"):
                    v = float(fac.get(k, 0) or 0)
                    pct = max(0, min(100, int(round(v / 5.0 * 100))))
                    tip = _esc(notes.get(k, "") or "暂无明显特征")
                    f_html.append(
                        '<div class="aw-factor">'
                        f'<div class="aw-factor-head"><span class="aw-factor-k">{_esc(cn[k])}</span>'
                        f'<span class="aw-factor-v">{v:.1f} / 5</span></div>'
                        f'<div class="aw-bar-track"><div class="aw-bar-fill" style="width:{pct}%"></div></div>'
                        f'<div class="aw-factor-tip">{tip}</div>'
                        '</div>'
                    )
                f_html.append("</div>")

                # 仅在截面因子确有数值时渲染，消除空壳卡片
                cs_vals = {
                    k: cur.get(f"cs_{k}", None)
                    for k in ("low_vol", "low_rsi", "near_ma60", "trend_ok", "shrink", "mid_mom")
                }
                if any(v is not None for v in cs_vals.values()):
                    cs_cn = {
                        "low_vol": "低波动", "low_rsi": "超买约束", "near_ma60": "回踩深度",
                        "trend_ok": "长趋势", "shrink": "缩量度", "mid_mom": "中期动量",
                    }
                    f_html.append(
                        '<div class="aw-card" style="margin-top:10px">'
                        f'<div style="color:#9a3412;font-size:13px;font-weight:700;margin-bottom:6px">'
                        f'{_esc("截面因子（同池百分位 · 实测IC")} {_esc(_m.get("cross_sec_ic", "+0.0495"))}）</div>'
                    )
                    for k, v in cs_vals.items():
                        if v is None:
                            continue
                        vf = float(v)
                        pct = max(0, min(100, int(round(vf / 5.0 * 100))))
                        f_html.append(
                            f'<div class="aw-factor-head" style="margin:4px 0 2px">'
                            f'<span style="color:#5c3a21;font-weight:600">{_esc(cs_cn[k])}</span>'
                            f'<span class="aw-factor-v">{vf:.1f}</span></div>'
                            f'<div class="aw-bar-track"><div class="aw-bar-fill" style="width:{pct}%"></div></div>'
                        )
                    f_html.append("</div>")

                # 若当前标的有财务明细，补充展示
                fin_factors = cur.get("fin_factors")
                if isinstance(fin_factors, dict) and fin_factors:
                    f_html.append(
                        '<div class="aw-card" style="margin-top:10px">'
                        f'<div style="color:#9a3412;font-size:13px;font-weight:700">'
                        f'{_esc("财务指标明细")}（{_esc(cur.get("fin_tag", "-"))}）</div>'
                        '<div class="aw-fin-grid">'
                    )
                    for fk, fv in fin_factors.items():
                        f_html.append(
                            f'<div class="aw-fin-chip"><span class="fk">{_esc(fk)}</span>'
                            f'<span class="fv">{_num(fv, "{:.1f}%")}</span></div>'
                        )
                    f_html.append("</div></div>")

                st.markdown("".join(f_html), unsafe_allow_html=True)
        else:
            st.info(_t("本轮无观察对象"))

        # 观察类型：本轮命中的突出展示，未命中的收纳进 expander（去除重复累计处理）
        st.markdown("---")
        active_strats = [s for s in st_stats if int(s.get("count", 0) or 0) > 0]
        idle_strats = [s for s in st_stats if int(s.get("count", 0) or 0) <= 0]

        st.markdown(f"#### {_t(f'本轮命中观察类型（{len(active_strats)} / {len(st_stats)}）')}")
        if active_strats:
            s_html = ['<div class="aw-strat-grid">']
            for s in active_strats:
                s_cnt = int(s.get("count", 0) or 0)
                s_html.append(
                    '<div class="aw-strat-card on">'
                    '<div class="aw-strat-head">'
                    '<div class="aw-strat-title">'
                    f'<span class="aw-strat-idx">{_esc(s.get("order", ""))}</span>'
                    f'<span>{_esc(s.get("name", "-"))}</span>'
                    f'<span class="aw-strat-tag">{_esc(s.get("tag", ""))}</span>'
                    '</div>'
                    f'<span class="aw-strat-count">{_esc(f"本轮符合 {s_cnt} 只")}</span>'
                    '</div>'
                    f'<div class="aw-strat-desc">{_esc(s.get("desc", ""))}</div>'
                    f'<div class="aw-strat-rule">{_esc(s.get("rule", ""))}</div>'
                    '</div>'
                )
            s_html.append("</div>")
            st.markdown("".join(s_html), unsafe_allow_html=True)
        else:
            st.info(_t("本轮暂无命中的观察类型"))

        if idle_strats:
            with st.expander(_t(f"其余 {len(idle_strats)} 个本轮未命中观察类型"), expanded=False):
                i_html = ['<div class="aw-strat-grid">']
                for s in idle_strats:
                    i_html.append(
                        '<div class="aw-strat-card">'
                        '<div class="aw-strat-head">'
                        '<div class="aw-strat-title">'
                        f'<span class="aw-strat-idx">{_esc(s.get("order", ""))}</span>'
                        f'<span>{_esc(s.get("name", "-"))}</span>'
                        f'<span class="aw-strat-tag">{_esc(s.get("tag", ""))}</span>'
                        '</div>'
                        f'<span class="aw-strat-count" style="color:#75573e">{_esc("本轮 0 只")}</span>'
                        '</div>'
                        f'<div class="aw-strat-desc">{_esc(s.get("desc", ""))}</div>'
                        f'<div class="aw-strat-rule">{_esc(s.get("rule", ""))}</div>'
                        '</div>'
                    )
                i_html.append("</div>")
                st.markdown("".join(i_html), unsafe_allow_html=True)

        # ---- 滚动 IC（近 N 个交易日的实测，来自归档 + 次日收益）----
        try:
            import json as _json
            _ric_path = os.path.join(BASE, "results", "rolling_ic.json")
            _ric = None
            if os.path.exists(_ric_path):
                with open(_ric_path, encoding="utf-8") as _f:
                    _ric = _json.load(_f)
            st.markdown(f"#### {_t('滚动实测 IC（近 20 个交易日）')}")
            if not _ric or _ric.get("error") or not _ric.get("ic"):
                st.caption(_t(
                    "滚动 IC 尚未生成：归档记录不足或行情未覆盖。"
                    "运行 python -m engine.rolling_ic 计算。"
                ))
            else:
                st.caption(_t(
                    f"样本窗口 {_ric.get('start')} ~ {_ric.get('end')}，"
                    f"有效 {_ric.get('n_days', 0)} 个交易日；"
                    f"口径为当日候选池内信号与次日（T+1 开盘买入、收盘卖出）收益的 Spearman 相关"
                ))
                # 策略全名（中文）映射，便于和静态 IC 表对上
                _strat_cn = {
                    "duck_head": "老鸭头", "shrink_pullback": "缩量回踩",
                    "oversold_reversal": "超跌反转", "ma_squeeze": "均线粘合",
                    "strong_trend": "强势趋势", "double_peak": "倍量过左峰",
                    "n_reversal": "N字反转", "box_break": "箱体突破",
                    "cross_sec": "截面优选",
                }
                # 静态回测 IC：cross_sec 单独字段，其余在 strategy_ic 里
                _static_ic = dict(_sit) if isinstance(_sit, dict) else {}
                _static_ic["cross_sec"] = _static_ic.get("cross_sec", _m.get("cross_sec_ic"))
                _static_icir = {
                    k.replace("_icir", ""): v
                    for k, v in _static_ic.items() if k.endswith("_icir")
                }
                _static_icir["cross_sec"] = _m.get("cross_sec_icir")
                _static_ic = {k: v for k, v in _static_ic.items() if not k.endswith("_icir")}

                def _fnum(v, fmt="{:+.4f}"):
                    try:
                        return fmt.format(float(v))
                    except (TypeError, ValueError):
                        return "-"

                _ric_rows = []
                for _sid, _v in sorted(
                    _ric["ic"].items(), key=lambda kv: -(kv[1].get("ic") or 0)
                ):
                    _ric_rows.append({
                        "策略": _strat_cn.get(_sid, _sid),
                        "滚动IC": _fnum(_v.get("ic")),
                        "静态IC": _fnum(_static_ic.get(_sid)),
                        "滚动ICIR": _fnum(_v.get("icir")),
                        "静态ICIR": _fnum(_static_icir.get(_sid)),
                        "胜率%": f"{_v.get('ic_win', 0):.0f}",
                        "天": _v.get("n_days", 0),
                        "命中": _v.get("hits", 0),
                    })

                # 列对齐：Streamlit 1.68 的 Styler 行级 CSS 不生效，
                # 用原生 column_config 的 alignment="center" 才可靠。
                _ric_df = pd.DataFrame(_ric_rows)
                _ric_cfg = {}
                for _c in _ric_df.columns:
                    if _c in ("天", "命中"):
                        _ric_cfg[_c] = st.column_config.NumberColumn(
                            _c, format="%d", alignment="center"
                        )
                    else:
                        _ric_cfg[_c] = st.column_config.TextColumn(
                            _c, alignment="center"
                        )
                st.dataframe(
                    _ric_df,
                    hide_index=True,
                    width="stretch",
                    height="auto",
                    column_config=_ric_cfg,
                    key="rolling_ic_table",
                )
                st.caption(_t(
                    f"生成于 {_ric.get('generated_at', '-')}；"
                    "IC 为正表示策略当日信号与次日收益正相关（越大越好），"
                    "ICIR = IC 均值 / 标准差；静态 IC 为长期回测值（.env），"
                    "滚动 IC 为近窗口实测值，两者背离说明策略可能已失效"
                ))
        except Exception as _re:
            st.caption(_t(f"滚动 IC 暂不可用：{_re}"))

    # ----------------------------------------------------------
    # Tab 3: 中长期观察（桌面表 + 手机卡片）
    # ----------------------------------------------------------
    with tab_lt:
        st.markdown(f"#### {_t('中长期观察（月线级 · 反向买弱 + 财务成长）')}")
        st.caption(_t(
            "实证：60 日持有，反向 Q2/Q3 均收益 +1.7% / 盈亏比 1.5（见 LT_FIN_TECH.md）。"
            "低位置 + 深回撤 + 高成长，仅供参考。"
        ))
        try:
            from engine.lt_observation import build_observation
            _lt = build_observation(20)
            if _lt:
                ltdf = pd.DataFrame(_lt)
                ltdf.columns = ["代码", "位置", "26周动量%", "回撤%", "营收增速%", "财务分", "报告期", "观察分"]
                ltdf["代码"] = ltdf["代码"].astype(str).str.zfill(6)

                if show_desktop:
                    with st.container(key=f"{d_key_prefix}lt"):
                        _lt_defs = {
                            "代码":      {"header": "代码", "width": 100},
                            "位置":      {"header": "位置", "fmt": "%.2f", "width": 95},
                            "26周动量%": {"header": "26周动量%", "fmt": "%+.1f", "width": 115},
                            "回撤%":     {"header": "回撤%", "fmt": "%.1f", "width": 105},
                            "营收增速%": {"header": "营收增速%", "fmt": "%+.1f", "width": 115},
                            "财务分":    {"header": "财务分", "fmt": "%.2f", "width": 95},
                            "报告期":    {"header": "报告期", "width": 120},
                            "观察分":    {"header": "观察分", "fmt": "%.3f", "flex": 1, "minWidth": 100},
                        }
                        _aggrid(ltdf, _lt_defs, height=400, key="grid_lt", left_cols=(), chg_cols=())

                if show_mobile:
                    with st.container(key=f"{m_key_prefix}lt"):
                        _render_lt_cards(ltdf)
            else:
                st.info(_t("中长期观察：当前环境财务或本地行情数据不足，暂未生成标的列表。"))
        except Exception as _e:
            st.info(_t(f"中长期观察暂不可用：{_e}"))

    # ----------------------------------------------------------
    # Tab 4: 历史观察记录（近 5 天，桌面表 + 手机卡片）& 运行日志
    # ----------------------------------------------------------
    with tab_hist:
        try:
            from engine.observe_archive import load_records, stats as arch_stats
            _st = arch_stats()
            _keep_days = _st["keep"]
            _arch_days = _st["days"]
            st.markdown(f"#### {_t(f'历史观察记录（保留最近 {_keep_days} 天 · 已归档 {_arch_days} 天）')}")

            if _st["days"] == 0:
                st.info(_t("暂无历史记录，扫描一次后自动归档到 logs/observe_YYYY-MM-DD.jsonl"))
            else:
                _hrecs_all = load_records()
                _hist_types = sorted({r.get("strategy") for r in _hrecs_all if r.get("strategy")})

                hc1, hc2 = st.columns([1.2, 1.4])
                with hc1:
                    _hist_only = st.multiselect(
                        _t("类型筛选"),
                        options=_hist_types,
                        format_func=_t,
                        default=[],
                        placeholder=_t("全部类型（可多选）"),
                        key="hist_type_filter",
                    )
                with hc2:
                    _date_keys = ["__ALL__"] + list(_st["dates"])
                    if st.session_state.get("hist_date_sel") not in _date_keys:
                        st.session_state["hist_date_sel"] = "__ALL__"
                    _sel = st.selectbox(
                        _t("选择日期"),
                        options=_date_keys,
                        format_func=lambda d: (
                            _t(f"全部（最近{_keep_days}天）")
                            if d == "__ALL__"
                            else _t(f"{d}（{_st['per_day'].get(d, 0)}条）")
                        ),
                        key="hist_date_sel",
                    )

                if _sel == "__ALL__":
                    _recs = _hrecs_all
                else:
                    _recs = load_records(date_str=_sel)

                if _hist_only:
                    _recs = [r for r in _recs if r.get("strategy") in _hist_only]

                if not _recs:
                    st.warning(_t("无匹配历史记录"))
                else:
                    _hdf = pd.DataFrame(_recs)
                    if "strategy_id" in _hdf.columns:
                        _hdf["ic"] = _hdf["strategy_id"].map(_ic_of)
                        _hdf["icir"] = _hdf["strategy_id"].map(_icir_of)
                    else:
                        _hdf["ic"] = "-"
                        _hdf["icir"] = "-"
                    # 日期列合并详细时间：归档记录 time 已含完整"YYYY-MM-DD HH:MM:SS"
                    if "date" in _hdf.columns or "time" in _hdf.columns:
                        _hdf["date"] = _hdf.apply(
                            lambda r: _format_datetime(r.to_dict()),
                            axis=1,
                        )
                    _hdf = _hdf.sort_values("date", ascending=False)

                    if show_desktop:
                        with st.container(key=f"{d_key_prefix}hist"):
                            h_all = st.toggle(_t("显示历史实测 IC / ICIR"), value=False, key="d_hist_all_cols")
                            st.caption(_t(f"共 {len(_hdf)} 条（按日期倒序）"))
                            h_base_cols = [
                                "date", "name", "code", "change_pct", "strategy",
                                "score", "cs_score", "final", "pred_vol", "reason",
                            ]
                            h_full_cols = [
                                "date", "name", "code", "change_pct", "strategy",
                                "score", "cs_score", "final", "ic", "icir", "pred_vol", "reason",
                            ]
                            _hcols = [c for c in (h_full_cols if h_all else h_base_cols) if c in _hdf.columns]
                            _hist_defs = {
                                "date":       {"header": "日期时间", "width": 150},
                                "name":       {"header": "名称", "width": 92, "pinned": "left" if h_all else None},
                                "code":       {"header": "代码", "width": 84},
                                "change_pct": {"header": "涨幅%", "fmt": "%+.2f", "width": 82},
                                "strategy":   {"header": "类型", "width": 94},
                                "score":      {"header": "形态强度", "fmt": "%.2f", "width": 86},
                                "cs_score":   {"header": "截面位", "fmt": "%.2f", "width": 76},
                                "final":      {"header": "关注度", "fmt": "%.2f", "width": 78},
                                "ic":         {"header": "实测IC", "width": 88},
                                "icir":       {"header": "ICIR", "width": 88},
                                "pred_vol":   {"header": "预期振幅%", "fmt": "%.2f", "width": 94},
                                "reason":     {"header": "观察依据", "flex": 1, "minWidth": 240}
                                              if not h_all else {"header": "观察依据", "width": 280},
                            }
                            _aggrid(
                                _hdf[_hcols],
                                _hist_defs,
                                height=380,
                                key="grid_hist_full" if h_all else "grid_hist_compact",
                                left_cols=("reason",),
                            )

                    if show_mobile:
                        with st.container(key=f"{m_key_prefix}hist"):
                            _render_hist_cards(_hdf.to_dict("records"), page_key="m_hist_page", page_size=20)
        except Exception as _he:
            st.info(_t(f"历史观察记录暂不可用：{_he}"))

        st.markdown("---")
        st.markdown(f"#### {_t('运行日志')}")
        log_lines = (data.get("log") or [])[-20:]
        if log_lines:
            log_html = "<br>".join(
                f'<span class="aw-log-t">{_esc(x.get("t", ""))}</span>{_esc(x.get("msg", ""))}'
                for x in log_lines
            )
            st.markdown(f'<div class="aw-log">{log_html}</div>', unsafe_allow_html=True)
        else:
            st.caption(_t("暂无运行日志"))

    # 诚实页脚（明确反映自动刷新真实状态）
    refresh_note = _esc(
        "自动刷新已开启（每 15 秒局部检查最新快照，无整页闪烁）"
        if is_auto_refresh
        else "自动刷新已暂停（可点击顶部「立即刷新」手动更新）"
    )
    st.markdown(
        f'<div class="aw-footer">{refresh_note} · {_esc("服务端扫描由 main.py 常驻进程驱动")} · '
        f'{_esc("信号观察台仅供信息参考，不构成任何投资建议。")}</div>',
        unsafe_allow_html=True,
    )


_RENDERED_LANG = _cur_lang()


@st.fragment(run_every=15)
def _run_dashboard_auto() -> None:
    _render_dashboard(is_auto_refresh=True, rendered_lang=_RENDERED_LANG)


if st.session_state.get("aw_auto_refresh", True):
    _run_dashboard_auto()
else:
    _render_dashboard(is_auto_refresh=False, rendered_lang=_RENDERED_LANG)
