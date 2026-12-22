def _format_datetime(r: dict) -> str:
    """统一格式化日期时间，确保显示为 YYYY-MM-DD HH:MM:SS"""
    date_val = str(r.get("date", "")).strip()
    time_val = str(r.get("time", "")).strip()
    
    if not date_val:
        return ""
    
    if time_val and time_val.startswith(date_val):
        # time 已包含 date，直接返回后半部分
        return time_val
    elif time_val:
        # 拼接 date + time
        return f"{date_val} {time_val}"
    else:
        # 只有 date，无 time
        return date_val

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
        _dt = _format_datetime(r)  # 统一格式化日期时间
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
            f'<span class="aw-sc-pill">{_dt}</span>'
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