"""Bộ lọc toàn cục: Date Range và Bank Type, dùng chung cho các trang."""
import streamlit as st

BANK_TYPE_OPTIONS = ["All", "Traditional", "Digital"]


def _reset(min_d, max_d) -> None:
    st.session_state["f_date_range"] = (min_d, max_d)
    st.session_state["f_bank_type"] = "All"


def render_global_filters(df):
    min_d = df["review_date"].min().date()
    max_d = df["review_date"].max().date()
    st.session_state.setdefault("f_date_range", (min_d, max_d))
    st.session_state.setdefault("f_bank_type", "All")

    c1, c2, c3 = st.columns([2, 1.2, 0.8], vertical_alignment="bottom")
    with c1:
        dr = st.date_input("Date Range", min_value=min_d, max_value=max_d, key="f_date_range")
    with c2:
        st.selectbox("Bank Type", BANK_TYPE_OPTIONS, key="f_bank_type")
    with c3:
        st.button("Reset Filters", on_click=_reset, args=(min_d, max_d))

    # Khi người dùng mới chọn một đầu mốc, date_input trả về tuple 1 phần tử.
    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        start, end = dr
    else:
        start, end = min_d, max_d
    return start, end, st.session_state["f_bank_type"]