"""Điều hướng giữa các trang và truyền trạng thái chọn qua session_state.

Mỗi trang đích đọc một khoá nav_* riêng khi mở, rồi tự áp vào widget của nó.
Không ghi trực tiếp vào key của widget ở trang khác để tránh lỗi Streamlit.
"""
import streamlit as st

PAGE_BANK = "pages/bank_analysis.py"
PAGE_EXPLORER = "pages/review_explorer.py"


def go_to(page: str, nav_key: str, value) -> None:
    st.session_state[nav_key] = value
    st.switch_page(page)