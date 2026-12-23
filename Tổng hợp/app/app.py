"""Điểm vào của Banking Review Intelligence.

Chạy từ thư mục gốc repo: streamlit run app/app.py
"""
import streamlit as st

from components.theme import apply_theme
from components.sidebar import render_sidebar

apply_theme()
render_sidebar()

pages = [
    st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/bank_analysis.py", title="Bank Analysis", icon=":material/account_balance:"),
    st.Page("pages/review_explorer.py", title="Review Explorer", icon=":material/search:"),
    st.Page("pages/demo.py", title="Demo", icon=":material/psychology:"),
]
st.navigation(pages).run()