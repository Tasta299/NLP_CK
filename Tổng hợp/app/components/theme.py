"""Thiết lập trang và nạp CSS. Gọi một lần ở đầu app.py."""
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"


def apply_theme():
    st.set_page_config(
        page_title="Banking Review Intelligence",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)