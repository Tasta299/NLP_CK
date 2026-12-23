import streamlit as st


def render_header(title: str, subtitle: str, breadcrumb: str = ""):
    if breadcrumb:
        st.markdown(f'<div class="brx-breadcrumb">{breadcrumb}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="brx-page-title">{title}</div>', unsafe_allow_html=True)
    st.caption(subtitle)