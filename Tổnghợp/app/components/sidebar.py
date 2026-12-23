import streamlit as st


def render_sidebar():
    st.sidebar.markdown(
        '<div class="brx-brand">🏦 <b>Banking Review Intelligence</b><br>'
        '<span class="brx-subtitle">Vietnamese NLP Analytics</span></div>',
        unsafe_allow_html=True,
    )