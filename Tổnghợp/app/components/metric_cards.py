import streamlit as st


def kpi_row(items: list[dict]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        with col:
            st.markdown(
                f'<div class="brx-card">'
                f'<div class="brx-kpi-label">{it["label"]}</div>'
                f'<div class="brx-kpi-value">{it["value"]}</div>'
                f'<div class="brx-kpi-desc">{it.get("desc", "")}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )