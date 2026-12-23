"""Biểu đồ Plotly dùng chung và hàm đọc sự kiện click."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from config import SENTIMENT_COLORS, LABELS, BRAND


def base_layout(fig, height=340, showlegend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Be Vietnam Pro, sans-serif", color="#2B2320"),
        showlegend=showlegend,
        legend=dict(orientation="h", y=-0.18),
        hoverlabel=dict(bgcolor="#FFFFFF"),
    )
    fig.update_xaxes(gridcolor="#F0E6DF", zerolinecolor="#F0E6DF")
    fig.update_yaxes(gridcolor="#F0E6DF", zerolinecolor="#F0E6DF")
    return fig


def picked_value(event, key: str, idx: int = 0):
    """Trả về giá trị vừa được click, hoặc None nếu không có click mới.

    Chặn việc điều hướng lặp lại khi chart giữ nguyên lựa chọn sau rerun.
    """
    sel = (event or {}).get("selection", {}) if event else {}
    pts = sel.get("points", []) or []
    last_key = f"_last_{key}"
    if not pts:
        st.session_state[last_key] = None
        return None
    cd = pts[0].get("customdata")
    val = cd[idx] if isinstance(cd, (list, tuple, np.ndarray)) else cd
    sig = str(val)
    if st.session_state.get(last_key) == sig:
        return None
    st.session_state[last_key] = sig
    return sig


def donut(sc):
    fig = go.Figure(
        go.Pie(
            labels=sc["sentiment"].str.capitalize(),
            values=sc["count"],
            hole=0.62,
            sort=False,
            marker=dict(colors=[SENTIMENT_COLORS[s] for s in sc["sentiment"]]),
            customdata=sc["sentiment"].tolist(),
            textinfo="none",
            hovertemplate="%{label}<br>%{value:,} reviews (%{percent})<extra></extra>",
        )
    )
    return base_layout(fig, height=330)


def trend(t, mode: str):
    fig = go.Figure()
    total = t[list(LABELS)].sum(axis=1).replace(0, np.nan)
    months = t["month"].dt.strftime("%Y-%m").tolist()
    for s in LABELS:
        y = t[s] if mode == "Count" else t[s] / total * 100
        fig.add_trace(
            go.Scatter(
                x=t["month"],
                y=y,
                name=s.capitalize(),
                mode="lines+markers",
                line=dict(color=SENTIMENT_COLORS[s], width=2.5),
                marker=dict(size=7),
                customdata=months,
                hovertemplate="%{x|%m/%Y}: %{y:.1f}" + ("" if mode == "Percentage" else "") + "<extra>" + s.capitalize() + "</extra>",
            )
        )
    fig.update_yaxes(title="Số reviews" if mode == "Count" else "% reviews")
    return base_layout(fig, height=330)


def bank_bar(stats):
    banks = stats.index.tolist()
    fig = go.Figure()
    for s in LABELS:
        cnt = stats[s].values
        fig.add_trace(
            go.Bar(
                y=banks,
                x=stats[f"{s}_pct"].values,
                orientation="h",
                name=s.capitalize(),
                marker_color=SENTIMENT_COLORS[s],
                customdata=np.column_stack([banks, cnt]),
                hovertemplate="%{y}<br>" + s.capitalize() + ": %{customdata[1]} reviews (%{x:.1f}%)<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], title="% reviews")
    fig.update_yaxes(autorange="reversed")
    return base_layout(fig, height=max(380, 38 * len(banks) + 90))


def reply_bar(stats):
    banks = stats.index.tolist()
    fig = go.Figure(
        go.Bar(
            x=stats["reply_rate"].values,
            y=banks,
            orientation="h",
            marker_color=BRAND["secondary"],
            customdata=banks,
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, 100], title="% đánh giá có phản hồi")
    fig.update_yaxes(autorange="reversed")
    return base_layout(fig, height=max(340, 34 * len(banks) + 90), showlegend=False)