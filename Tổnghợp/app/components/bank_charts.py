"""Biểu đồ và hàm đọc click riêng cho trang Bank Analysis."""
import plotly.graph_objects as go
import streamlit as st

from components.charts import base_layout
from config import LABELS, SENTIMENT_COLORS


def pick_pair(event, key: str):
    """Trả về customdata của điểm vừa click (list), hoặc None nếu không có click mới."""
    sel = (event or {}).get("selection") or {}
    pts = sel.get("points") or []
    last_key = f"_last_{key}"
    if not pts:
        st.session_state[last_key] = None
        return None
    cd = pts[0].get("customdata")
    sig = str(cd)
    if st.session_state.get(last_key) == sig:
        return None
    st.session_state[last_key] = sig
    return cd


def rating_stack(ct):
    fig = go.Figure()
    stars = ct.index.tolist()
    for s in LABELS:
        fig.add_trace(
            go.Bar(
                x=[f"{i}★" for i in stars],
                y=ct[s].values,
                name=s.capitalize(),
                marker_color=SENTIMENT_COLORS[s],
                customdata=[[int(i), s] for i in stars],
                hovertemplate="%{x} · " + s.capitalize() + ": %{y:,} reviews<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Số reviews")
    return base_layout(fig, height=340)


def version_bars(vs):
    fig = go.Figure()
    customdata = vs["total"].tolist()
    fig.add_trace(
        go.Bar(
            y=vs["version"], x=vs["negative_pct"], orientation="h", name="Negative",
            marker_color=SENTIMENT_COLORS["negative"], customdata=customdata,
            hovertemplate="v%{y}<br>Negative: %{x:.1f}% (%{customdata:,} reviews)<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=vs["version"], x=vs["positive_pct"], orientation="h", name="Positive",
            marker_color=SENTIMENT_COLORS["positive"], customdata=customdata,
            hovertemplate="v%{y}<br>Positive: %{x:.1f}% (%{customdata:,} reviews)<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="% reviews", range=[0, 100])
    fig.update_yaxes(autorange="reversed")
    return base_layout(fig, height=max(300, 34 * len(vs) + 100))


def keyword_bars(kw, sentiment: str):
    fig = go.Figure(
        go.Bar(
            x=kw["pct"], y=kw["keyword"], orientation="h",
            marker_color=SENTIMENT_COLORS[sentiment],
            customdata=kw["keyword"].tolist(),
            hovertemplate="%{y}: %{x:.1f}% reviews<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="% reviews chứa từ khoá")
    return base_layout(fig, height=max(300, 26 * len(kw) + 80), showlegend=False)


def reply_bars(rs):
    fig = go.Figure(
        go.Bar(
            x=[s.capitalize() for s in rs["sentiment"]],
            y=rs["rate"],
            marker_color=[SENTIMENT_COLORS[s] for s in rs["sentiment"]],
            hovertemplate="%{x}: %{y:.1f}% có phản hồi<extra></extra>",
        )
    )
    fig.update_yaxes(range=[0, 100], title="% có phản hồi")
    return base_layout(fig, height=300, showlegend=False)