import streamlit as st

from components.charts import bank_bar, donut, picked_value, reply_bar, trend
from components.filters import render_global_filters
from components.header import render_header
from components.metric_cards import kpi_row
from services import analytics as an
from services.data_loader import load_reviews
from services.state import PAGE_BANK, PAGE_EXPLORER, go_to

render_header(
    title="Banking Market Overview",
    subtitle="Tổng quan phản hồi khách hàng trên 10 ứng dụng ngân hàng Việt Nam",
    breadcrumb="Overview",
)

df = load_reviews()
start, end, bank_type = render_global_filters(df)
sub = an.filter_reviews(df, start, end, bank_type)

if sub.empty:
    st.warning("Không có đánh giá nào khớp bộ lọc hiện tại.")
    st.stop()

# ---------- KPI ----------
k = an.kpis(sub)
kpi_row(
    [
        {"label": "Total Reviews", "value": f"{k['total']:,}", "desc": "Sau bộ lọc"},
        {"label": "Positive Rate", "value": f"{k['pos_rate'] * 100:.1f}%", "desc": "Nhãn label_llm = positive"},
        {"label": "Negative Rate", "value": f"{k['neg_rate'] * 100:.1f}%", "desc": "Nhãn label_llm = negative"},
        {"label": "Average Star", "value": f"{k['avg_star']:.2f}", "desc": "Thang 1–5"},
        {"label": "Total Banks", "value": k["banks"], "desc": "Có dữ liệu trong bộ lọc"},
    ]
)

# ---------- Donut + Trend ----------
c1, c2 = st.columns([1, 2])
with c1:
    st.subheader("Sentiment Distribution")
    ev_donut = st.plotly_chart(donut(an.sentiment_counts(sub)), on_select="rerun", key="donut")
    s_pick = picked_value(ev_donut, "donut")
    if s_pick:
        go_to(PAGE_EXPLORER, "nav_explorer", {"sentiment": s_pick})

with c2:
    st.subheader("Sentiment Trend Over Time")
    mode = st.radio("Trục Y", ["Count", "Percentage"], horizontal=True, key="trend_mode")
    ev_trend = st.plotly_chart(trend(an.monthly_trend(sub), mode), on_select="rerun", key="trend")
    m_pick = picked_value(ev_trend, "trend")
    if m_pick:
        go_to(PAGE_EXPLORER, "nav_explorer", {"month": m_pick})

# ---------- Bank Comparison ----------
st.subheader("Banking Sentiment Comparison")
sort_by = st.selectbox(
    "Sắp xếp theo",
    ["Negative Rate", "Positive Rate", "Total Reviews"],
    key="bank_sort",
)
all_banks = sorted(df["bank"].unique())
bs = an.bank_stats(sub, all_banks)
sort_col = {"Negative Rate": "negative_pct", "Positive Rate": "positive_pct", "Total Reviews": "total"}[sort_by]
bs = bs.sort_values(sort_col, ascending=False)

ev_bank = st.plotly_chart(bank_bar(bs), on_select="rerun", key="bank_bar")
b_pick = picked_value(ev_bank, "bank_bar")
if b_pick:
    go_to(PAGE_BANK, "nav_bank", b_pick)

# ---------- Highlights ----------
st.subheader("Banking Highlights")
hl = an.bank_highlights(bs)
hl_cfg = [
    ("neg", "Highest Negative Rate", lambda v: f"{v:.1f}% negative"),
    ("pos", "Highest Positive Rate", lambda v: f"{v:.1f}% positive"),
    ("volume", "Highest Review Volume", lambda v: f"{int(v):,} reviews"),
    ("reply", "Highest Bank Reply Rate", lambda v: f"{v:.1f}% có phản hồi"),
]
cols = st.columns(4)
for col, (key, title, fmt) in zip(cols, hl_cfg):
    with col:
        if key not in hl:
            continue
        bank, val = hl[key]
        st.markdown(
            f'<div class="brx-card">'
            f'<div class="brx-kpi-label">{title}</div>'
            f'<div class="brx-kpi-value" style="font-size:1.3rem">{bank}</div>'
            f'<div class="brx-kpi-desc">{fmt(val)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Xem Bank Analysis", key=f"hl_{key}"):
            go_to(PAGE_BANK, "nav_bank", bank)

# ---------- Reply Overview ----------
st.subheader("Bank Reply Overview")
ro = an.reply_overview(sub)
kpi_row(
    [
        {"label": "Reply Rate", "value": f"{ro['rate']:.1f}%", "desc": "Tỉ lệ đánh giá có phản hồi"},
        {"label": "Reviews có phản hồi", "value": f"{ro['replied']:,}", "desc": f"Trên {ro['total']:,} reviews"},
    ]
)
ev_reply = st.plotly_chart(reply_bar(bs.sort_values("reply_rate", ascending=False)), on_select="rerun", key="reply_bar")
r_pick = picked_value(ev_reply, "reply_bar")
if r_pick:
    go_to(PAGE_BANK, "nav_bank", r_pick)