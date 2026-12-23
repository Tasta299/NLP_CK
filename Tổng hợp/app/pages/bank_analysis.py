import pandas as pd
import streamlit as st

from components.bank_charts import keyword_bars, pick_pair, reply_bars, rating_stack, version_bars
from components.charts import donut, picked_value, trend
from components.filters import render_global_filters
from components.header import render_header
from components.metric_cards import kpi_row
from config import MIN_VERSION_REVIEWS
from services import analytics as an
from services import bank_analytics as ba
from services.data_loader import load_reviews
from services.state import PAGE_EXPLORER, go_to

ALL_VERSIONS = "Tất cả"

render_header(
    title="Bank Analysis",
    subtitle="Phân tích chuyên sâu từng ngân hàng dựa trên phản hồi thực tế",
    breadcrumb="Bank Analysis",
)

df = load_reviews()

# Nhận ngân hàng được chọn từ Overview (một lần duy nhất).
incoming = st.session_state.pop("nav_bank", None)
if incoming:
    st.session_state["ba_bank"] = incoming

start, end, bank_type = render_global_filters(df)

pool = df if an.BANK_TYPE_MAP.get(bank_type) is None else df[df["bank_type"].eq(an.BANK_TYPE_MAP[bank_type])]
bank_options = sorted(pool["bank"].dropna().unique())
if not bank_options:
    st.warning("Không có ngân hàng nào khớp Bank Type đã chọn.")
    st.stop()
if st.session_state.get("ba_bank") not in bank_options:
    st.session_state["ba_bank"] = bank_options[0]


def _reset(default_bank: str) -> None:
    st.session_state["ba_bank"] = default_bank
    st.session_state["ba_stars"] = []
    st.session_state["ba_version"] = ALL_VERSIONS


# ---------- Bộ lọc riêng của trang ----------
c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.0, 0.6], vertical_alignment="bottom")
with c1:
    bank = st.selectbox("Ngân hàng", bank_options, key="ba_bank")

base_all = an.filter_reviews(df, start, end, bank=bank)
vs_full, hidden_versions = ba.version_stats(base_all, MIN_VERSION_REVIEWS)
version_opts = [ALL_VERSIONS] + vs_full["version"].tolist()
if st.session_state.get("ba_version") not in version_opts:
    st.session_state["ba_version"] = ALL_VERSIONS

with c2:
    stars = st.multiselect("Star", [1, 2, 3, 4, 5], key="ba_stars", format_func=lambda x: f"{x}★")
with c3:
    version = st.selectbox("App Version", version_opts, key="ba_version")
with c4:
    st.button("Reset", on_click=_reset, args=(bank_options[0],))

base = base_all
if base.empty:
    st.warning("Ngân hàng này không có đánh giá nào trong khoảng thời gian đã chọn.")
    st.stop()

# ---------- KPI ----------
k = an.kpis(base)
ro = an.reply_overview(base)
kpi_row(
    [
        {"label": "Total Reviews", "value": f"{k['total']:,}", "desc": bank},
        {"label": "Positive Rate", "value": f"{k['pos_rate'] * 100:.1f}%", "desc": "label_llm = positive"},
        {"label": "Negative Rate", "value": f"{k['neg_rate'] * 100:.1f}%", "desc": "label_llm = negative"},
        {"label": "Average Star", "value": f"{k['avg_star']:.2f}", "desc": "Thang 1–5"},
        {"label": "Reply Rate", "value": f"{ro['rate']:.1f}%", "desc": "Đánh giá có phản hồi"},
        {"label": "App Versions", "value": len(vs_full), "desc": f"Đủ ≥ {MIN_VERSION_REVIEWS} reviews"},
    ]
)

# ---------- Composition + Trend ----------
c1, c2 = st.columns([1, 2])
with c1:
    st.subheader("Sentiment Composition")
    ev = st.plotly_chart(donut(an.sentiment_counts(base)), on_select="rerun", key="ba_donut")
    p = picked_value(ev, "ba_donut")
    if p:
        go_to(PAGE_EXPLORER, "nav_explorer", {"bank": bank, "sentiment": p})

with c2:
    st.subheader("Sentiment Trend")
    mode = st.radio("Trục Y", ["Count", "Percentage"], horizontal=True, key="ba_trend_mode")
    ev = st.plotly_chart(trend(an.monthly_trend(base), mode), on_select="rerun", key="ba_trend")
    m = picked_value(ev, "ba_trend")
    if m:
        go_to(PAGE_EXPLORER, "nav_explorer", {"bank": bank, "month": m})

# ---------- Rating vs Sentiment + App Version ----------
c1, c2 = st.columns(2)
with c1:
    st.subheader("Rating vs Sentiment")
    ev = st.plotly_chart(rating_stack(ba.rating_sentiment(base)), on_select="rerun", key="ba_rating")
    pair = pick_pair(ev, "ba_rating")
    if pair:
        go_to(PAGE_EXPLORER, "nav_explorer", {"bank": bank, "stars": [pair[0]], "sentiment": pair[1]})

with c2:
    st.subheader("App Version Analysis")
    if vs_full.empty:
        st.info(f"Không có phiên bản nào đủ {MIN_VERSION_REVIEWS} reviews.")
    else:
        st.plotly_chart(version_bars(vs_full), key="ba_version_chart")
        if version != ALL_VERSIONS:
            row = vs_full[vs_full["version"].eq(version)]
            if not row.empty:
                r = row.iloc[0]
                st.caption(
                    f"Phiên bản {version}: {int(r['total']):,} reviews · "
                    f"Negative {r['negative_pct']:.1f}% · Positive {r['positive_pct']:.1f}%"
                )
        if hidden_versions:
            st.caption(f"Ẩn {hidden_versions} phiên bản có dưới {MIN_VERSION_REVIEWS} reviews.")
        st.caption("Tương quan giữa phiên bản và cảm xúc không phải quan hệ nhân quả.")

# ---------- Keywords ----------
st.subheader("Customer Feedback Keywords")
st.caption("Từ khoá lấy từ văn bản đã tiền xử lý, không phải phân tích ABSA.")
c1, c2 = st.columns(2)
for col, sent, title in [(c1, "positive", "Positive Keywords"), (c2, "negative", "Negative Keywords")]:
    with col:
        st.markdown(f"**{title}**")
        kw = ba.keywords(base, sent, top=15)
        key = f"ba_kw_{sent}"
        ev = st.plotly_chart(keyword_bars(kw, sent), on_select="rerun", key=key)
        pick = picked_value(ev, key)
        if pick:
            go_to(PAGE_EXPLORER, "nav_explorer", {"bank": bank, "text": pick})

# ---------- Reply analysis ----------
st.subheader("Bank Reply Analysis")
kpi_row(
    [
        {"label": "Có phản hồi", "value": f"{ro['replied']:,}", "desc": f"Trên {ro['total']:,} reviews"},
        {"label": "Không phản hồi", "value": f"{ro['total'] - ro['replied']:,}", "desc": "Chưa có phản hồi"},
    ]
)
st.plotly_chart(reply_bars(ba.reply_by_sentiment(base)), key="ba_reply")

# ---------- Recent reviews ----------
st.subheader("Recent Reviews")
recent_src = base
if stars:
    recent_src = recent_src[recent_src["star"].round().isin(stars)]
if version != ALL_VERSIONS:
    recent_src = recent_src[recent_src["app_version"].eq(version)]

recent = ba.recent_reviews(recent_src, 20).copy()
if recent.empty:
    st.info("Không có đánh giá nào khớp bộ lọc Star / App Version.")
else:
    recent["review_text"] = recent["review_text"].fillna("").str.slice(0, 200)
    recent["review_date"] = pd.to_datetime(recent["review_date"]).dt.strftime("%Y-%m-%d")
    recent = recent.rename(columns={
        "review_text": "Review Content",
        "review_date": "Date",
        "star": "Star",
        "sentiment": "Sentiment",
        "app_version": "App Version",
        "has_reply": "Has Reply",
    })
    st.dataframe(recent, hide_index=True)

if st.button("View All", key="ba_view_all"):
    payload = {"bank": bank}
    if stars:
        payload["stars"] = list(stars)
    if version != ALL_VERSIONS:
        payload["version"] = version
    go_to(PAGE_EXPLORER, "nav_explorer", payload)