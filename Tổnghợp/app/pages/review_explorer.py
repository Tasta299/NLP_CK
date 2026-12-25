"""Review Explorer: tab Review Database và Model Comparison."""
import math
import pandas as pd

import plotly.graph_objects as go
import streamlit as st

from components.charts import base_layout
from components.header import render_header
from components.metric_cards import kpi_row
from components.review_detail import review_detail
from config import BRAND, LABELS, MODEL_KEYS, MODEL_NAMES
from services import analytics as an
from services import model_eval as me
from services.data_loader import load_predictions, load_reviews

ALL = "Tất cả"
PAGE_SIZE = 20
MODEL_COLORS = {"logreg": "#D9531E", "svm": "#1F7A6F", "rf": "#E6A23C", "bilstm": "#7A6B63"}
SORT_OPTS = {
    "Mới nhất": ("review_date", False),
    "Cũ nhất": ("review_date", True),
    "Star cao → thấp": ("star", False),
    "Star thấp → cao": ("star", True),
}
EXPORT_COLS = [
    "review_id", "bank", "bank_type", "review_date", "star", "sentiment",
    "app_version", "has_reply", "thumbs_up", "review_text",
]
METRIC_OPTS = ["Accuracy", "Macro-F1", "Weighted-F1", "Precision (macro)", "Recall (macro)"]


# ---------- Hàm hỗ trợ ----------
def _apply_nav(nav: dict) -> None:
    """Áp điều kiện từ Overview / Bank Analysis vào các widget. Gọi trước khi vẽ widget."""
    if "bank" in nav:
        st.session_state["ex_bank"] = nav["bank"]
    if "sentiment" in nav:
        st.session_state["ex_sentiment"] = nav["sentiment"]
    if "month" in nav:
        st.session_state["ex_month"] = nav["month"]
    if "stars" in nav:
        st.session_state["ex_stars"] = [int(s) for s in nav["stars"]]
    if "version" in nav:
        st.session_state["ex_version"] = nav["version"]
    if "text" in nav:
        st.session_state["ex_text"] = nav["text"]


def _reset(min_d, max_d) -> None:
    st.session_state.update({
        "ex_text": "",
        "ex_bank": ALL,
        "ex_bt": "All",
        "ex_sort": "Mới nhất",
        "ex_sentiment": ALL,
        "ex_stars": [],
        "ex_month": ALL,
        "ex_version": ALL,
        "ex_has_reply": ALL,
        "ex_dates": (min_d, max_d),
        "ex_page": 1,
    })


def _shift(delta: int, n_pages: int) -> None:
    cur = st.session_state.get("ex_page", 1)
    st.session_state["ex_page"] = min(max(1, cur + delta), n_pages)


def _selected_rows(event) -> list:
    try:
        return list(event.selection.rows)
    except AttributeError:
        return list(((event or {}).get("selection") or {}).get("rows") or [])


def _open_detail(df, pred, rid: str) -> None:
    row = df.loc[df["review_id"].eq(rid)].iloc[0].to_dict()
    from services.model_eval import prediction_row

    review_detail(row, prediction_row(pred, rid))


@st.cache_data(show_spinner=False)
def _cached_test(_pred, _df):
    return me.test_frame(_pred, _df)


@st.cache_data(show_spinner=False)
def _cached_disagree(_pred, _df, split):
    return me.disagreement(_pred, _df, split)


# ---------- Khởi tạo ----------
render_header(
    title="Review Explorer",
    subtitle="Tra cứu và khám phá từng đánh giá; đối chiếu với kết quả bốn mô hình",
    breadcrumb="Review Explorer",
)

df = load_reviews()
pred = load_predictions()
min_d = df["review_date"].min().date()
max_d = df["review_date"].max().date()
month_opts = sorted(df["month"].dropna().dt.strftime("%Y-%m").unique())
bank_opts = sorted(df["bank"].dropna().unique())
version_opts = sorted(df["app_version"].dropna().astype(str).unique())

nav = st.session_state.pop("nav_explorer", None)
if nav:
    _apply_nav(nav)

st.session_state.setdefault("ex_text", "")
st.session_state.setdefault("ex_bank", ALL)
st.session_state.setdefault("ex_bt", "All")
st.session_state.setdefault("ex_sort", "Mới nhất")
st.session_state.setdefault("ex_sentiment", ALL)
st.session_state.setdefault("ex_stars", [])
st.session_state.setdefault("ex_month", ALL)
st.session_state.setdefault("ex_version", ALL)
st.session_state.setdefault("ex_has_reply", ALL)
st.session_state.setdefault("ex_dates", (min_d, max_d))
st.session_state.setdefault("ex_page", 1)

tab_db, tab_model = st.tabs(["Review Database", "Model Comparison"])

# ==========================================================
# TAB A — REVIEW DATABASE
# ==========================================================
with tab_db:
    r1 = st.columns([2.2, 1.2, 1.0, 1.0, 0.5], vertical_alignment="bottom")
    with r1[0]:
        st.text_input("Search Review Content", key="ex_text", placeholder="Nhập từ khoá...")
    with r1[1]:
        st.selectbox("Bank", [ALL] + bank_opts, key="ex_bank")
    with r1[2]:
        st.selectbox("Bank Type", ["All", "Traditional", "Digital"], key="ex_bt")
    with r1[3]:
        st.selectbox("Sắp xếp", list(SORT_OPTS), key="ex_sort")
    with r1[4]:
        st.button("Reset", on_click=_reset, args=(min_d, max_d))

    r2 = st.columns(6, vertical_alignment="bottom")
    with r2[0]:
        dr = st.date_input("Date Range", min_value=min_d, max_value=max_d, key="ex_dates")
    with r2[1]:
        st.selectbox("Sentiment", [ALL] + list(LABELS), key="ex_sentiment")
    with r2[2]:
        st.multiselect("Star Rating", [1, 2, 3, 4, 5], key="ex_stars", format_func=lambda x: f"{x}★")
    with r2[3]:
        st.selectbox("Tháng", [ALL] + month_opts, key="ex_month")
    with r2[4]:
        st.selectbox("App Version", [ALL] + version_opts, key="ex_version")
    with r2[5]:
        st.selectbox("Has Reply", [ALL, "Có", "Không"], key="ex_has_reply")

    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        start, end = dr
    else:
        start, end = min_d, max_d

    has_reply_val = {"Có": True, "Không": False}.get(st.session_state["ex_has_reply"])
    text = st.session_state["ex_text"].strip() or None
    bank = st.session_state["ex_bank"]
    sentiment = st.session_state["ex_sentiment"]
    month = st.session_state["ex_month"]
    version = st.session_state["ex_version"]
    stars = st.session_state["ex_stars"]
    sort_label = st.session_state["ex_sort"]

    filtered = an.filter_reviews(
        df,
        start,
        end,
        bank_type=st.session_state["ex_bt"],
        bank=None if bank == ALL else bank,
        sentiment=None if sentiment == ALL else sentiment,
        stars=stars or None,
        version=None if version == ALL else version,
        has_reply=has_reply_val,
        text=text,
        month=None if month == ALL else month,
    )

    # Đặt lại trang khi điều kiện lọc thay đổi
    sig = (text, bank, st.session_state["ex_bt"], sentiment, tuple(stars), month, version,
           st.session_state["ex_has_reply"], start, end, sort_label)
    if st.session_state.get("ex_sig") != sig:
        st.session_state["ex_page"] = 1
        st.session_state["ex_sig"] = sig

    # ---------- Dataset summary ----------
    sc = an.sentiment_counts(filtered)
    cnt = dict(zip(sc["sentiment"], sc["count"]))
    kpi_row([
        {"label": "Filtered Reviews", "value": f"{len(filtered):,}", "desc": "Theo điều kiện hiện tại"},
        {"label": "Positive", "value": f"{cnt.get('positive', 0):,}", "desc": "label_llm = positive"},
        {"label": "Neutral", "value": f"{cnt.get('neutral', 0):,}", "desc": "label_llm = neutral"},
        {"label": "Negative", "value": f"{cnt.get('negative', 0):,}", "desc": "label_llm = negative"},
    ])

    if filtered.empty:
        st.info("Không có review nào khớp tất cả điều kiện đã chọn.")
    else:
        col, asc = SORT_OPTS[sort_label]
        view = filtered.sort_values(col, ascending=asc, na_position="last")

        # ---------- Phân trang ----------
        n_pages = max(1, math.ceil(len(view) / PAGE_SIZE))
        page = min(max(1, st.session_state["ex_page"]), n_pages)
        st.session_state["ex_page"] = page
        pc1, pc2, pc3 = st.columns([1, 2, 1], vertical_alignment="center")
        with pc1:
            st.button("← Trước", disabled=page <= 1, on_click=_shift, args=(-1, n_pages), key="ex_prev")
        with pc2:
            st.markdown(f"<div style='text-align:center'>Trang {page}/{n_pages} · {len(view):,} reviews</div>",
                        unsafe_allow_html=True)
        with pc3:
            st.button("Sau →", disabled=page >= n_pages, on_click=_shift, args=(1, n_pages), key="ex_next")

        page_df = view.iloc[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
        show = page_df[["review_id", "bank", "review_date", "star", "sentiment",
                        "app_version", "has_reply", "review_text"]].copy()
        show["review_text"] = show["review_text"].fillna("").str.slice(0, 160)
        show["review_date"] = show["review_date"].dt.strftime("%Y-%m-%d")
        show = show.rename(columns={
            "review_id": "Review ID", "bank": "Bank", "review_date": "Review Date",
            "star": "Star", "sentiment": "Sentiment", "app_version": "App Version",
            "has_reply": "Bank Reply", "review_text": "Review Content",
        })

        event = st.dataframe(
            show,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"ex_table_{page}_{len(view)}",
        )
        rows = _selected_rows(event)
        if rows:
            rid = str(page_df.iloc[rows[0]]["review_id"])
            if st.session_state.get("ex_last_open") != rid:
                st.session_state["ex_last_open"] = rid
                _open_detail(df, pred, rid)
        st.caption("Chọn một dòng để mở Review Detail.")

        # ---------- Export ----------
        st.download_button(
            "Export filtered CSV",
            view[EXPORT_COLS].to_csv(index=False).encode("utf-8-sig"),
            file_name="reviews_filtered.csv",
            mime="text/csv",
        )

# ==========================================================
# TAB B — MODEL COMPARISON (chỉ tập Test, không bị ảnh hưởng bởi bộ lọc của tab A)
# ==========================================================
with tab_model:
    if pred is None:
        st.warning("Chưa có cache dự đoán. Chạy: `cd app && python -m scripts.precompute_predictions`")
    else:
        models_avail = me.available_models(pred)
        missing = [MODEL_NAMES[k] for k in MODEL_KEYS if k not in models_avail]
        if missing:
            st.info(f"Chưa có dự đoán cho: {', '.join(missing)}. Các biểu đồ chỉ hiển thị mô hình có dữ liệu.")

        tf = _cached_test(pred, df)
        st.caption(f"Tập Test: {len(tf):,} mẫu. Không dùng số liệu Validation.")

        # ---------- B1 ----------
        st.subheader("Model Performance")
        tbl = me.metrics_table(tf, MODEL_KEYS)
        st.dataframe(tbl.round(4))

        # ---------- B2 ----------
        st.subheader("Model Metrics Comparison")
        sel_metrics = st.multiselect(
            "Chỉ số", METRIC_OPTS,
            default=["Accuracy", "Macro-F1", "Weighted-F1"], key="ex_metric_sel",
        )
        if sel_metrics:
            fig = go.Figure()
            for k in MODEL_KEYS:
                name = MODEL_NAMES[k]
                if name not in tbl.index or tbl.loc[name].isna().all():
                    continue
                fig.add_trace(go.Bar(
                    x=sel_metrics,
                    y=tbl.loc[name, sel_metrics].astype(float).values,
                    name=name,
                    marker_color=MODEL_COLORS[k],
                    hovertemplate="%{x}: %{y:.4f}<extra>" + name + "</extra>",
                ))
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, 1], title="Giá trị")
            st.plotly_chart(base_layout(fig, height=380), key="ex_metric_chart")

        # ---------- B3 ----------
        st.subheader("Per-Class F1")
        pc = me.per_class_f1(tf, MODEL_KEYS)
        if not pc.empty:
            fig = go.Figure()
            for k in MODEL_KEYS:
                name = MODEL_NAMES[k]
                if name not in pc.index:
                    continue
                fig.add_trace(go.Bar(
                    x=[l.capitalize() for l in LABELS],
                    y=pc.loc[name, list(LABELS)].astype(float).values,
                    name=name,
                    marker_color=MODEL_COLORS[k],
                    hovertemplate="%{x}: %{y:.4f}<extra>" + name + "</extra>",
                ))
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, 1], title="F1")
            st.plotly_chart(base_layout(fig, height=360), key="ex_pc_chart")

        # ---------- B4 ----------
        st.subheader("Confusion Matrix")
        if not models_avail:
            st.info("Chưa có mô hình nào để hiển thị.")
        else:
            cm_key = st.selectbox(
                "Mô hình", models_avail,
                format_func=lambda k: MODEL_NAMES[k], key="ex_cm_model",
            )
            cm = me.confusion(tf, cm_key)
            fig = go.Figure(go.Heatmap(
                z=cm,
                x=[f"Pred: {l.capitalize()}" for l in LABELS],
                y=[f"Actual: {l.capitalize()}" for l in LABELS],
                text=cm,
                texttemplate="%{text:,}",
                colorscale=[[0, "#FFF7F2"], [1, BRAND["primary"]]],
                showscale=False,
                hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:,} mẫu<extra></extra>",
            ))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(base_layout(fig, height=340, showlegend=False), key="ex_cm_chart")

        # ---------- B5 ----------
        st.subheader("Model Disagreement")
        split_opt = st.selectbox("Tập dữ liệu", ["test", "validation", "train", "all"], key="ex_dis_split")
        dis, err = _cached_disagree(pred, df, split_opt)
        if err:
            st.info(err)
        else:
            total = len(dis)
            n_agree = int(dis["agree"].sum())
            n_dis = total - n_agree
            kpi_row([
                {"label": "Agreement Rate", "value": f"{(n_agree / total * 100 if total else 0):.1f}%",
                 "desc": "Cả bốn mô hình đồng thuận"},
                {"label": "Full Agreement Count", "value": f"{n_agree:,}", "desc": "Số review đồng thuận"},
                {"label": "Disagreement Count", "value": f"{n_dis:,}", "desc": "Ít nhất hai mô hình khác nhau"},
            ])
            only_dis = st.toggle("Show only reviews where models disagree", value=True, key="ex_dis_only")
            table_src = dis[~dis["agree"]] if only_dis else dis
            table_src = table_src.sort_values("review_id").head(500)

            disp = pd.DataFrame({
                "Review ID": table_src["review_id"].values,
                "Review Content": table_src["review_text"].fillna("").str.slice(0, 140).values,
                "Nhãn tham chiếu": table_src["label_ref"].values,
                **{MODEL_NAMES[k]: table_src[f"{k}_pred"].values for k in MODEL_KEYS},
            })
            ev = st.dataframe(disp, hide_index=True, on_select="rerun",
                              selection_mode="single-row", key="ex_dis_table")
            rows = _selected_rows(ev)
            if rows:
                rid = str(table_src.iloc[rows[0]]["review_id"])
                if st.session_state.get("ex_dis_last") != rid:
                    st.session_state["ex_dis_last"] = rid
                    _open_detail(df, pred, rid)
            st.caption(f"Hiển thị tối đa 500 dòng. Chọn một dòng để mở Review Detail.")

        # ---------- B6 ----------
        st.subheader("Training & Inference Time")
        st.info(
            "Repo hiện không có số liệu thời gian đo hợp lệ, nên mục này không hiển thị con số. "
            "Thời gian huấn luyện không được dùng làm thời gian dự đoán."
        )