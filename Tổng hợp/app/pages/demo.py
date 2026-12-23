"""Trang Demo: Single Review, Compare Models, Batch Prediction."""
import io
from collections import Counter

import pandas as pd
import streamlit as st

from components.header import render_header
from config import MODEL_KEYS, MODEL_NAMES, SENTIMENT_COLORS
from services.data_loader import load_reviews
from services.prediction_service import get_engine, predict_texts

MAX_CHARS = 2000
BATCH_MAX_ROWS = 5000
CHUNK = 300
SENT_VI = {"positive": "Tích cực", "neutral": "Trung lập", "negative": "Tiêu cực"}
BATCH_COL_NAMES = {
    "logreg": "LR Prediction",
    "svm": "SVM Prediction",
    "rf": "RF Prediction",
    "bilstm": "BiLSTM Prediction",
}

render_header(
    title="Sentiment Analysis Demo",
    subtitle="Trải nghiệm các mô hình NLP phân loại cảm xúc đánh giá ứng dụng ngân hàng",
    breadcrumb="Demo",
)

try:
    engine = get_engine()
except Exception as exc:  # thiếu artifact hoặc thư viện
    st.error(f"Không nạp được mô hình: {exc}")
    st.stop()

AVAILABLE = [k for k in MODEL_KEYS if k == "bilstm" or engine["ml"].get(k) is not None]
missing = [MODEL_NAMES[k] for k in MODEL_KEYS if k not in AVAILABLE]
if missing:
    st.info(f"Chưa có artifact cho: {', '.join(missing)}. Các mô hình này không được hiển thị.")


def badge(label: str) -> str:
    return (
        f'<span style="background:{SENTIMENT_COLORS[label]};color:#2B2320;'
        f'padding:4px 14px;border-radius:999px;font-weight:600">{SENT_VI[label]}</span>'
    )


@st.cache_data(show_spinner=False)
def example_reviews() -> list[str]:
    df = load_reviews()
    d = df[df["split"].eq("test")]
    d = d[d["review_text"].fillna("").str.len().between(20, 250)]
    return d.sample(8, random_state=2026)["review_text"].tolist()


def _next_example() -> None:
    examples = example_reviews()
    i = (st.session_state.get("dm_ex_idx", -1) + 1) % len(examples)
    st.session_state["dm_ex_idx"] = i
    st.session_state["dm_text"] = examples[i]
    st.session_state["dm_result"] = None


def _clear() -> None:
    st.session_state["dm_text"] = ""
    st.session_state["dm_result"] = None


# ---------- Chế độ ----------
mode = st.radio(
    "Chế độ",
    ["Single Review", "Compare Models", "Batch Prediction"],
    horizontal=True,
    key="dm_mode",
)


# ==========================================================
# SINGLE REVIEW
# ==========================================================
def render_single():
    st.session_state.setdefault("dm_text", "")
    st.session_state.setdefault("dm_result", None)

    st.text_area(
        "Nhập đánh giá tiếng Việt",
        key="dm_text",
        height=120,
        max_chars=MAX_CHARS,
        placeholder="Ví dụ: App chuyển tiền nhanh, giao diện dễ dùng.",
    )
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1], vertical_alignment="bottom")
    with c1:
        model = st.selectbox(
            "Mô hình", AVAILABLE, format_func=lambda k: MODEL_NAMES[k], key="dm_model"
        )
    with c2:
        analyze = st.button("Analyze Sentiment", type="primary", use_container_width=True)
    with c3:
        st.button("Example", on_click=_next_example, use_container_width=True)
    with c4:
        st.button("Clear", on_click=_clear, use_container_width=True)

    text = st.session_state["dm_text"].strip()
    if analyze:
        if not text:
            st.warning("Vui lòng nhập nội dung đánh giá trước khi phân tích.")
            st.session_state["dm_result"] = None
        else:
            res = predict_texts([text], [model])[0]
            st.session_state["dm_result"] = {"sig": (text, model), "res": res}

    cur = st.session_state.get("dm_result")
    if not cur:
        return
    if cur["sig"] != (text, model):
        st.info("Nội dung hoặc mô hình đã thay đổi. Bấm Analyze Sentiment để chạy lại.")
        return

    res = cur["res"]
    if res is None:
        st.warning("Văn bản không còn token nào sau tiền xử lý, nên không thể dự đoán.")
        return

    label = res["label"][model]
    conf = res["conf"][model]
    st.markdown(
        f'<div class="brx-card">'
        f'<div class="brx-kpi-label">Predicted Sentiment</div>'
        f'<div style="margin:6px 0">{badge(label)}</div>'
        f'<div class="brx-kpi-desc">Xác suất của nhãn dự đoán: {conf * 100:.1f}% · '
        f'Mô hình: {MODEL_NAMES[model]}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if model == "svm":
        st.caption("Xác suất của Linear SVM là giá trị đã hiệu chỉnh (CalibratedClassifierCV), không phải decision score.")
    if res["oov_ratio"] > 0:
        st.warning(
            f"{res['oov_ratio'] * 100:.0f}% token không có trong từ điển huấn luyện. "
            "Dự đoán có thể kém tin cậy hơn."
        )
    if res["truncated"]:
        st.info(f"Câu dài hơn {MAX_SEQ_LEN} token. BiLSTM chỉ dùng {MAX_SEQ_LEN} token đầu.")

    st.markdown("**Văn bản sau tiền xử lý**")
    st.text(" ".join(res["tokens"]))

    probs = pd.DataFrame(
        [{"Nhãn": SENT_VI[k], "Xác suất": v} for k, v in res["probs"][model].items()]
    )
    st.dataframe(probs.round(4), hide_index=True)

    out = pd.DataFrame([{
        "review": text,
        "model": MODEL_NAMES[model],
        "predicted": label,
        "confidence": round(conf, 4),
    }])
    st.download_button(
        "Download Results",
        out.to_csv(index=False).encode("utf-8-sig"),
        file_name="single_prediction.csv",
        mime="text/csv",
    )


# ==========================================================
# COMPARE MODELS
# ==========================================================
def render_compare():
    st.session_state.setdefault("dm_cmp", None)
    text = st.text_area(
        "Nhập một đánh giá để so sánh", key="dm_cmp_text", height=120, max_chars=MAX_CHARS
    ).strip()

    if st.button("Compare All Models", type="primary"):
        if not text:
            st.warning("Vui lòng nhập nội dung đánh giá.")
            st.session_state["dm_cmp"] = None
        else:
            res = predict_texts([text], AVAILABLE)[0]
            st.session_state["dm_cmp"] = {"sig": text, "res": res}

    cur = st.session_state.get("dm_cmp")
    if not cur:
        return
    if cur["sig"] != text:
        st.info("Nội dung đã thay đổi. Bấm Compare All Models để chạy lại.")
        return

    res = cur["res"]
    if res is None:
        st.warning("Văn bản không còn token nào sau tiền xử lý.")
        return

    rows = []
    for k in MODEL_KEYS:
        if k not in AVAILABLE:
            rows.append({"Model": MODEL_NAMES[k], "Predicted Sentiment": "Chưa có artifact", "Confidence": None})
        else:
            rows.append({
                "Model": MODEL_NAMES[k],
                "Predicted Sentiment": SENT_VI[res["label"][k]],
                "Confidence": round(res["conf"][k], 4),
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    votes = Counter(res["label"][k] for k in AVAILABLE)
    top_label, top_n = votes.most_common(1)[0]
    n = len(AVAILABLE)
    c1, c2 = st.columns(2)
    c1.metric("Mô hình đồng thuận", f"{top_n}/{n}", help=f"Nhãn: {SENT_VI[top_label]}")
    c2.metric("Mô hình không đồng thuận", n - top_n)
    st.caption("Đồng thuận giữa các mô hình không có nghĩa là nhãn đúng (ground truth).")


# ==========================================================
# BATCH PREDICTION
# ==========================================================
def _read_csv(upload) -> pd.DataFrame:
    raw = upload.getvalue()
    for enc in ("utf-8-sig", "utf-8", "cp1258"):
        try:
            return pd.read_csv(io.BytesIO(raw), dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Không đọc được mã hoá của file. Hãy lưu lại dưới dạng UTF-8.")


def render_batch():
    up = st.file_uploader("Tải lên file CSV", type=["csv"], key="dm_file")
    if up is None:
        st.info("Chọn một file CSV có cột chứa nội dung đánh giá.")
        return
    try:
        raw = _read_csv(up)
    except Exception as exc:
        st.error(str(exc))
        return
    if raw.empty:
        st.error("File không có dòng dữ liệu.")
        return

    st.caption(f"{len(raw):,} dòng · {len(raw.columns)} cột")
    st.dataframe(raw.head(5), hide_index=True)

    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    with c1:
        col = st.selectbox("Cột nội dung đánh giá", list(raw.columns), key="dm_col")
    with c2:
        keys = st.multiselect(
            "Mô hình", AVAILABLE, default=AVAILABLE, format_func=lambda k: MODEL_NAMES[k],
            key="dm_batch_models",
        )

    if len(raw) > BATCH_MAX_ROWS:
        st.warning(f"File có {len(raw):,} dòng. Chỉ xử lý {BATCH_MAX_ROWS:,} dòng đầu.")

    run = st.button("Run Batch Prediction", type="primary", disabled=not keys)
    if run:
        texts = raw[col].fillna("").astype(str).head(BATCH_MAX_ROWS).tolist()
        bar = st.progress(0.0, text="Đang dự đoán...")
        results = []
        for start in range(0, len(texts), CHUNK):
            results.extend(predict_texts(texts[start:start + CHUNK], keys))
            done = min(len(texts), start + CHUNK)
            bar.progress(done / len(texts), text=f"Đã xử lý {done:,}/{len(texts):,} dòng")
        bar.empty()

        out = pd.DataFrame({"Review": texts})
        for k in keys:
            out[BATCH_COL_NAMES[k]] = [
                (r["label"].get(k) if r is not None else "Không có token") for r in results
            ]
        st.session_state["dm_batch_out"] = out

    out = st.session_state.get("dm_batch_out")
    if out is not None:
        st.markdown("**Kết quả**")
        st.dataframe(out, hide_index=True)
        st.download_button(
            "Download Results CSV",
            out.to_csv(index=False).encode("utf-8-sig"),
            file_name="batch_predictions.csv",
            mime="text/csv",
        )


if mode == "Single Review":
    render_single()
elif mode == "Compare Models":
    render_compare()
else:
    render_batch()