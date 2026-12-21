import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

# =========================================================
# CẤU HÌNH ĐƯỜNG DẪN & IMPORT TRỰC TIẾP M03 / M04
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
PHUONG_DIR = BASE_DIR.parent / "phuong"

if str(PHUONG_DIR) not in sys.path:
    sys.path.insert(0, str(PHUONG_DIR))

from preprocess_reviews import tokenize_vietnamese
from vectorize_reviews import _encode_sequences, _l2_normalize_sentence_features

DATA_DIR = str(PHUONG_DIR / "data" / "vectorized")
MODEL_DIR = str(BASE_DIR / "best_models")
MAX_LEN = 31

st.set_page_config(
    page_title="Phân tích Cảm xúc Ngân hàng số (M08)",
    page_icon="🏦",
    layout="wide",
)

MODEL_OPTIONS = [
    "BiLSTM (FastText - Tốt nhất M06)",
    "MLP (TF-IDF SVD-512 - M06)",
    "LinearSVC (TF-IDF - ML)",
    "LogisticRegression (FastText - ML)",
    "RandomForestClassifier (TF-IDF - ML)",
]

# =========================================================
# NẠP ARTIFACT (CACHE 1 LẦN)
# =========================================================
@st.cache_resource
def load_assets():
    assets = {}
    assets["le"] = joblib.load(f"{MODEL_DIR}/label_encoder.joblib")
    assets["classes"] = list(assets["le"].classes_)
    assets["svd"] = joblib.load(f"{MODEL_DIR}/tfidf_svd_512.joblib")
    assets["emb_matrix"] = np.load(f"{DATA_DIR}/embedding_matrix.npy")

    # Đọc max_sequence_length từ metadata.json của M04 nếu có
    meta_path = os.path.join(DATA_DIR, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            assets["max_len"] = int(meta.get("max_sequence_length", MAX_LEN))
    else:
        assets["max_len"] = MAX_LEN

    with open(os.path.join(DATA_DIR, "vocabulary.json"), "r", encoding="utf-8") as f:
        assets["vocab"] = json.load(f)

    assets["tfidf_vec"] = joblib.load(os.path.join(DATA_DIR, "tfidf_vectorizer.joblib"))

    # 2 mô hình DL (.keras)
    assets["bilstm"] = tf.keras.models.load_model(f"{MODEL_DIR}/best_bilstm_fasttext.keras")
    assets["mlp"] = tf.keras.models.load_model(f"{MODEL_DIR}/best_dl_tfidf.keras")

    # 3 mô hình ML (.joblib)
    assets["linearsvc"] = joblib.load(f"{MODEL_DIR}/ml_tfidf_linearsvc.joblib")
    assets["logreg"] = joblib.load(f"{MODEL_DIR}/ml_fasttext_logreg.joblib")
    assets["rf"] = joblib.load(f"{MODEL_DIR}/ml_tfidf_rf.joblib")

    metrics_path = f"{MODEL_DIR}/model_metrics_val.csv"
    assets["metrics_df"] = pd.read_csv(metrics_path) if os.path.exists(metrics_path) else None

    kw_path = f"{MODEL_DIR}/top_keywords.json"
    if os.path.exists(kw_path):
        with open(kw_path, "r", encoding="utf-8") as f:
            assets["keywords"] = json.load(f)
    else:
        assets["keywords"] = None

    return assets


# =========================================================
# HÀM TIỀN XỬ LÝ & DỰ ĐOÁN KHỚP M03 + M04
# =========================================================
def preprocess_single_text(text: str, vocab: dict, max_len: int):
    """Chạy đúng pipeline M03 (underthesea, teencode, stopwords, negation)."""
    tokens = tokenize_vietnamese(text)
    processed_text = " ".join(tokens)
    seq = _encode_sequences([tokens], vocab, max_len)
    oov_count = sum(1 for tok in tokens if tok not in vocab)
    return tokens, processed_text, seq, oov_count


def seq_to_l2_mean_emb(seq: np.ndarray, emb_matrix: np.ndarray) -> np.ndarray:
    """Mean-pooling từ embedding_matrix + L2 normalize giống M04."""
    mask = (seq != 0).astype(np.float32)
    length = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
    vectors = emb_matrix[seq] * mask[..., np.newaxis]
    mean_vec = (vectors.sum(axis=1) / length).astype(np.float32)
    return _l2_normalize_sentence_features(mean_vec)


def predict_sentiment(text: str, model_name: str, assets: dict):
    max_len = assets["max_len"]
    tokens, processed_text, seq, oov_count = preprocess_single_text(
        text, assets["vocab"], max_len
    )
    n_tokens = len(tokens)
    is_truncated = n_tokens > max_len
    oov_ratio = (oov_count / n_tokens) if n_tokens > 0 else 1.0

    if model_name == "BiLSTM (FastText - Tốt nhất M06)":
        probs = assets["bilstm"].predict(seq, verbose=0)[0]
    elif model_name == "MLP (TF-IDF SVD-512 - M06)":
        X_tf = assets["tfidf_vec"].transform([processed_text])
        X_svd = assets["svd"].transform(X_tf).astype(np.float32)
        probs = assets["mlp"].predict(X_svd, verbose=0)[0]
    elif model_name == "LinearSVC (TF-IDF - ML)":
        X_tf = assets["tfidf_vec"].transform([processed_text])
        probs = assets["linearsvc"].predict_proba(X_tf)[0]
    elif model_name == "LogisticRegression (FastText - ML)":
        X_ft = seq_to_l2_mean_emb(seq, assets["emb_matrix"])
        probs = assets["logreg"].predict_proba(X_ft)[0]
    else:  # RandomForestClassifier
        X_tf = assets["tfidf_vec"].transform([processed_text])
        probs = assets["rf"].predict_proba(X_tf)[0]

    pred_idx = int(np.argmax(probs))
    pred_label = assets["classes"][pred_idx]
    confidence = float(probs[pred_idx])
    return pred_label, confidence, probs, {
        "processed_text": processed_text,
        "n_tokens": n_tokens,
        "oov_count": oov_count,
        "oov_ratio": oov_ratio,
        "is_truncated": is_truncated,
    }


def get_cskh_action(label: str, confidence: float, neg_threshold: float):
    if label == "negative":
        if confidence >= neg_threshold:
            return "🔴 Ưu tiên cao — Phản hồi ngay", "error", "Mô hình dự đoán tiêu cực với độ tin cậy cao, cần chuyển CSKH xử lý sớm."
        return "🟠 Cần kiểm tra thủ công", "warning", "Có tín hiệu tiêu cực nhưng độ tin cậy dưới ngưỡng ưu tiên cao."
    elif label == "neutral":
        return "🟡 Theo dõi / Ghi nhận góp ý", "info", "Phản hồi trung lập (lớp thiểu số trong dữ liệu), đưa vào danh sách cải tiến sản phẩm."
    else:
        return "🟢 Tích cực — Lưu trữ / Cảm ơn", "success", "Phản hồi tích cực, có thể phản hồi tự động."


# =========================================================
# GIAO DIỆN CHÍNH
# =========================================================
st.title("🏦 Phân tích Cảm xúc Bình luận Ngân hàng số")
st.caption("M08 — Ứng dụng hỗ trợ phân loại ưu tiên CSKH & theo dõi hiệu năng mô hình (FastText & TF-IDF)")

try:
    assets = load_assets()
except Exception as e:
    st.error(f"Lỗi khi nạp mô hình / dữ liệu: {e}")
    st.info("Hãy chắc chắn bạn đã cài `underthesea` và chạy `python train_ml_models.py` trước khi mở ứng dụng.")
    st.stop()

st.sidebar.header("⚙️ Cấu hình")
selected_model = st.sidebar.selectbox("Chọn mô hình dự đoán:", MODEL_OPTIONS, index=0)
neg_threshold = st.sidebar.slider(
    "Ngưỡng tin cậy ưu tiên cao (Negative):",
    min_value=0.50,
    max_value=0.95,
    value=0.80,
    step=0.05,
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Pipeline tiền xử lý (khớp M03 + M04):**\n"
    "- Chuẩn hóa `NFC`, `casefold`, thay URL, sửa `TEENCODE`.\n"
    "- Tách từ tiếng Việt bằng `underthesea`, bỏ `STOPWORDS`, gộp phủ định (`không_tốt`).\n"
    f"- Độ dài tối đa chuỗi FastText: `{assets['max_len']}` từ (`OOV ID = 1`)."
)

tab1, tab2 = st.tabs(["🔎 Tính năng 1: Phân tích tức thời", "📊 Tính năng 2: Thông số mô hình & Từ khóa"])

with tab1:
    st.subheader("Phân tích phản hồi khách hàng & Đề xuất hành động CSKH")
    user_text = st.text_area(
        "Nhập bình luận của khách hàng:",
        value="App chuyển tiền bị lỗi hoài, ko nhận đc mã OTP rất bực mình!",
        height=110,
    )

    if st.button("Phân tích ngay", type="primary"):
        if not user_text.strip():
            st.warning("Vui lòng nhập nội dung bình luận trước khi phân tích.")
        else:
            label, conf, probs, info = predict_sentiment(user_text, selected_model, assets)
            action_text, action_type, action_desc = get_cskh_action(label, conf, neg_threshold)

            if info["n_tokens"] == 0:
                st.warning("⚠️ Sau khi loại stopwords và ký tự đặc biệt, bình luận không còn token hợp lệ nào.")
            elif info["oov_ratio"] == 1.0:
                st.warning("⚠️ Toàn bộ từ sau tiền xử lý đều nằm ngoài từ điển huấn luyện (`OOV = 100%`). Kết quả có thể không đáng tin cậy.")
            elif info["is_truncated"] and "FastText" in selected_model:
                st.info(f"ℹ️ Bình luận dài **{info['n_tokens']} từ**, hệ thống đã tự động cắt lấy **{assets['max_len']} từ đầu** để khớp đầu vào FastText.")

            col1, col2 = st.columns([1.2, 1])
            with col1:
                st.markdown(f"**Mô hình đang dùng:** `{selected_model}`")
                m1, m2 = st.columns(2)
                m1.metric("Nhãn dự đoán", label.upper())
                m2.metric("Độ tin cậy (P_max)", f"{conf * 100:.2f}%")
                st.markdown("**Hành động CSKH đề xuất:**")
                getattr(st, action_type)(f"**{action_text}** — {action_desc}")

            with col2:
                st.markdown("**Xác suất dự đoán theo từng lớp:**")
                prob_df = pd.DataFrame({"Lớp": assets["classes"], "Xác suất": probs}).set_index("Lớp")
                st.bar_chart(prob_df)

            with st.expander("🔍 Xem văn bản sau tiền xử lý (M03)"):
                st.code(info["processed_text"] or "(trống)")
                st.caption(
                    f"Token hợp lệ: {info['n_tokens']} từ | "
                    f"OOV: {info['oov_count']} từ ({info['oov_ratio'] * 100:.1f}%)"
                )

with tab2:
    st.subheader("So sánh hiệu năng mô hình (Tập Validation — 11.710 mẫu)")
    if assets["metrics_df"] is not None:
        df_m = assets["metrics_df"].copy()
        st.dataframe(
            df_m,
            use_container_width=True,
            hide_index=True,
        )

        # Vẽ Grouped Bar Chart bằng Matplotlib OOP
        fig, ax = plt.subplots(figsize=(9, 4.2))
        x = np.arange(len(df_m))
        width = 0.36

        bars_acc = ax.bar(
            x - width / 2,
            df_m["Accuracy"],
            width,
            label="Accuracy",
            color="#94A3B8",  # Xám nền
        )
        bars_f1 = ax.bar(
            x + width / 2,
            df_m["Macro_F1"],
            width,
            label="Macro-F1",
            color="#2563EB",  # Nhấn xanh cho chỉ số chính
        )

        # Hiển thị giá trị trên đỉnh từng cột
        ax.bar_label(bars_acc, fmt="%.3f", padding=3, fontsize=8.5, color="#475569")
        ax.bar_label(bars_f1, fmt="%.3f", padding=3, fontsize=8.5, fontweight="bold", color="#1E3A8A")

        ax.set_xticks(x)
        ax.set_xticklabels(df_m["Model"], rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("So sánh Accuracy và Macro-F1 giữa các mô hình", fontsize=11, fontweight="bold", pad=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", ncol=2)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Chưa có file `model_metrics_val.csv`. Hãy chạy `train_ml_models.py`.")

    st.markdown("---")
    st.subheader("Top 20 từ khóa đặc trưng theo từng nhãn (TF-IDF trung bình)")
    if assets["keywords"] is not None:
        chosen_cls = st.radio("Chọn nhãn để xem từ khóa:", options=assets["classes"], horizontal=True)
        kw_df = pd.DataFrame(assets["keywords"][chosen_cls])
        c1, c2 = st.columns([1, 1.5])
        with c1:
            st.dataframe(kw_df, use_container_width=True, hide_index=True)
        with c2:
            st.bar_chart(kw_df.set_index("keyword")["score"])
    else:
        st.info("Chưa có file `top_keywords.json` (cần `tfidf_vectorizer.joblib` trong `../phuong/data/vectorized/`).")