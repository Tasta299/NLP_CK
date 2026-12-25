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
from collections import Counter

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

# =========================================================
# CSS TÙY CHỈNH CHO GIAO DIỆN CHUYÊN NGHIỆP
# =========================================================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }
    .hero-header {
        background: linear-gradient(90deg, #F8FAFC 0%, #EFF6FF 100%);
        border-left: 5px solid #2563EB;
        border-radius: 8px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1.2rem;
    }
    .hero-header h1 {
        margin: 0;
        font-size: 1.75rem;
        color: #0F172A;
    }
    .hero-header p {
        margin: 0.3rem 0 0 0;
        color: #475569;
        font-size: 0.95rem;
    }
    .result-banner {
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.9rem;
        border: 1px solid transparent;
    }
    .banner-negative {
        background-color: #FEF2F2;
        border-color: #FECACA;
        color: #991B1B;
    }
    .banner-neutral {
        background-color: #FFFBEB;
        border-color: #FDE68A;
        color: #92400E;
    }
    .banner-positive {
        background-color: #ECFDF5;
        border-color: #A7F3D0;
        color: #065F46;
    }
    .banner-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.85;
        margin-bottom: 0.15rem;
    }
    .banner-value {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }
    .banner-sub {
        font-size: 0.88rem;
        margin-top: 0.25rem;
        opacity: 0.9;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_OPTIONS = [
    "BiLSTM (FastText - DL)",
    "LinearSVC (FastText - ML)",
    "LogisticRegression (FastText - ML)",
    "RandomForestClassifier (FastText - ML)",
]
MODEL_METRIC_KEYS = {
    "BiLSTM (FastText - DL)": "bilstm",
    "LinearSVC (FastText - ML)": "linearsvc",
    "LogisticRegression (FastText - ML)": "logisticregression",
    "RandomForestClassifier (FastText - ML)": "randomforest",
}

CLASS_COLORS = {
    "negative": "#DC2626",
    "neutral": "#D97706",
    "positive": "#059669",
}


# =========================================================
# NẠP ARTIFACT (CACHE 1 LẦN)
# =========================================================
@st.cache_resource
def load_assets():
    assets = {}
    assets["le"] = joblib.load(f"{MODEL_DIR}/label_encoder.joblib")
    assets["classes"] = list(assets["le"].classes_)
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

    # 1 mô hình DL (.keras)
    assets["bilstm"] = tf.keras.models.load_model(f"{MODEL_DIR}/best_bilstm_fasttext.keras")

    # 3 mô hình ML (.joblib)
    assets["linearsvc"] = joblib.load(f"{MODEL_DIR}/ml_fasttext_linearsvc.joblib")
    assets["logreg"] = joblib.load(f"{MODEL_DIR}/ml_fasttext_logreg.joblib")
    assets["rf"] = joblib.load(f"{MODEL_DIR}/ml_fasttext_rf.joblib")

    metrics_path = f"{MODEL_DIR}/model_metrics_val.csv"
    assets["metrics_df"] = pd.read_csv(metrics_path) if os.path.exists(metrics_path) else None

    return assets

def get_macro_f1_lookup(metrics_df: pd.DataFrame | None) -> dict:
    """Lấy điểm Macro-F1 từ bảng Tab 2 cho từng mô hình trong MODEL_OPTIONS."""
    lookup = {}
    for m_name in MODEL_OPTIONS:
        lookup[m_name] = None
        if metrics_df is None or "Model" not in metrics_df.columns or "Macro_F1" not in metrics_df.columns:
            continue
        key = MODEL_METRIC_KEYS[m_name]
        matched = metrics_df[metrics_df["Model"].astype(str).str.lower().str.contains(key, na=False)]
        if not matched.empty:
            lookup[m_name] = float(matched.iloc[0]["Macro_F1"])
    return lookup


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


def predict_all_models(text: str, assets: dict, f1_lookup: dict):
    """Chạy cả 4 mô hình trên cùng 1 bình luận và tổng hợp bằng Majority Voting + tie-break theo Macro-F1."""
    max_len = assets["max_len"]
    tokens, processed_text, seq, oov_count = preprocess_single_text(
        text, assets["vocab"], max_len
    )
    n_tokens = len(tokens)
    is_truncated = n_tokens > max_len
    oov_ratio = (oov_count / n_tokens) if n_tokens > 0 else 1.0

    X_ft = seq_to_l2_mean_emb(seq, assets["emb_matrix"])

    model_probs = {
        "BiLSTM (FastText - DL)": assets["bilstm"].predict(seq, verbose=0)[0],
        "LinearSVC (FastText - ML)": assets["linearsvc"].predict_proba(X_ft)[0],
        "LogisticRegression (FastText - ML)": assets["logreg"].predict_proba(X_ft)[0],
        "RandomForestClassifier (FastText - ML)": assets["rf"].predict_proba(X_ft)[0],
    }

    rows = []
    for m_name in MODEL_OPTIONS:
        probs = model_probs[m_name]
        pred_idx = int(np.argmax(probs))
        pred_label = assets["classes"][pred_idx]
        conf = float(probs[pred_idx])
        macro_f1 = f1_lookup.get(m_name)
        rows.append({
            "Mô hình": m_name,
            "Nhãn dự đoán": pred_label.upper(),
            "raw_label": pred_label,
            "Macro-F1": round(macro_f1, 4) if macro_f1 is not None else None,
            "conf": conf,
            "probs": probs,
        })

    label_counts = Counter(r["raw_label"] for r in rows)
    max_votes = max(label_counts.values())
    tied_labels = [lbl for lbl, cnt in label_counts.items() if cnt == max_votes]

    if len(tied_labels) == 1:
        final_label = tied_labels[0]
        decision_reason = f"Đa số phiếu ({max_votes}/{len(rows)} mô hình đồng thuận)"
    else:
        candidates = [r for r in rows if r["raw_label"] in tied_labels]
        best_candidate = max(
            candidates,
            key=lambda r: (r["Macro-F1"] if r["Macro-F1"] is not None else -1.0, r["conf"]),
        )
        final_label = best_candidate["raw_label"]
        decision_reason = (
            f"Hòa phiếu ({max_votes}/{len(rows)}), ưu tiên mô hình có Macro-F1 cao nhất: "
            f"{best_candidate['Mô hình']}"
        )

    supporting_confs = [r["conf"] for r in rows if r["raw_label"] == final_label]
    final_conf = float(np.mean(supporting_confs))

    info = {
        "processed_text": processed_text,
        "n_tokens": n_tokens,
        "oov_count": oov_count,
        "oov_ratio": oov_ratio,
        "is_truncated": is_truncated,
        "decision_reason": decision_reason,
        "label_counts": dict(label_counts),
    }
    return final_label, final_conf, rows, info


# =========================================================
# HÀM VẼ BIỂU ĐỒ (MATPLOTLIB OO API)
# =========================================================
def plot_model_probabilities(rows: list, classes: list):
    """Biểu đồ cột nhóm ngang thể hiện xác suất 3 lớp của cả 4 mô hình."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(rows))
    bar_h = 0.25

    for idx, cls in enumerate(classes):
        vals = [float(r["probs"][idx]) * 100 for r in rows]
        offset = (idx - 1) * bar_h
        bars = ax.barh(
            y + offset,
            vals,
            height=bar_h,
            label=cls.upper(),
            color=CLASS_COLORS.get(cls, "#64748B"),
            alpha=0.9,
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=7.5, color="#334155")

    ax.set_yticks(y)
    ax.set_yticklabels([r["Mô hình"].replace(" (FastText - ", "\n(") for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Xác suất dự đoán (%)", fontsize=9)
    ax.set_title("Phân phối xác suất 3 lớp cảm xúc theo từng mô hình", fontsize=10.5, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_vote_distribution(label_counts: dict, classes: list):
    """Biểu đồ thanh ngang tóm tắt số phiếu đồng thuận giữa 4 mô hình."""
    fig, ax = plt.subplots(figsize=(4.8, 1.55))
    total = sum(label_counts.values())
    left = 0

    for cls in classes:
        cnt = label_counts.get(cls, 0)
        if cnt > 0:
            ax.barh(
                [0],
                [cnt],
                left=left,
                height=0.5,
                color=CLASS_COLORS.get(cls, "#64748B"),
                edgecolor="white",
                linewidth=1.5,
            )
            ax.text(
                left + cnt / 2,
                0,
                f"{cls.upper()}\n{cnt}/{total}",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=8.5,
            )
            left += cnt

    ax.set_xlim(0, total)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    ax.set_title("Tỷ lệ đồng thuận (Majority Voting)", fontsize=10, fontweight="bold", pad=6)
    plt.tight_layout()
    return fig


# =========================================================
# GIAO DIỆN CHÍNH
# =========================================================
st.markdown(
    """
    <div class="hero-header">
        <h1>🏦 Phân tích cảm xúc bình luận ngân hàng số</h1>
        <p>Thực hiện dự đoán đồng thời trên 4 mô hình (BiLSTM &amp; 3 mô hình Học máy trên biểu diễn FastText)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    assets = load_assets()
except Exception as e:
    st.error(f"Lỗi khi nạp mô hình / dữ liệu: {e}")
    st.info("Hãy chắc chắn bạn đã cài `underthesea` và chạy `python train_ml_models.py` trước khi mở ứng dụng.")
    st.stop()

f1_lookup = get_macro_f1_lookup(assets["metrics_df"])

tab1, tab2 = st.tabs(["🔎 Phân tích tức thời", "📊 So sánh mô hình trên Validation"])

# ---------------------------------------------------------
# TAB 1: PHÂN TÍCH TỨC THỜI
# ---------------------------------------------------------
with tab1:
    st.subheader("Phân tích phản hồi khách hàng")
    user_text = st.text_area(
        "Nhập bình luận của khách hàng:",
        value="App chuyển tiền bị lỗi hoài, ko nhận đc mã OTP rất bực mình!",
        height=110,
        placeholder="Ví dụ: Giao diện dễ dùng, chuyển khoản nhanh nhưng thỉnh thoảng bị văng app...",
    )
    st.caption(
        f"Lưu ý: Số từ tối đa sau tiền xử lý là **{assets['max_len']} từ** "
        "(các bình luận dài hơn sẽ tự động được cắt lấy phần đầu để khớp đầu vào mô hình)."
    )

    if st.button("Phân tích ngay", type="primary"):
        if not user_text.strip():
            st.warning("Vui lòng nhập bình luận trước khi phân tích.")
        else:
            with st.spinner("Đang tiền xử lý và chạy đồng thời 4 mô hình..."):
                final_label, final_conf, rows, info = predict_all_models(user_text, assets, f1_lookup)

            if info["n_tokens"] == 0:
                st.warning("⚠️ Sau khi loại stopwords và ký tự đặc biệt, bình luận không còn token hợp lệ nào.")
            elif info["oov_ratio"] == 1.0:
                st.warning("⚠️ Toàn bộ từ sau tiền xử lý đều nằm ngoài từ điển huấn luyện (`OOV = 100%`). Kết quả có thể không đáng tin cậy.")
            elif info["is_truncated"]:
                st.info(f"ℹ️ Bình luận dài **{info['n_tokens']} từ**, hệ thống đã tự động cắt lấy **{assets['max_len']} từ đầu** để khớp đầu vào FastText.")

            with st.expander("🔍 Xem văn bản sau tiền xử lý (M03)"):
                st.code(info["processed_text"] or "(trống)")
                st.caption(
                    f"Token hợp lệ: **{info['n_tokens']}** từ | "
                    f"Từ ngoài từ điển (OOV): **{info['oov_count']}** từ (**{info['oov_ratio'] * 100:.1f}%**)"
                )

            # Banner kết quả tổng hợp nổi bật
            banner_cls = f"banner-{final_label}"
            st.markdown(
                f"""
                <div class="result-banner {banner_cls}">
                    <div class="banner-label">Nhãn cảm xúc chốt cuối cùng</div>
                    <div class="banner-value">{final_label.upper()}</div>
                    <div class="banner-sub">{info['decision_reason']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Hàng KPI tóm tắt + Biểu đồ tỷ lệ bỏ phiếu
            kpi_col, vote_col = st.columns([1.15, 1])
            with kpi_col:
                m1, m2 = st.columns(2)
                m1.metric("Độ tin cậy TB", f"{final_conf * 100:.2f}%")
                m2.metric("Số token / OOV", f"{info['n_tokens']} / {info['oov_count']}")
            with vote_col:
                fig_vote = plot_vote_distribution(info["label_counts"], assets["classes"])
                st.pyplot(fig_vote)
                plt.close(fig_vote)

            st.markdown("---")

            # Bảng tổng hợp 4 mô hình + Biểu đồ xác suất 3 lớp
            left_col, right_col = st.columns([1, 1.35])
            with left_col:
                st.markdown("**Dự đoán từ 4 mô hình:**")
                summary_df = pd.DataFrame([
                    {
                        "Mô hình": r["Mô hình"],
                        "Nhãn dự đoán": r["Nhãn dự đoán"],
                        "Xác suất": f"{r['conf'] * 100:.1f}%",
                        "Macro-F1": f"{r['Macro-F1']:.4f}" if r["Macro-F1"] is not None else "N/A",
                    }
                    for r in rows
                ])
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

            with right_col:
                fig_prob = plot_model_probabilities(rows, assets["classes"])
                st.pyplot(fig_prob)
                plt.close(fig_prob)

# ---------------------------------------------------------
# TAB 2: SO SÁNH MÔ HÌNH TRÊN VALIDATION
# ---------------------------------------------------------
with tab2:
    st.subheader("So sánh hiệu năng (Tập Validation — 11.710 mẫu)")
    if assets["metrics_df"] is not None:
        df_m = assets["metrics_df"].copy()

        # Tô nổi bật hàng tốt nhất bằng background gradient nhẹ
        best_idx = df_m["Macro_F1"].idxmax()
        best_row = df_m.loc[best_idx]

        k1, k2, k3 = st.columns(3)
        k1.metric("Mô hình tốt nhất", "BiLSTM (128u, frozen")
        k2.metric("Macro-F1 cao nhất", f"{best_row['Macro_F1']:.4f}")
        k3.metric("Accuracy tương ứng", f"{best_row['Accuracy']:.4f}")

        st.markdown("")
        styled_df = (
            df_m.style
            .format(subset=["Accuracy", "Macro_F1"], formatter="{:.4f}")
            .background_gradient(subset=["Macro_F1"], cmap="Blues")
        )
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        # Vẽ Grouped Bar Chart nhấn mạnh mô hình tốt nhất (Start with Grey)
        fig, ax = plt.subplots(figsize=(9, 4.3))
        x = np.arange(len(df_m))
        width = 0.36

        f1_colors = [
            "#2563EB" if i == best_idx else "#93C5FD"
            for i in df_m.index
        ]

        bars_acc = ax.bar(
            x - width / 2,
            df_m["Accuracy"],
            width,
            label="Accuracy",
            color="#CBD5E1",
        )
        bars_f1 = ax.bar(
            x + width / 2,
            df_m["Macro_F1"],
            width,
            label="Macro-F1 (nhấn xanh = cao nhất)",
            color=f1_colors,
        )

        ax.bar_label(bars_acc, fmt="%.3f", padding=3, fontsize=8.5, color="#475569")
        ax.bar_label(bars_f1, fmt="%.3f", padding=3, fontsize=8.5, fontweight="bold", color="#1E3A8A")

        ax.set_xticks(x)
        ax.set_xticklabels(df_m["Model"], rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, 1.10)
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