"""Đánh giá mô hình trên tập Test và đối chiếu dự đoán. Không import streamlit."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import LABELS, MODEL_KEYS, MODEL_NAMES

METRIC_NAMES = [
    "Accuracy",
    "Precision (macro)",
    "Recall (macro)",
    "Macro-F1",
    "Weighted-F1",
]
LABEL_LIST = list(LABELS)


def available_models(pred: pd.DataFrame) -> list[str]:
    return [k for k in MODEL_KEYS if f"{k}_pred" in pred.columns]


def test_frame(pred: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    """Dự đoán của các review thuộc split test, kèm nhãn tham chiếu label_llm."""
    lab = reviews[["review_id", "sentiment"]].drop_duplicates("review_id")
    merged = pred.merge(lab, on="review_id", how="inner")
    return merged[merged["split"].eq("test")].copy()


def _scores(y, p) -> dict:
    return {
        "Accuracy": accuracy_score(y, p),
        "Precision (macro)": precision_score(y, p, labels=LABEL_LIST, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y, p, labels=LABEL_LIST, average="macro", zero_division=0),
        "Macro-F1": f1_score(y, p, labels=LABEL_LIST, average="macro", zero_division=0),
        "Weighted-F1": f1_score(y, p, labels=LABEL_LIST, average="weighted", zero_division=0),
    }


def metrics_table(t: pd.DataFrame, keys=MODEL_KEYS) -> pd.DataFrame:
    """Một dòng cho mỗi mô hình. Mô hình thiếu artifact ghi None, không bịa số."""
    rows = {}
    for k in keys:
        col = f"{k}_pred"
        if col not in t.columns or t.empty:
            rows[MODEL_NAMES[k]] = {m: None for m in METRIC_NAMES}
        else:
            rows[MODEL_NAMES[k]] = _scores(t["sentiment"], t[col])
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "Model"
    return out


def per_class_f1(t: pd.DataFrame, keys=MODEL_KEYS) -> pd.DataFrame:
    rows = {}
    for k in keys:
        col = f"{k}_pred"
        if col not in t.columns or t.empty:
            continue
        f = f1_score(t["sentiment"], t[col], labels=LABEL_LIST, average=None, zero_division=0)
        rows[MODEL_NAMES[k]] = dict(zip(LABEL_LIST, f))
    return pd.DataFrame.from_dict(rows, orient="index")


def confusion(t: pd.DataFrame, key: str):
    return confusion_matrix(t["sentiment"], t[f"{key}_pred"], labels=LABEL_LIST)


def prediction_row(pred: pd.DataFrame | None, review_id: str) -> dict | None:
    if pred is None:
        return None
    r = pred.loc[pred["review_id"].eq(review_id)]
    if r.empty:
        return None
    r = r.iloc[0]
    return {k: r.get(f"{k}_pred") for k in MODEL_KEYS}


def disagreement(pred: pd.DataFrame | None, reviews: pd.DataFrame, split: str | None = None):
    """Chỉ tính trên review có đủ dự đoán của cả bốn mô hình.

    Trả về (DataFrame, None) nếu hợp lệ, hoặc (None, thông báo lỗi).
    """
    if pred is None:
        return None, "Chưa có cache dự đoán."
    missing = [MODEL_NAMES[k] for k in MODEL_KEYS if f"{k}_pred" not in pred.columns]
    if missing:
        return None, (
            f"Chưa thể tính bất đồng: thiếu dự đoán của {', '.join(missing)}. "
            "Chỉ tính trên review có đủ dự đoán của cả bốn mô hình."
        )
    cols = [f"{k}_pred" for k in MODEL_KEYS]
    d = pred.dropna(subset=cols)
    if split and split != "all":
        d = d[d["split"].eq(split)]
    d = d.assign(n_distinct=d[cols].nunique(axis=1))
    d = d.assign(agree=d["n_distinct"].eq(1))
    d = d.merge(
        reviews[["review_id", "review_text", "sentiment", "star"]].rename(columns={"sentiment": "label_ref"}),
        on="review_id",
        how="left",
    )
    return d, None