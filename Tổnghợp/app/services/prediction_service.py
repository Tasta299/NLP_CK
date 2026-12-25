"""Pipeline suy luận cho Demo. Tái sử dụng tiền xử lý của phuong/ và vector hoá khớp với M04.

Không viết lại logic tiền xử lý. Vector hoá: X_sentence = trung bình embedding + L2;
X_sequences = id token, cắt 31, OOV -> id 1 (giống vectorize_reviews.py).
"""
import sys

import numpy as np
import streamlit as st

from config import PHUONG_DIR, MAX_SEQ_LEN
from services.model_loader import (
    load_bilstm,
    load_embedding_and_vocab,
    load_label_classes,
    load_ml_models,
)

if str(PHUONG_DIR) not in sys.path:
    sys.path.insert(0, str(PHUONG_DIR))
from preprocess_reviews import tokenize_vietnamese  # noqa: E402


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_engine() -> dict:
    emb, vocab = load_embedding_and_vocab()
    return {
        "classes": load_label_classes(),
        "ml": load_ml_models(),
        "bilstm": load_bilstm(),
        "emb": emb,
        "vocab": vocab,
    }


def _vector_batch(token_lists, emb, vocab):
    dim = emb.shape[1]
    X = np.zeros((len(token_lists), dim), dtype=np.float32)
    oov = np.zeros(len(token_lists), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        ids = [vocab.get(t) for t in toks]
        unknown = sum(1 for x in ids if x is None)
        rows = emb[[1 if x is None else x for x in ids]]
        v = rows.mean(axis=0).astype(np.float32)
        n = np.linalg.norm(v)
        if n > 0:
            v = v / n
        X[i] = v
        oov[i] = unknown / len(toks)
    return X, oov


def _sequence_batch(token_lists, vocab):
    S = np.zeros((len(token_lists), MAX_SEQ_LEN), dtype=np.int32)
    for i, toks in enumerate(token_lists):
        ids = [vocab.get(t, 1) for t in toks[:MAX_SEQ_LEN]]
        S[i, : len(ids)] = ids
    return S


def predict_texts(texts, keys) -> list:
    """Dự đoán cho danh sách văn bản.

    Trả về list cùng độ dài với texts. Phần tử là None nếu văn bản không còn token
    sau tiền xử lý. Nếu một mô hình không có artifact thì khoá của nó không xuất hiện.
    """
    e = get_engine()
    classes = e["classes"]

    token_lists = [
        tokenize_vietnamese(t) if isinstance(t, str) and t.strip() else []
        for t in texts
    ]
    results = [None] * len(texts)
    valid = [i for i, toks in enumerate(token_lists) if toks]
    if not valid:
        return results

    vt = [token_lists[i] for i in valid]
    X, oov = _vector_batch(vt, e["emb"], e["vocab"])
    S = _sequence_batch(vt, e["vocab"])

    for j, i in enumerate(valid):
        results[i] = {
            "tokens": token_lists[i],
            "oov_ratio": float(oov[j]),
            "truncated": len(token_lists[i]) > MAX_SEQ_LEN,
            "label": {},
            "conf": {},
            "probs": {},
        }

    ml_classes_map = {
        "logreg": ["neutral", "negative", "positive"],
        "svm": ["neutral", "negative", "positive"],
        "rf": ["negative", "neutral", "positive"],
    }

    for k in keys:
        if k == "bilstm":
            P = e["bilstm"].predict(S, batch_size=512, verbose=0)
            model_classes = classes
        else:
            model = e["ml"].get(k)
            if model is None:
                continue
            P = model.predict_proba(X)
            model_classes = ml_classes_map.get(k, classes)
        for j, i in enumerate(valid):
            p = P[j]
            idx = int(np.argmax(p))
            results[i]["label"][k] = str(model_classes[idx])
            results[i]["conf"][k] = float(p[idx])
            results[i]["probs"][k] = {str(c): float(x) for c, x in zip(model_classes, p)}
    return results