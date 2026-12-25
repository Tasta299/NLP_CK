"""Nạp artifact đã huấn luyện từ Khang/best_models. Không train lại."""
import json

import joblib
import numpy as np

from config import MODEL_DIR, VEC_DIR, LABELS


def load_label_classes() -> np.ndarray:
    classes = tuple(joblib.load(MODEL_DIR / "label_encoder.joblib").classes_)
    if classes != LABELS:
        raise ValueError(f"Thứ tự nhãn bất thường: {classes}")
    return np.array(classes)


def load_ml_models() -> dict:
    models = {
        "logreg": joblib.load(MODEL_DIR / "ml_fasttext_logreg.joblib"),
        "svm": joblib.load(MODEL_DIR / "ml_fasttext_linearsvc.joblib"),
        "rf": None,  # chưa có artifact, xem 04_quyet_dinh.md
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    rf_path = MODEL_DIR / "ml_fasttext_rf.joblib"
    if not rf_path.exists():
        import gdown
        gdown.download(id="1nGgrYX47rriXh911FDAVvLkRhycDKd29", output=str(rf_path), quiet=False)

    if rf_path.exists():
        models["rf"] = joblib.load(rf_path)
    return models


def load_bilstm():
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_DIR / "best_bilstm_fasttext.keras", compile=False)


def load_embedding_and_vocab():
    emb = np.load(VEC_DIR / "embedding_matrix.npy")
    vocab = json.loads((VEC_DIR / "vocabulary.json").read_text(encoding="utf-8"))
    return emb, vocab
