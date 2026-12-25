"""Chạy một lần: dự đoán 4 mô hình trên toàn bộ reviews và ghi cache parquet.

Dùng X_sentence và X_sequences đã sinh ở M04, nên khớp với lúc huấn luyện.
Chạy: cd "Tổnghợp\app"; py -3.12 -m scripts.precompute_predictions; cd ..\..
"""
import numpy as np
import pandas as pd

from config import VEC_DIR, CACHE_DIR, PREDICTIONS_PATH
from services.model_loader import load_label_classes, load_ml_models, load_bilstm

SPLITS = ("train", "validation", "test")
ML_CLASSES_MAP = {
    "logreg": np.array(["neutral", "negative", "positive"]),
    "svm": np.array(["neutral", "negative", "positive"]),
    "rf": np.array(["negative", "neutral", "positive"]),
}


def main():
    classes = np.array(load_label_classes())
    ml = load_ml_models()
    bilstm = load_bilstm()

    frames = []
    for split in SPLITS:
        data = np.load(VEC_DIR / f"fasttext_{split}.npz", allow_pickle=True)
        X_sent, X_seq = data["X_sentence"], data["X_sequences"]
        out = pd.DataFrame({"review_id": data["review_ids"].astype(str), "split": split})

        for key, model in ml.items():
            if model is None:
                continue
            probs = model.predict_proba(X_sent)
            model_classes = ML_CLASSES_MAP.get(key, classes)
            out[f"{key}_pred"] = model_classes[probs.argmax(1)]
            out[f"{key}_conf"] = probs.max(1)

        probs = bilstm.predict(X_seq, batch_size=1024, verbose=0)
        out["bilstm_pred"] = classes[probs.argmax(1)]
        out["bilstm_conf"] = probs.max(1)

        frames.append(out)
        print(f"{split}: {len(out)} dòng")

    df = pd.concat(frames, ignore_index=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PREDICTIONS_PATH, index=False)
    print("Đã ghi", PREDICTIONS_PATH, df.shape)


if __name__ == "__main__":
    main()
