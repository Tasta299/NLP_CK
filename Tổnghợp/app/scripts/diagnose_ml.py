"""Chẩn đoán ánh xạ nhãn của mô hình ML trên tập test.

Thử 6 hoán vị của 3 nhãn. Hoán vị nào cho Macro-F1 cao nhất là thứ tự
mà mô hình đã dùng khi huấn luyện.

Chạy: cd app && python -m scripts.diagnose_ml
"""
from itertools import permutations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from config import LABELS, VEC_DIR
from services.model_loader import load_ml_models

labels = list(LABELS)
test = np.load(VEC_DIR / "fasttext_test.npz", allow_pickle=True)
lab = np.load(VEC_DIR / "labels_test.npz", allow_pickle=True)
X = test["X_sentence"]
y = lab["labels"].astype(str)

res = load_ml_models()
models, errors = res if isinstance(res, tuple) else (res, {})

for k, m in models.items():
    if m is None:
        print(f"[{k}] không nạp được: {errors.get(k)}")
        continue

    pred_int = m.predict(X).astype(int)
    print(f"\n[{k}] classes_ = {list(m.classes_)}")
    print(f"{'ánh xạ (class 0,1,2 ->)':32s} {'Accuracy':>9s} {'Macro-F1':>9s}")

    best = None
    for perm in permutations(range(3)):
        mapping = [labels[p] for p in perm]
        pred = np.array(mapping)[pred_int]
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, labels=labels, average="macro", zero_division=0)
        print(f"{str(mapping):32s} {acc:9.4f} {f1:9.4f}")
        if best is None or f1 > best[1]:
            best = (mapping, f1)

    print(f"-> ánh xạ tốt nhất cho [{k}]: {best[0]} (Macro-F1 = {best[1]:.4f})")