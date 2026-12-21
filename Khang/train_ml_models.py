import os
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

# Định nghĩa các thư mục cần dùng
MODEL_DIR = CURRENT_DIR / "best_models"
DATA_DIR = PROJECT_ROOT / "phuong" / "data" / "vectorized"

# 1. Nạp dữ liệu từ M04
print("Đang nạp dữ liệu từ", DATA_DIR)
# Load file model an toàn
le_path = os.path.join(MODEL_DIR, "label_encoder.joblib")
le = joblib.load(le_path)
class_names = list(le.classes_)  # ['negative', 'neutral', 'positive']

y_train = le.transform(np.load(f"{DATA_DIR}/labels_train.npz", allow_pickle=True)["labels"])
y_val = le.transform(np.load(f"{DATA_DIR}/labels_validation.npz", allow_pickle=True)["labels"])

X_train_tfidf = load_npz(f"{DATA_DIR}/tfidf_train.npz")
X_val_tfidf = load_npz(f"{DATA_DIR}/tfidf_validation.npz")

# Vector FastText (mean pooling từ sequence + embedding_matrix để khớp với 3_ML.ipynb)
ft_train_seq = np.load(f"{DATA_DIR}/fasttext_train.npz")["X_sequences"]
ft_val_seq = np.load(f"{DATA_DIR}/fasttext_validation.npz")["X_sequences"]
emb_matrix = np.load(f"{DATA_DIR}/embedding_matrix.npy")

X_train_ft = np.load(f"{DATA_DIR}/fasttext_train.npz")["X_sentence"]
X_val_ft = np.load(f"{DATA_DIR}/fasttext_validation.npz")["X_sentence"]

# 2. Huấn luyện 3 mô hình Học máy mặc định (theo Macro-F1 cao nhất)
results = []

def evaluate_and_record(name, vec_name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, f1_per_class, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    results.append({
        "Model": name,
        "Representation": vec_name,
        "Accuracy": round(float(acc), 4),
        "Precision": round(float(prec), 4),
        "Recall": round(float(rec), 4),
        "Macro_F1": round(float(f1), 4),
        "F1_negative": round(float(f1_per_class[0]), 4),
        "F1_neutral": round(float(f1_per_class[1]), 4),
        "F1_positive": round(float(f1_per_class[2]), 4),
    })
    print(f"  -> {name} ({vec_name}): Macro-F1 = {f1:.4f} | Acc = {acc:.4f}")

# (a) TF-IDF + LinearSVC (bọc CalibratedClassifierCV để có predict_proba đồng nhất)
print("\n[1/3] Huấn luyện TF-IDF + LinearSVC (Calibrated)...")
svc_base = LinearSVC(random_state=42)
svc_model = CalibratedClassifierCV(svc_base, cv=3)
svc_model.fit(X_train_tfidf, y_train)
evaluate_and_record("LinearSVC (Calibrated)", "TF-IDF", y_val, svc_model.predict(X_val_tfidf))
joblib.dump(svc_model, f"{MODEL_DIR}/ml_tfidf_linearsvc.joblib")

# (b) FastText + LogisticRegression
print("\n[2/3] Huấn luyện FastText + LogisticRegression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_ft, y_train)
evaluate_and_record("LogisticRegression", "FastText", y_val, lr_model.predict(X_val_ft))
joblib.dump(lr_model, f"{MODEL_DIR}/ml_fasttext_logreg.joblib")

# (c) TF-IDF + RandomForestClassifier
print("\n[3/3] Huấn luyện TF-IDF + RandomForestClassifier...")
rf_model = RandomForestClassifier(random_state=42, n_jobs=-1)
rf_model.fit(X_train_tfidf, y_train)
evaluate_and_record("RandomForestClassifier", "TF-IDF", y_val, rf_model.predict(X_val_tfidf))
joblib.dump(rf_model, f"{MODEL_DIR}/ml_tfidf_rf.joblib")

# Lưu bảng kết quả tổng hợp (kèm số liệu Validation M06 để hiển thị ở Tab 2)
results.extend([
    {
        "Model": "BiLSTM (128u, frozen, alpha=0.25)",
        "Representation": "FastText",
        "Accuracy": 0.9478,
        "Precision": 0.8355,
        "Recall": 0.8499,
        "Macro_F1": 0.8423,
        "F1_negative": None,
        "F1_neutral": 0.6230,
        "F1_positive": None,
    },
    {
        "Model": "MLP (512u, SVD-512, alpha=0.5)",
        "Representation": "TF-IDF (SVD-512)",
        "Accuracy": 0.9195,
        "Precision": 0.7703,
        "Recall": 0.8145,
        "Macro_F1": 0.7871,
        "F1_negative": None,
        "F1_neutral": 0.5151,
        "F1_positive": None,
    },
])
df_metrics = pd.DataFrame(results).sort_values("Macro_F1", ascending=False)
df_metrics.to_csv(f"{MODEL_DIR}/model_metrics_val.csv", index=False)
print("\nĐã lưu bảng thông số ->", f"{MODEL_DIR}/model_metrics_val.csv")

# 3. Trích xuất Top 20 từ khóa TF-IDF trung bình cao nhất theo từng lớp (cho Tab 2)
tfidf_vec_path = None
for fname in ["tfidf_vectorizer.joblib", "tfidf_vectorizer.pkl"]:
    fpath = os.path.join(DATA_DIR, fname)
    if os.path.exists(fpath):
        tfidf_vec_path = fpath
        break

if tfidf_vec_path:
    print(f"\nĐang trích xuất từ khóa nổi bật từ {tfidf_vec_path}...")
    vectorizer = joblib.load(tfidf_vec_path)
    feature_names = np.array(vectorizer.get_feature_names_out())
    top_keywords = {}
    for idx, cls in enumerate(class_names):
        cls_mask = (y_train == idx)
        mean_tfidf = np.asarray(X_train_tfidf[cls_mask].mean(axis=0)).ravel()
        top_idx = np.argsort(mean_tfidf)[::-1][:20]
        top_keywords[cls] = [
            {"keyword": str(feature_names[i]), "score": round(float(mean_tfidf[i]), 5)}
            for i in top_idx
        ]
    with open(f"{MODEL_DIR}/top_keywords.json", "w", encoding="utf-8") as f:
        json.dump(top_keywords, f, ensure_ascii=False, indent=2)
    print("Đã lưu từ khóa ->", f"{MODEL_DIR}/top_keywords.json")
else:
    print("\n[Lưu ý] Không tìm thấy tfidf_vectorizer.joblib/.pkl trong", DATA_DIR)

print("\nHoàn tất! Giờ bạn có thể chạy: streamlit run app.py")