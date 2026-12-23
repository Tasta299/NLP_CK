"""Kiểm chứng pipeline suy luận Demo với dữ liệu đã lưu.

Chạy: cd app && python -m scripts.check_demo_pipeline
"""
import numpy as np

from services.data_loader import load_predictions, load_reviews
from services.prediction_service import predict_texts
from preprocess_reviews import tokenize_vietnamese  # đã thêm PHUONG_DIR vào sys.path

df = load_reviews()
pred = load_predictions()
assert pred is not None, "Chưa có predictions.parquet"

sample = df[df["split"].eq("test")].sample(300, random_state=7)
texts = sample["review_text"].fillna("").tolist()

# 1) Tokenize có khớp processed_text đã lưu không?
tok_match = []
for txt, saved in zip(texts, sample["processed_text"].fillna("")):
    toks = tokenize_vietnamese(txt) if txt.strip() else []
    tok_match.append(" ".join(toks) == str(saved))
print(f"Tokenize khớp processed_text: {np.mean(tok_match) * 100:.1f}%")

# 2) Nhãn dự đoán có khớp cache đã lưu không?
keys = ["logreg", "svm", "bilstm"]
res = predict_texts(texts, keys)
cache = (
    pred[pred["split"].eq("test")]
    .drop_duplicates("review_id")
    .set_index("review_id")
)
ids = sample["review_id"].astype(str).tolist()
for k in keys:
    agree, total = 0, 0
    for rid, r in zip(ids, res):
        if r is None or rid not in cache.index or k not in r["label"]:
            continue
        total += 1
        agree += int(r["label"][k] == cache.loc[rid, f"{k}_pred"])
    print(f"{k:8s}: khớp {agree}/{total} ({agree / max(total, 1) * 100:.1f}%)")

oov = [r["oov_ratio"] for r in res if r is not None]
print(f"OOV trung bình: {np.mean(oov) * 100:.2f}% token; câu có OOV: {np.mean([o > 0 for o in oov]) * 100:.1f}%")

print("\nDiễn giải:")
print("- BiLSTM dùng X_sequences nên kỳ vọng khớp ~100%. Nếu thấp, kiểm tra tiền xử lý.")
print("- LR/SVM dùng X_sentence. Với token OOV, pipeline mới dùng vector fallback, còn lúc train dùng vector subword gensim, nên có thể lệch. Mức lệch phụ thuộc tỉ lệ câu có OOV ở trên.")