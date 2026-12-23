"""Kiểm tra Review Explorer: số mẫu Test, metric, bộ lọc AND.

Chạy: cd app && python -m scripts.check_explorer
"""
from config import MODEL_KEYS, MODEL_NAMES
from services import analytics as an
from services import model_eval as me
from services.data_loader import load_predictions, load_reviews

df = load_reviews()
pred = load_predictions()
assert pred is not None, "Chưa có predictions.parquet. Chạy precompute_predictions trước."

tf = me.test_frame(pred, df)
print("Số mẫu Test:", len(tf), "(kỳ vọng 11711)")
assert len(tf) == 11711, "Số mẫu Test không khớp"

models = me.available_models(pred)
print("Mô hình có dự đoán:", [MODEL_NAMES[k] for k in models])
print("\nMetric trên Test:")
print(me.metrics_table(tf, MODEL_KEYS).round(4).to_string())

print("\nF1 theo lớp:")
print(me.per_class_f1(tf, MODEL_KEYS).round(4).to_string())

# Kiểm tra bộ lọc AND: Bank = MB Bank, Negative, Star 1
sub = an.filter_reviews(df, bank="MB Bank", sentiment="negative", stars=[1])
ok = (sub["bank"].eq("MB Bank") & sub["sentiment"].eq("negative") & sub["star"].round().eq(1)).all()
print(f"\nAND filter MB Bank + negative + 1★: {len(sub):,} dòng, đúng điều kiện = {ok}")
assert ok or sub.empty

dis, err = me.disagreement(pred, df, "test")
print("\nBất đồng:", "không tính được" if err else f"{len(dis):,} review đủ 4 mô hình")
if err:
    print("  Lý do:", err)

print("\nOK")