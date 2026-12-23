"""Kiểm tra nhanh tổng hợp Bank Analysis.

Chạy: cd app && python -m scripts.check_bank_analytics
"""
from config import LABELS
from services import analytics as an
from services import bank_analytics as ba
from services.data_loader import load_reviews

df = load_reviews()
banks = sorted(df["bank"].unique())

per_bank = an.bank_stats(df, banks)
print("Tổng reviews theo ngân hàng:", int(per_bank["total"].sum()), "| toàn bộ:", len(df))
assert int(per_bank["total"].sum()) == len(df), "Tổng theo ngân hàng không khớp"

for b in banks:
    sub = df[df["bank"].eq(b)]
    assert sub["sentiment"].isin(LABELS).all(), f"Nhãn lạ ở {b}"

print("\nTừ khoá Negative (top 5):")
print(ba.keywords(df, "negative").head(5).to_string(index=False))
print("\nTừ khoá Positive (top 5):")
print(ba.keywords(df, "positive").head(5).to_string(index=False))

vs, hidden = ba.version_stats(df)
print(f"\nPhiên bản đủ ngưỡng: {len(vs)} | bị ẩn: {hidden}")
print(vs.head(5).round(2).to_string(index=False))

print("\nRating vs Sentiment:")
print(ba.rating_sentiment(df).to_string())
print("\nOK")