"""Kiểm tra nhanh tầng dữ liệu và tổng hợp.

Chạy: cd app && python -m scripts.check_analytics
"""
from services import analytics as an
from services.data_loader import load_reviews

df = load_reviews()
print("Shape:", df.shape)
print("Split:")
print(df["split"].value_counts().to_string())
print("\nPhân bố nhãn (toàn bộ):")
print(df["sentiment"].value_counts(normalize=True).round(4).to_string())
print("\nKPI toàn bộ:", an.kpis(df))
print("\nThống kê ngân hàng:")
print(an.bank_stats(df, sorted(df["bank"].unique())).round(2).to_string())
print("\nHighlights:", an.bank_highlights(an.bank_stats(df, sorted(df["bank"].unique()))))