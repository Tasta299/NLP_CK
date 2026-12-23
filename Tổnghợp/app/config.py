"""Cấu hình đường dẫn, hằng số và bảng màu dùng chung."""
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent.parent

REVIEWS_PATH = ROOT / "anh_Bao" / "data" / "labeled" / "reviews_labeled.csv"
PHUONG_DIR = ROOT / "phuong"
CLEANED_PATH = PHUONG_DIR / "data" / "processed" / "reviews_cleaned.csv"
VEC_DIR = PHUONG_DIR / "data" / "vectorized"
MODEL_DIR = ROOT / "Khang" / "best_models"

CACHE_DIR = APP_DIR / "cache"
PREDICTIONS_PATH = CACHE_DIR / "predictions.parquet"

LABELS = ("negative", "neutral", "positive")
MODEL_KEYS = ("logreg", "svm", "rf", "bilstm")
MODEL_NAMES = {
    "logreg": "Logistic Regression",
    "svm": "Linear SVM",
    "rf": "Random Forest",
    "bilstm": "BiLSTM",
}
MAX_SEQ_LEN = 31
MIN_VERSION_REVIEWS = 30  # ngưỡng tối thiểu để hiển thị một app_version

SENTIMENT_COLORS = {
    "positive": "#7BC8A4",
    "neutral": "#A9A3DB",
    "negative": "#E8837A",
}
BRAND = {
    "primary": "#D9531E",
    "secondary": "#1F7A6F",
    "beige": "#E6DED8",
    "peach": "#FFE8D6",
    "cream": "#FFF3EB",
}