"""Tầng dữ liệu dùng chung: nạp một lần, chuẩn hoá tên cột."""
import pandas as pd
import streamlit as st

from config import REVIEWS_PATH, CLEANED_PATH, PREDICTIONS_PATH


@st.cache_data(show_spinner="Đang tải dữ liệu reviews...")
def load_reviews() -> pd.DataFrame:
    df = pd.read_csv(REVIEWS_PATH, low_memory=False)
    df = df.rename(columns={"content": "review_text", "label_llm": "sentiment"})
    df["review_id"] = df["review_id"].astype(str)
    df["star"] = pd.to_numeric(df["star"], errors="coerce")
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    df["month"] = df["review_date"].dt.to_period("M").dt.to_timestamp()
    df["has_reply"] = df["has_reply"].astype(str).str.lower().isin(["true", "1"])

    cleaned = pd.read_csv(
        CLEANED_PATH,
        usecols=["review_id", "split", "processed_text"],
        dtype={"review_id": str, "split": str, "processed_text": str},
    )
    df = df.merge(cleaned, on="review_id", how="left")
    df["split"] = df["split"].fillna("unassigned")
    return df


@st.cache_data(show_spinner=False)
def load_predictions() -> pd.DataFrame | None:
    if not PREDICTIONS_PATH.exists():
        return None
    return pd.read_parquet(PREDICTIONS_PATH)