"""Tổng hợp riêng cho trang Bank Analysis. Thuần pandas, không import streamlit."""
from collections import Counter

import numpy as np
import pandas as pd

from config import LABELS, MIN_VERSION_REVIEWS

EXCLUDE_TOKENS = {"url"}


def keywords(df: pd.DataFrame, sentiment: str, top: int = 15) -> pd.DataFrame:
    """Top token theo số review chứa token (đếm theo document, không đếm lặp)."""
    texts = df.loc[df["sentiment"].eq(sentiment), "processed_text"].dropna()
    n_docs = len(texts)
    counter: Counter = Counter()
    for text in texts:
        toks = {
            t for t in str(text).split()
            if len(t) >= 2 and t not in EXCLUDE_TOKENS and not t.isdigit()
        }
        counter.update(toks)
    out = pd.DataFrame(counter.most_common(top), columns=["token", "doc_count"])
    out["keyword"] = out["token"].str.replace("_", " ", regex=False)
    out["pct"] = out["doc_count"] / n_docs * 100 if n_docs else 0.0
    return out[["keyword", "doc_count", "pct"]]


def rating_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Ma trận số sao 1–5 × nhãn sentiment (số lượng)."""
    d = df.dropna(subset=["star"]).copy()
    d["star_i"] = d["star"].round().astype(int)
    ct = pd.crosstab(d["star_i"], d["sentiment"])
    return ct.reindex(index=[1, 2, 3, 4, 5], columns=list(LABELS), fill_value=0)


def version_stats(df: pd.DataFrame, min_reviews: int = MIN_VERSION_REVIEWS):
    """Trả về (bảng version đủ ngưỡng, số version bị ẩn vì quá ít reviews)."""
    cols = ["version", "total", "negative_pct", "positive_pct"]
    d = df[df["app_version"].notna() & df["app_version"].astype(str).str.strip().ne("")]
    if d.empty:
        return pd.DataFrame(columns=cols), 0

    g = (
        d.groupby("app_version")["sentiment"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=list(LABELS), fill_value=0)
    )
    g["total"] = g[list(LABELS)].sum(axis=1)
    total_versions = len(g)
    g = g[g["total"] >= min_reviews]

    out = pd.DataFrame({
        "version": g.index.astype(str),
        "total": g["total"].values,
        "negative_pct": (g["negative"] / g["total"] * 100).values,
        "positive_pct": (g["positive"] / g["total"] * 100).values,
    })
    out = out.sort_values("total", ascending=False).reset_index(drop=True)
    return out, total_versions - len(out)


def reply_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("sentiment")["has_reply"].agg(["size", "sum"])
    g = g.reindex(list(LABELS), fill_value=0)
    g["rate"] = np.where(g["size"] > 0, g["sum"] / g["size"] * 100, 0.0)
    return g.reset_index()


def recent_reviews(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    cols = ["review_text", "review_date", "star", "sentiment", "app_version", "has_reply"]
    return df.sort_values("review_date", ascending=False).head(n)[cols]