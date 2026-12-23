"""Tổng hợp dữ liệu dùng chung. Thuần pandas, không phụ thuộc streamlit."""
import numpy as np
import pandas as pd

from config import LABELS

BANK_TYPE_MAP = {"All": None, "Traditional": "traditional", "Digital": "digital"}


def filter_reviews(
    df: pd.DataFrame,
    start=None,
    end=None,
    bank_type: str = "All",
    bank: str | None = None,
    sentiment: str | None = None,
    stars=None,
    version: str | None = None,
    has_reply: bool | None = None,
    text: str | None = None,
    month: str | None = None,
) -> pd.DataFrame:
    """Lọc kết hợp AND. Mọi tham số None/rỗng nghĩa là không lọc."""
    m = pd.Series(True, index=df.index)

    if start is not None and end is not None:
        m &= (df["review_date"] >= pd.Timestamp(start)) & (
            df["review_date"] < pd.Timestamp(end) + pd.Timedelta(days=1)
        )
    bt = BANK_TYPE_MAP.get(bank_type)
    if bt:
        m &= df["bank_type"].eq(bt)
    if bank:
        m &= df["bank"].eq(bank)
    if sentiment:
        m &= df["sentiment"].eq(sentiment)
    if stars:
        m &= df["star"].isin(list(stars))
    if version:
        m &= df["app_version"].eq(version)
    if has_reply is not None:
        m &= df["has_reply"].eq(has_reply)
    if text:
        m &= df["review_text"].fillna("").str.contains(text, case=False, regex=False)
    if month:
        m &= df["month"].eq(pd.Timestamp(month + "-01"))

    return df.loc[m]


def kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"total": 0, "pos_rate": 0.0, "neg_rate": 0.0, "avg_star": None, "banks": 0}
    vc = df["sentiment"].value_counts()
    return {
        "total": n,
        "pos_rate": vc.get("positive", 0) / n,
        "neg_rate": vc.get("negative", 0) / n,
        "avg_star": float(df["star"].mean()),
        "banks": int(df["bank"].nunique()),
    }


def sentiment_counts(df: pd.DataFrame) -> pd.DataFrame:
    vc = df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    total = int(vc.sum())
    pct = vc.values / total * 100 if total else np.zeros(len(LABELS))
    return pd.DataFrame({"sentiment": list(LABELS), "count": vc.values, "pct": pct})


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["month", *LABELS])
    t = pd.crosstab(df["month"], df["sentiment"]).reindex(columns=list(LABELS), fill_value=0)
    t = t.sort_index().reset_index()
    t.columns.name = None
    return t


def bank_stats(df: pd.DataFrame, banks) -> pd.DataFrame:
    """Thống kê theo ngân hàng. Tỉ lệ tính theo đơn vị phần trăm (0–100)."""
    banks = list(banks)
    ct = pd.crosstab(df["bank"], df["sentiment"]).reindex(index=banks, columns=list(LABELS), fill_value=0)
    total = ct.sum(axis=1).astype(float)
    denom = total.replace(0, np.nan)

    replied = df.groupby("bank")["has_reply"].sum().reindex(banks, fill_value=0).astype(float)
    out = pd.DataFrame(index=pd.Index(banks, name="bank"))
    out["total"] = total
    for s in LABELS:
        out[s] = ct[s].astype(int)
        out[f"{s}_pct"] = ct[s] / denom * 100
    out["reply_rate"] = replied / denom * 100
    out["avg_star"] = df.groupby("bank")["star"].mean().reindex(banks)
    return out


def bank_highlights(stats: pd.DataFrame) -> dict:
    s = stats[stats["total"] > 0]
    if s.empty:
        return {}
    return {
        "neg": (s["negative_pct"].idxmax(), float(s["negative_pct"].max())),
        "pos": (s["positive_pct"].idxmax(), float(s["positive_pct"].max())),
        "volume": (s["total"].idxmax(), float(s["total"].max())),
        "reply": (s["reply_rate"].idxmax(), float(s["reply_rate"].max())),
    }


def reply_overview(df: pd.DataFrame) -> dict:
    n = len(df)
    replied = int(df["has_reply"].sum()) if n else 0
    return {"total": n, "replied": replied, "rate": (replied / n * 100) if n else 0.0}