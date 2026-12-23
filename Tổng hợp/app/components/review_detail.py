"""Hộp thoại Review Detail, dùng st.dialog."""
import pandas as pd
import streamlit as st

from config import MODEL_KEYS, MODEL_NAMES


def _fmt_date(v) -> str:
    return pd.to_datetime(v).strftime("%Y-%m-%d") if pd.notna(v) else "—"


@st.dialog("Review Detail", width="large")
def review_detail(row: dict, preds: dict | None) -> None:
    st.markdown(f"**Review ID:** `{row['review_id']}` · **Bank:** {row['bank']}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Star", "—" if pd.isna(row.get("star")) else int(row["star"]))
    c2.metric("Review Date", _fmt_date(row.get("review_date")))
    c3.metric("Sentiment Label", str(row.get("sentiment", "—")).capitalize())

    c4, c5, c6 = st.columns(3)
    c4.metric("App Version", row.get("app_version") or "—")
    c5.metric("Bank Reply", "Đã phản hồi" if row.get("has_reply") else "Chưa phản hồi")
    c6.metric("Helpful Votes", int(row["thumbs_up"]) if pd.notna(row.get("thumbs_up")) else 0)

    st.text_area("Original Review", value=str(row.get("review_text") or ""), disabled=True, height=120)
    st.text_area("Preprocessed Review", value=str(row.get("processed_text") or ""), disabled=True, height=80)

    st.markdown("**Dự đoán của mô hình**")
    if preds:
        rows = []
        for k in MODEL_KEYS:
            p = preds.get(k)
            if p is None or pd.isna(p):
                rows.append({"Model": MODEL_NAMES[k], "Prediction": "—", "So với nhãn tham chiếu": "—"})
            else:
                rows.append({
                    "Model": MODEL_NAMES[k],
                    "Prediction": str(p).capitalize(),
                    "So với nhãn tham chiếu": "Đúng" if p == row.get("sentiment") else "Sai",
                })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Nhãn tham chiếu là label_llm.")
    else:
        st.info("Chưa có dự đoán cho review này.")

    export = pd.DataFrame([{
        "review_id": row["review_id"],
        "bank": row["bank"],
        "review_date": _fmt_date(row.get("review_date")),
        "star": row.get("star"),
        "sentiment": row.get("sentiment"),
        "app_version": row.get("app_version"),
        "has_reply": row.get("has_reply"),
        "thumbs_up": row.get("thumbs_up"),
        "review_text": row.get("review_text"),
    }])
    st.download_button(
        "Export review này (CSV)",
        export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"review_{row['review_id']}.csv",
        mime="text/csv",
    )