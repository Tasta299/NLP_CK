import pandas as pd
import pytest

from phuong.preprocess_reviews import normalize_text, preprocess_frame, split_reviews, tokenize_vietnamese


def test_normalize_text_standardizes_teencode_and_unicode():
    assert normalize_text("  SAO ko đăng nhập đc?  ") == "sao không đăng nhập được?"


def test_tokenizer_preserves_negation_and_removes_stopwords():
    tokens = tokenize_vietnamese(
        "không tốt, không đăng nhập, không đc",
        tokenizer=lambda text: text.replace(",", " ,").split(),
    )
    assert tokens == ["không_tốt", "không_đăng", "nhập", "không_được"]


def test_preprocess_frame_assigns_reproducible_stratified_splits():
    frame = pd.DataFrame({
        "review_id": [f"r{i}" for i in range(60)],
        "content": ["banking_app không tốt"] * 60,
        "label_llm": ["negative", "neutral", "positive"] * 20,
    })
    first = preprocess_frame(frame, tokenizer=lambda text: text.split())
    second = preprocess_frame(frame, tokenizer=lambda text: text.split())

    assert first["split"].tolist() == second["split"].tolist()
    assert first["split"].value_counts().to_dict() == {"train": 48, "validation": 6, "test": 6}
    assert set(first.groupby("split")["label_llm"].nunique()) == {3}
    assert first["processed_text"].iloc[0] == "banking_app không_tốt"
    assert "label" not in first.columns


def test_split_reviews_rejects_too_small_classes():
    frame = pd.DataFrame({"label_llm": ["negative"] * 9 + ["positive"] * 12})
    with pytest.raises(ValueError, match="ít nhất 10"):
        split_reviews(frame)


def test_preprocess_frame_drops_reviews_with_no_tokens():
    frame = pd.DataFrame({
        "review_id": [f"r{i}" for i in range(31)],
        "content": ["là"] + ["ứng_dụng tốt"] * 30,
        "label_llm": ["negative", "neutral", "positive"] * 10 + ["negative"],
    })
    processed = preprocess_frame(frame, tokenizer=lambda text: text.split())

    assert len(processed) == 30
    assert "r0" not in set(processed["review_id"])
