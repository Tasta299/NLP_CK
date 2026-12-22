import pandas as pd
import pytest

from phuong.preprocess_reviews import (
    label_distribution_table,
    normalize_text,
    preprocess_frame,
    preprocessing_summary_table,
    split_reviews,
    tokenize_vietnamese,
)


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


def test_label_distribution_table_reports_counts_and_percentages_per_split():
    frame = pd.DataFrame({
        "split": [
            "train", "train", "train", "train",
            "validation", "validation", "validation",
            "test", "test", "test", "test",
        ],
        "label_llm": [
            "negative", "negative", "neutral", "positive",
            "negative", "neutral", "positive",
            "negative", "neutral", "neutral", "positive",
        ],
    })

    table = label_distribution_table(frame).set_index("split")

    assert table.loc["train", "total"] == 4
    assert table.loc["train", "negative_count"] == 2
    assert table.loc["train", "negative_percentage"] == 50.0
    assert table.loc["train", "neutral_percentage"] == 25.0
    assert table.loc["validation", "total"] == 3
    assert table.loc["validation", "negative_percentage"] == 33.33
    assert table.loc["test", "neutral_count"] == 2
    assert table.loc["test", "neutral_percentage"] == 50.0


def test_label_distribution_table_rejects_unexpected_labels():
    frame = pd.DataFrame({
        "split": ["train", "validation", "test"],
        "label_llm": ["negative", "neutral", "other"],
    })

    with pytest.raises(ValueError, match="Nhãn không hợp lệ"):
        label_distribution_table(frame)


def test_preprocessing_summary_reports_dropped_reviews_and_percentage():
    summary = preprocessing_summary_table(117_137, 117_105).iloc[0]

    assert summary["input_reviews"] == 117_137
    assert summary["processed_reviews"] == 117_105
    assert summary["dropped_no_tokens"] == 32
    assert summary["dropped_percentage"] == 0.03


def test_preprocess_frame_drops_reviews_with_no_tokens():
    frame = pd.DataFrame({
        "review_id": [f"r{i}" for i in range(31)],
        "content": ["là"] + ["ứng_dụng tốt"] * 30,
        "label_llm": ["negative", "neutral", "positive"] * 10 + ["negative"],
    })
    processed = preprocess_frame(frame, tokenizer=lambda text: text.split())

    assert len(processed) == 30
    assert "r0" not in set(processed["review_id"])
