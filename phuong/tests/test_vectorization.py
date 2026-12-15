import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from phuong.vectorize_reviews import vectorize_frame


def test_vectorizer_exports_tfidf_and_fasttext_independently(tmp_path):
    rows = []
    for split, count in (("train", 30), ("validation", 6), ("test", 6)):
        for index in range(count):
            label = ("negative", "neutral", "positive")[index % 3]
            phrase = {
                "negative": "không_tốt lỗi otp",
                "neutral": "ứng_dụng bình_thường",
                "positive": "rất_tốt nhanh chóng",
            }[label]
            rows.append({
                "review_id": f"{split}-{index}",
                "label_llm": label,
                "split": split,
                "processed_text": f"{phrase} token{index % 2}",
            })
    summary = vectorize_frame(
        pd.DataFrame(rows), tmp_path, embedding_dim=12, epochs=2
    )

    assert summary["splits"]["test"]["tfidf_shape"] == [6, summary["tfidf_vocabulary_size"]]
    assert summary["splits"]["test"]["fasttext_sentence_shape"] == [6, 12]
    assert summary["splits"]["test"]["fasttext_sequence_shape"][0] == 6
    assert (tmp_path / "embedding_matrix.npy").exists()
    assert (tmp_path / "tfidf_vectorizer.joblib").exists()
    vectorizer = joblib.load(tmp_path / "tfidf_vectorizer.joblib")
    assert vectorizer.ngram_range == (1, 2)
    assert "không_tốt lỗi" in vectorizer.vocabulary_
    tfidf = load_npz(tmp_path / "tfidf_test.npz")
    assert tfidf.shape == (6, summary["tfidf_vocabulary_size"])
    assert tfidf.nnz > 0
    with np.load(tmp_path / "labels_test.npz") as labels:
        assert labels["review_ids"].tolist() == [f"test-{i}" for i in range(6)]
        assert labels["labels"].tolist() == ["negative", "neutral", "positive"] * 2
    with np.load(tmp_path / "fasttext_test.npz") as fasttext:
        assert fasttext["review_ids"].tolist() == [f"test-{i}" for i in range(6)]
        assert fasttext["labels"].tolist() == ["negative", "neutral", "positive"] * 2
        assert fasttext["X_sentence"].shape == (6, 12)
        assert fasttext["X_sequences"].dtype == np.int32
        assert np.isfinite(fasttext["X_sentence"]).all()
        assert not {"data", "indices", "indptr"} & set(fasttext.files)
