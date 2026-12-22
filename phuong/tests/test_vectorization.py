import json

import numpy as np
import pandas as pd

from phuong.vectorize_reviews import vectorize_frame


def test_vectorizer_exports_shared_fasttext_features(tmp_path):
    rows = []
    for split, count in (("train", 30), ("validation", 6), ("test", 6)):
        for index in range(count):
            label = ("negative", "neutral", "positive")[index % 3]
            phrase = {
                "negative": "không_tốt lỗi otp",
                "neutral": "ứng_dụng bình_thường",
                "positive": "rất_tốt nhanh chóng",
            }[label]
            if split == "test" and index == 0:
                phrase += " oov_token"
            rows.append({
                "review_id": f"{split}-{index}",
                "label_llm": label,
                "split": split,
                "processed_text": f"{phrase} token{index % 2}",
            })
    summary = vectorize_frame(
        pd.DataFrame(rows), tmp_path, embedding_dim=12, epochs=2
    )

    assert summary["splits"]["test"]["X_sentence_shape"] == [6, 12]
    assert summary["splits"]["test"]["X_sequences_shape"][0] == 6
    assert summary["embedding_trainable"] is False
    assert summary["sentence_normalization"] == "l2"
    assert (tmp_path / "embedding_matrix.npy").exists()
    assert (tmp_path / "vocabulary.json").exists()
    assert not (tmp_path / "tfidf_vectorizer.joblib").exists()
    assert not (tmp_path / "tfidf_test.npz").exists()

    vocabulary = json.loads(
        (tmp_path / "vocabulary.json").read_text(encoding="utf-8")
    )
    embedding_matrix = np.load(tmp_path / "embedding_matrix.npy")
    assert set(vocabulary.values()) == set(range(2, len(vocabulary) + 2))
    assert embedding_matrix.shape == (len(vocabulary) + 2, 12)
    assert np.count_nonzero(embedding_matrix[0]) == 0
    np.testing.assert_allclose(
        embedding_matrix[1],
        embedding_matrix[2:].mean(axis=0),
        rtol=1e-6,
        atol=1e-6,
    )
    with np.load(tmp_path / "labels_test.npz") as labels:
        assert labels["review_ids"].tolist() == [f"test-{i}" for i in range(6)]
        assert labels["labels"].tolist() == ["negative", "neutral", "positive"] * 2
    with np.load(tmp_path / "fasttext_test.npz") as fasttext:
        assert fasttext["review_ids"].tolist() == [f"test-{i}" for i in range(6)]
        assert fasttext["labels"].tolist() == ["negative", "neutral", "positive"] * 2
        assert fasttext["X_sentence"].shape == (6, 12)
        assert fasttext["X_sequences"].dtype == np.int32
        assert np.isfinite(fasttext["X_sentence"]).all()
        assert fasttext["X_sequences"][0, -1] == 1
        assert np.all(fasttext["X_sequences"] < len(embedding_matrix))
        np.testing.assert_allclose(
            np.linalg.norm(fasttext["X_sentence"], axis=1),
            np.ones(6),
            rtol=1e-6,
            atol=1e-6,
        )
        expected_first = embedding_matrix[
            [
                vocabulary["không_tốt"],
                vocabulary["lỗi"],
                vocabulary["otp"],
                1,
                vocabulary["token0"],
            ]
        ].mean(axis=0)
        expected_first /= np.linalg.norm(expected_first)
        np.testing.assert_allclose(
            fasttext["X_sentence"][0], expected_first, rtol=1e-6, atol=1e-6
        )
        assert not {"data", "indices", "indptr"} & set(fasttext.files)
