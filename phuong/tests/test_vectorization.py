import json

import numpy as np
import pandas as pd

from phuong.vectorize_reviews import _mean_embedding_features, vectorize_frame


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
    rows.append({
        "review_id": "train-extra-negative",
        "label_llm": "negative",
        "split": "train",
        "processed_text": "không_tốt lỗi otp token0",
    })
    summary = vectorize_frame(
        pd.DataFrame(rows), tmp_path, embedding_dim=12, epochs=2
    )

    assert summary["splits"]["test"]["X_sentence_shape"] == [6, 12]
    assert summary["splits"]["test"]["X_sequences_shape"][0] == 6
    assert summary["embedding_trainable"] is False
    assert summary["sentence_normalization"] == "l2"
    assert summary["train_class_counts"] == {
        "negative": 11,
        "neutral": 10,
        "positive": 10,
    }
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
        assert not {"data", "indices", "indptr"} & set(fasttext.files)
    with np.load(tmp_path / "fasttext_train.npz") as fasttext_train:
        labels = fasttext_train["labels"]
        sample_weights = fasttext_train["sample_weights"]
        assert sample_weights.shape == labels.shape
        expected_weights = np.array([
            31 / (3 * (11 if label == "negative" else 10))
            for label in labels
        ], dtype=np.float32)
        np.testing.assert_allclose(sample_weights, expected_weights)
    with np.load(tmp_path / "fasttext_validation.npz") as fasttext_validation:
        assert "sample_weights" not in fasttext_validation.files


def test_mean_pooling_uses_subword_vector_for_oov_tokens():
    class FakeKeyedVectors:
        def __getitem__(self, token):
            if token == "unseen":
                return np.array([0.0, 4.0], dtype=np.float32)
            raise KeyError(token)

    embedding_matrix = np.array([
        [0.0, 0.0],
        [8.0, 8.0],
        [4.0, 0.0],
    ], dtype=np.float32)
    features = _mean_embedding_features(
        [["known", "unseen"]],
        {"known": 2},
        embedding_matrix,
        FakeKeyedVectors(),
    )

    np.testing.assert_allclose(features[0], [2.0, 2.0])
