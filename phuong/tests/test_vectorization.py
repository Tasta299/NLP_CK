import numpy as np
import pandas as pd

from phuong.vectorize_reviews import vectorize_frame


def test_vectorizer_exports_aligned_features_and_training_artifacts(tmp_path):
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
                "label": label,
                "split": split,
                "processed_text": f"{phrase} token{index % 2}",
            })
    summary = vectorize_frame(
        pd.DataFrame(rows), tmp_path, embedding_dim=12, epochs=2
    )

    assert summary["splits"]["test"]["weighted_feature_shape"] == [6, 12]
    assert summary["splits"]["test"]["sequence_shape"][0] == 6
    assert (tmp_path / "embedding_matrix.npy").exists()
    assert (tmp_path / "tfidf_vectorizer.joblib").exists()
    with np.load(tmp_path / "features_test.npz") as features:
        assert features["review_ids"].tolist() == [f"test-{i}" for i in range(6)]
        assert features["X_weighted"].shape == (6, 12)
        assert features["X_sequences"].dtype == np.int32
        assert np.isfinite(features["X_weighted"]).all()
