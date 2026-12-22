"""M04: Train FastText and export shared ML/BiLSTM features."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "processed" / "reviews_cleaned.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "vectorized"
SEED = 42
EMBEDDING_DIM = 100
FASTTEXT_EPOCHS = 20
FASTTEXT_BUCKETS = 100_000
SPLITS = ("train", "validation", "test")
LABEL_COLUMN = "label_llm"
LABELS = ("negative", "neutral", "positive")
REQUIRED_COLUMNS = {"review_id", LABEL_COLUMN, "split", "processed_text"}


def _fasttext_class():
    try:
        from gensim.models import FastText
    except ImportError as exc:
        raise RuntimeError(
            "Không thể tải gensim FastText. Cài dependency tương thích bằng: "
            "pip install -r phuong/requirements.txt"
        ) from exc
    return FastText


def _tokenize(text: object) -> list[str]:
    if pd.isna(text):
        return []
    return str(text).split()


def _mean_embedding_features(
    token_lists: Sequence[list[str]],
    vocabulary: dict[str, int],
    embedding_matrix: np.ndarray,
    keyed_vectors,
) -> np.ndarray:
    embedding_dim = embedding_matrix.shape[1]
    features = np.zeros((len(token_lists), embedding_dim), dtype=np.float32)
    for row, tokens in enumerate(token_lists):
        vectors = []
        for token in tokens:
            token_id = vocabulary.get(token)
            if token_id is not None:
                vectors.append(embedding_matrix[token_id])
                continue
            try:
                vectors.append(keyed_vectors[token])
            except KeyError:
                vectors.append(embedding_matrix[1])
        if vectors:
            features[row] = np.mean(vectors, axis=0)
    return features


def _l2_normalize_sentence_features(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, ord=2, axis=1, keepdims=True)
    normalized_features = np.zeros_like(features, dtype=np.float32)
    np.divide(
        features,
        norms,
        out=normalized_features,
        where=norms > 0,
    )
    return normalized_features


def _encode_sequences(
    token_lists: Sequence[list[str]],
    vocabulary: dict[str, int],
    max_length: int,
) -> np.ndarray:
    sequences = np.zeros((len(token_lists), max_length), dtype=np.int32)
    for row, tokens in enumerate(token_lists):
        encoded = [vocabulary.get(token, 1) for token in tokens[:max_length]]
        sequences[row, :len(encoded)] = encoded
    return sequences


def vectorize_frame(
    frame: pd.DataFrame,
    output_dir: Path,
    seed: int = SEED,
    embedding_dim: int = EMBEDDING_DIM,
    epochs: int = FASTTEXT_EPOCHS,
) -> dict[str, object]:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu các cột đầu vào: {', '.join(sorted(missing))}")
    if frame["review_id"].isna().any() or frame["review_id"].duplicated().any():
        raise ValueError("Cột 'review_id' phải có giá trị và không trùng lặp.")
    if set(frame["split"].dropna()) != set(SPLITS):
        raise ValueError("Cột 'split' phải chứa đủ ba tập train, validation và test.")
    if frame[LABEL_COLUMN].isna().any():
        raise ValueError(f"Cột '{LABEL_COLUMN}' không được chứa giá trị rỗng.")

    train = frame.loc[frame["split"] == "train"]
    train_tokens = [_tokenize(text) for text in train["processed_text"]]
    if not any(train_tokens):
        raise ValueError("Tập train không có token để huấn luyện FastText.")

    train_labels = train[LABEL_COLUMN].astype(str)
    if set(train_labels) != set(LABELS):
        raise ValueError("Tập train phải có đủ ba nhãn negative, neutral và positive.")
    class_counts = train_labels.value_counts().reindex(LABELS)
    class_weights = {
        label: len(train) / (len(LABELS) * int(class_counts[label]))
        for label in LABELS
    }
    train_sample_weights = train_labels.map(class_weights).to_numpy(dtype=np.float32)

    FastText = _fasttext_class()
    fasttext = FastText(
        sentences=train_tokens,
        vector_size=embedding_dim,
        window=5,
        min_count=1,
        workers=1,
        sg=1,
        bucket=FASTTEXT_BUCKETS,
        epochs=epochs,
        seed=seed,
    )

    token_counts = [len(tokens) for tokens in train_tokens if tokens]
    max_length = max(1, int(np.percentile(token_counts, 95)))
    word_tokens = sorted({token for tokens in train_tokens for token in tokens})
    vocabulary = {token: index + 2 for index, token in enumerate(word_tokens)}
    embedding_matrix = np.zeros((len(vocabulary) + 2, embedding_dim), dtype=np.float32)
    if word_tokens:
        embedding_matrix[1] = np.mean(
            np.vstack([fasttext.wv[token] for token in word_tokens]), axis=0
        )
    for token, index in vocabulary.items():
        embedding_matrix[index] = fasttext.wv[token]

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "embedding_matrix.npy", embedding_matrix)
    (output_dir / "vocabulary.json").write_text(
        json.dumps(vocabulary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary: dict[str, object] = {
        "seed": seed,
        "embedding_dim": embedding_dim,
        "fasttext_epochs": epochs,
        "fasttext_buckets": FASTTEXT_BUCKETS,
        "embedding_trainable": False,
        "sentence_pooling": "mean",
        "sentence_normalization": "l2",
        "sample_weight_formula": "N/(K*n_i)",
        "train_class_counts": {
            label: int(class_counts[label]) for label in LABELS
        },
        "train_class_weights": class_weights,
        "oov_handling": {
            "X_sentence": "Gensim FastText subword vector; row 1 fallback if unavailable",
            "X_sequences": "shared token ID 1 and embedding_matrix row 1",
        },
        "max_sequence_length": max_length,
        "sequence_vocabulary_size": len(vocabulary),
        "feature_methods": {
            "X_sentence": "L2-normalized mean pooling; OOV tokens use FastText subword vectors",
            "X_sequences": "FastText token IDs; OOV tokens map to shared ID 1",
        },
        "splits": {},
    }
    for split in SPLITS:
        subset = frame.loc[frame["split"] == split]
        texts = subset["processed_text"].fillna("")
        token_lists = [_tokenize(text) for text in texts]
        sentence_vectors = _mean_embedding_features(
            token_lists, vocabulary, embedding_matrix, fasttext.wv
        )
        sentence_vectors = _l2_normalize_sentence_features(sentence_vectors)
        sequences = _encode_sequences(token_lists, vocabulary, max_length)
        review_ids = subset["review_id"].astype(str).to_numpy(dtype=str)
        labels = subset[LABEL_COLUMN].astype(str).to_numpy(dtype=str)
        np.savez_compressed(
            output_dir / f"labels_{split}.npz",
            review_ids=review_ids,
            labels=labels,
        )
        fasttext_features: dict[str, np.ndarray] = {
            "review_ids": review_ids,
            "labels": labels,
            "X_sentence": sentence_vectors,
            "X_sequences": sequences,
        }
        if split == "train":
            fasttext_features["sample_weights"] = train_sample_weights
        np.savez_compressed(output_dir / f"fasttext_{split}.npz", **fasttext_features)
        summary["splits"][split] = {
            "rows": len(subset),
            "X_sentence_shape": list(sentence_vectors.shape),
            "X_sequences_shape": list(sequences.shape),
        }

    (output_dir / "metadata.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Vector hóa review bằng FastText (M04).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV đã xử lý từ M03.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Thư mục lưu artifacts.")
    parser.add_argument("--seed", type=int, default=SEED, help="Seed huấn luyện FastText.")
    args = parser.parse_args()

    frame = pd.read_csv(args.input, low_memory=False)
    summary = vectorize_frame(frame, args.output_dir, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
