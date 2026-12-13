"""M04: Train FastText and TF-IDF vectorizers and export ML/LSTM features."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "processed" / "reviews_cleaned.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "vectorized"
SEED = 42
EMBEDDING_DIM = 100
FASTTEXT_EPOCHS = 20
FASTTEXT_BUCKETS = 100_000
SPLITS = ("train", "validation", "test")
REQUIRED_COLUMNS = {"review_id", "label", "split", "processed_text"}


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


def _weighted_average_features(
    matrix,
    vectorizer: TfidfVectorizer,
    keyed_vectors,
    embedding_dim: int,
) -> np.ndarray:
    terms = vectorizer.get_feature_names_out()
    token_terms = [term for term in terms if " " not in term]
    weights = matrix[:, [vectorizer.vocabulary_[term] for term in token_terms]]
    vectors = np.vstack([
        keyed_vectors[term] if term in keyed_vectors else np.zeros(embedding_dim, dtype=np.float32)
        for term in token_terms
    ]).astype(np.float32, copy=False)

    weighted_sum = weights @ vectors
    denominators = np.asarray(weights.sum(axis=1)).reshape(-1, 1)
    return np.divide(
        weighted_sum,
        denominators,
        out=np.zeros_like(weighted_sum, dtype=np.float32),
        where=denominators != 0,
    )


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
    if frame["label"].isna().any():
        raise ValueError("Cột 'label' không được chứa giá trị rỗng.")

    train = frame.loc[frame["split"] == "train"]
    train_tokens = [_tokenize(text) for text in train["processed_text"]]
    if not any(train_tokens):
        raise ValueError("Tập train không có token để huấn luyện FastText.")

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
    tfidf = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        min_df=1,
        dtype=np.float32,
    )
    tfidf.fit(train["processed_text"].fillna(""))

    token_counts = [len(tokens) for tokens in train_tokens if tokens]
    max_length = max(1, int(np.percentile(token_counts, 95)))
    terms = tfidf.get_feature_names_out()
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
    joblib.dump(tfidf, output_dir / "tfidf_vectorizer.joblib")
    np.save(output_dir / "embedding_matrix.npy", embedding_matrix)
    (output_dir / "vocabulary.json").write_text(
        json.dumps(vocabulary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary: dict[str, object] = {
        "seed": seed,
        "embedding_dim": embedding_dim,
        "fasttext_epochs": epochs,
        "fasttext_buckets": FASTTEXT_BUCKETS,
        "max_sequence_length": max_length,
        "tfidf_vocabulary_size": len(terms),
        "sequence_vocabulary_size": len(vocabulary),
        "splits": {},
    }
    for split in SPLITS:
        subset = frame.loc[frame["split"] == split]
        texts = subset["processed_text"].fillna("")
        token_lists = [_tokenize(text) for text in texts]
        tfidf_matrix = tfidf.transform(texts)
        weighted_features = _weighted_average_features(
            tfidf_matrix, tfidf, fasttext.wv, embedding_dim
        )
        sequences = _encode_sequences(token_lists, vocabulary, max_length)
        np.savez_compressed(
            output_dir / f"features_{split}.npz",
            review_ids=subset["review_id"].astype(str).to_numpy(dtype=str),
            labels=subset["label"].astype(str).to_numpy(dtype=str),
            X_weighted=weighted_features,
            X_sequences=sequences,
        )
        summary["splits"][split] = {
            "rows": len(subset),
            "weighted_feature_shape": list(weighted_features.shape),
            "sequence_shape": list(sequences.shape),
        }

    (output_dir / "metadata.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Vector hóa review với FastText và TF-IDF (M04).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV đã xử lý từ M03.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Thư mục lưu artifacts.")
    parser.add_argument("--seed", type=int, default=SEED, help="Seed huấn luyện FastText.")
    args = parser.parse_args()

    frame = pd.read_csv(args.input, low_memory=False)
    summary = vectorize_frame(frame, args.output_dir, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
