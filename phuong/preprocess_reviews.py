"""M03: Vietnamese review normalization, tokenization, and stratified data splits."""

import argparse
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "anh_Bao" / "data" / "labeled" / "reviews_labeled.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "processed" / "reviews_cleaned.csv"
SEED = 42
SPLIT_RATIOS = (0.8, 0.1, 0.1)
SPLITS = ("train", "validation", "test")
LABELS = ("negative", "neutral", "positive")

TEENCODE = {
    "ko": "không",
    "k": "không",
    "kh": "không",
    "khum": "không",
    "hong": "không",
    "đc": "được",
    "dc": "được",
    "j": "gì",
    "mik": "mình",
    "mk": "mình",
    "lun": "luôn",
    "vs": "với",
}
NEGATIONS = {"không", "chưa", "chẳng", "chả", "không_hề"}
STOPWORDS = {
    "à", "ấy", "bị", "bởi", "cả", "các", "cái", "cần", "càng", "chỉ",
    "chiếc", "cho", "chứ", "có", "của", "cùng", "cũng", "đã", "đang",
    "đây", "để", "đến", "đều", "đó", "được", "dưới", "gì", "khi",
    "khỏi", "là", "lại", "lên", "mà", "mỗi", "một", "này", "nên",
    "nếu", "ngay", "như", "những", "nơi", "nữa", "qua", "ra", "rằng",
    "rất", "sau", "sẽ", "theo", "thì", "trên", "trước", "từ", "từng",
    "và", "vẫn", "vào", "vậy", "vì", "với", "vừa",
}
LABEL_COLUMN = "label_llm"
REQUIRED_COLUMNS = {"review_id", "content", LABEL_COLUMN}


def normalize_text(text: object) -> str:
    """Normalize Unicode, casing, whitespace, URLs, and common Vietnamese teencode."""
    value = "" if pd.isna(text) else str(text)
    value = unicodedata.normalize("NFC", value).casefold()
    value = re.sub(r"https?://\S+|www\.\S+", " url ", value)
    value = re.sub(r"\s+", " ", value).strip()
    for source, target in TEENCODE.items():
        value = re.sub(rf"(?<!\w){re.escape(source)}(?!\w)", target, value)
    return value


def _underthesea_tokenize(text: str) -> list[str]:
    try:
        from underthesea import word_tokenize
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu underthesea. Cài thư viện bằng: pip install -r phuong/requirements.txt"
        ) from exc
    return word_tokenize(text, format="text").split()


def tokenize_vietnamese(
    text: object,
    tokenizer: Callable[[str], list[str]] | None = None,
) -> list[str]:
    """Tokenize a Vietnamese review, remove stopwords, and preserve negation scope."""
    normalized = normalize_text(text)
    raw_tokens = (tokenizer or _underthesea_tokenize)(normalized)
    tokens: list[str] = []
    punctuation_boundary = False

    for raw_token in raw_tokens:
        token = raw_token.strip(".,!?;:\"'()[]{}<>“”‘’")
        if not token or not re.search(r"[^\W_]", token, flags=re.UNICODE):
            punctuation_boundary = True
            continue
        token = token.casefold()
        follows_negation = bool(tokens and tokens[-1] in NEGATIONS and not punctuation_boundary)
        if token in STOPWORDS and token not in NEGATIONS and not follows_negation:
            continue
        if tokens and tokens[-1] in NEGATIONS and not punctuation_boundary:
            tokens[-1] = f"{tokens[-1]}_{token}"
        else:
            tokens.append(token)
        punctuation_boundary = False

    return tokens


def split_reviews(frame: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Assign deterministic 80/10/10 stratified train/validation/test splits."""
    if LABEL_COLUMN not in frame or frame[LABEL_COLUMN].isna().any():
        raise ValueError(f"Mỗi đánh giá cần có nhãn hợp lệ trong cột '{LABEL_COLUMN}'.")
    frame = frame.reset_index(drop=True)
    labels = frame[LABEL_COLUMN].astype(str)
    if labels.value_counts().min() < 10:
        raise ValueError("Cần ít nhất 10 đánh giá cho mỗi nhãn để chia train/validation/test.")

    train, remaining = train_test_split(
        frame.index,
        test_size=1 - SPLIT_RATIOS[0],
        random_state=seed,
        stratify=labels,
    )
    validation, test = train_test_split(
        remaining,
        test_size=0.5,
        random_state=seed,
        stratify=labels.loc[remaining],
    )
    result = frame.copy()
    result["split"] = ""
    result.loc[train, "split"] = "train"
    result.loc[validation, "split"] = "validation"
    result.loc[test, "split"] = "test"
    return result


def label_distribution_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Build a report-ready count and percentage table for each split."""
    missing = {"split", LABEL_COLUMN} - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu các cột đầu vào: {', '.join(sorted(missing))}")
    if frame["split"].isna().any() or set(frame["split"]) != set(SPLITS):
        raise ValueError("Cột 'split' phải chứa đủ train, validation và test.")
    if frame[LABEL_COLUMN].isna().any():
        raise ValueError(f"Cột '{LABEL_COLUMN}' không được chứa giá trị rỗng.")
    unexpected_labels = set(frame[LABEL_COLUMN].astype(str)) - set(LABELS)
    if unexpected_labels:
        raise ValueError(f"Nhãn không hợp lệ: {', '.join(sorted(unexpected_labels))}")

    rows = []
    for split in SPLITS:
        labels = frame.loc[frame["split"] == split, LABEL_COLUMN].astype(str)
        total = len(labels)
        counts = labels.value_counts()
        row = {"split": split, "total": total}
        for label in LABELS:
            count = int(counts.get(label, 0))
            row[f"{label}_count"] = count
            row[f"{label}_percentage"] = round(count / total * 100, 2) if total else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def preprocessing_summary_table(
    input_count: int,
    processed_count: int,
) -> pd.DataFrame:
    """Build a summary of reviews dropped during preprocessing."""
    if input_count < 0 or processed_count < 0 or processed_count > input_count:
        raise ValueError("Số lượng đầu vào và sau xử lý không hợp lệ.")

    dropped_count = input_count - processed_count
    dropped_percentage = (
        round(dropped_count / input_count * 100, 2) if input_count else 0.0
    )
    return pd.DataFrame([{
        "input_reviews": input_count,
        "processed_reviews": processed_count,
        "dropped_no_tokens": dropped_count,
        "dropped_percentage": dropped_percentage,
    }])


def preprocess_frame(
    frame: pd.DataFrame,
    seed: int = SEED,
    tokenizer: Callable[[str], list[str]] | None = None,
) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu các cột đầu vào: {', '.join(sorted(missing))}")
    if frame["review_id"].isna().any() or frame["review_id"].duplicated().any():
        raise ValueError("Cột 'review_id' phải có giá trị và không trùng lặp.")

    result = frame.copy()
    result["processed_text"] = result["content"].map(
        lambda value: " ".join(tokenize_vietnamese(value, tokenizer))
    )
    result = result.loc[result["processed_text"].str.len() > 0].reset_index(drop=True)
    result = split_reviews(result, seed)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiền xử lý review tiếng Việt (M03).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV đã gán nhãn của M02.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="CSV đầu ra đã xử lý.")
    parser.add_argument("--seed", type=int, default=SEED, help="Seed chia tập dữ liệu.")
    args = parser.parse_args()

    frame = pd.read_csv(args.input, low_memory=False)
    processed = preprocess_frame(frame, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(args.output, index=False, encoding="utf-8")
    distribution = label_distribution_table(processed)
    distribution_path = args.output.parent / "label_distribution.csv"
    distribution.to_csv(distribution_path, index=False, encoding="utf-8")
    preprocessing_summary = preprocessing_summary_table(len(frame), len(processed))
    summary_path = args.output.parent / "preprocessing_summary.csv"
    preprocessing_summary.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"Saved {len(processed):,} processed reviews.")
    print(distribution.to_string(index=False))
    print(f"Saved label distribution table: {distribution_path}")
    print(preprocessing_summary.to_string(index=False))
    print(f"Saved preprocessing summary: {summary_path}")


if __name__ == "__main__":
    main()
