from pathlib import Path

import nbformat
import pandas as pd
import pytest

GOC = Path(__file__).resolve().parents[1]
LABELS = {"negative", "neutral", "positive"}
START_DATE = pd.Timestamp("2024-01-01")
LATEST_FIRST_DATE = pd.Timestamp("2024-02-15")   # mỗi (ngân hàng × sao) phải lùi tới gần START_DATE


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(GOC / "data/raw/reviews_raw.csv.gz", parse_dates=["review_date"], low_memory=False)


@pytest.fixture(scope="module")
def labeled():
    return pd.read_csv(GOC / "data/labeled/reviews_labeled.csv", parse_dates=["review_date"])


def test_raw(raw):
    assert raw["review_id"].is_unique
    assert not {"userName", "userImage"} & set(raw.columns)
    assert (raw["star"] == raw["crawl_star_filter"]).all()
    assert (raw["review_date"] >= START_DATE).all()
    assert raw.groupby(["bank", "star"])["review_date"].min().max() <= LATEST_FIRST_DATE
    meta = pd.read_csv(GOC / "data/raw/app_meta.csv")
    assert set(raw["bank"]) == set(meta["bank"]) and len(meta) == 10


def test_clean_and_schema(labeled, raw):
    assert list(labeled.columns) == ["review_id", "bank", "bank_type", "star", "label_llm", "content", "n_words",
                                     "review_date", "app_version", "thumbs_up", "has_reply"]
    assert labeled["review_id"].is_unique and set(labeled["review_id"]) <= set(raw["review_id"])
    assert (labeled["n_words"] >= 1).all()
    assert labeled["content"].str.lower().is_unique


def test_labels(labeled):
    assert labeled["label_llm"].notna().all() and set(labeled["label_llm"]) == LABELS
    llm = pd.read_csv(GOC / "data/labeled/llm_labels.csv.gz")
    assert set(llm["label_llm"]) <= LABELS and llm["model"].nunique() == 2
    assert set(labeled["review_id"]) <= set(llm["review_id"])
    # nhãn cuối cùng = lượt 2 nếu có, không thì lượt 1
    lan1, lan2 = llm["model"].unique()
    cuoi = (llm.drop_duplicates(["review_id", "model"], keep="last")
            .pivot(index="review_id", columns="model", values="label_llm"))
    cuoi = cuoi[lan2].fillna(cuoi[lan1])
    assert (labeled.set_index("review_id")["label_llm"] == cuoi.loc[labeled["review_id"]]).all()


@pytest.mark.parametrize("ten", ["02_lam_sach.ipynb", "04_kiem_tra_nhan_eda.ipynb"])
def test_notebook(ten):
    nb = nbformat.read(GOC / ten, as_version=4)
    assert not [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
