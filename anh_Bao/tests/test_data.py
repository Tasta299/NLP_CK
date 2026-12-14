import json
import xml.etree.ElementTree as ET
from pathlib import Path

import nbformat
import pandas as pd
import pytest

GOC = Path(__file__).resolve().parents[1]
MC = GOC / "data/manual_check"
LABELS = {"negative", "neutral", "positive"}
LABEL_VI = {"negative": "Tiêu cực", "neutral": "Trung tính", "positive": "Tích cực"}
STAR_TO_LABEL = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}
START_DATE = pd.Timestamp("2024-01-01")
LATEST_FIRST_DATE = pd.Timestamp("2024-02-15")   # mỗi (ngân hàng × sao) phải lùi tới gần START_DATE


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(GOC / "data/raw/reviews_raw.csv.gz", parse_dates=["review_date"], low_memory=False)


@pytest.fixture(scope="module")
def labeled():
    return pd.read_csv(GOC / "data/labeled/reviews_labeled.csv", parse_dates=["review_date"])


@pytest.fixture(scope="module")
def tasks():
    return json.loads((MC / "label_studio_tasks.json").read_text(encoding="utf-8"))


def test_raw(raw):
    assert raw["review_id"].is_unique
    assert not {"userName", "userImage"} & set(raw.columns)
    assert (raw["star"] == raw["crawl_star_filter"]).all()
    assert (raw["review_date"] >= START_DATE).all()
    assert raw.groupby(["bank", "star"])["review_date"].min().max() <= LATEST_FIRST_DATE
    meta = pd.read_csv(GOC / "data/raw/app_meta.csv")
    assert set(raw["bank"]) == set(meta["bank"]) and len(meta) == 10


def test_clean_and_schema(labeled, raw):
    clean = pd.read_csv(GOC / "data/interim/reviews_clean.csv.gz")
    assert list(labeled.columns) == ["review_id", "bank", "bank_type", "star", "label", "label_model", "label_star",
                                     "check_sample", "label_check", "content", "n_words", "review_date", "app_version",
                                     "thumbs_up", "has_reply"]
    assert set(clean["review_id"]) == set(labeled["review_id"])
    assert labeled["review_id"].is_unique and set(labeled["review_id"]) <= set(raw["review_id"])
    assert (labeled["n_words"] >= 1).all()
    assert labeled["content"].str.lower().is_unique


def test_labels(labeled):
    assert labeled["label"].notna().all() and set(labeled["label"]) == LABELS
    assert (labeled["star"].map(STAR_TO_LABEL) == labeled["label_star"]).all()
    llm = pd.read_csv(GOC / "data/labeled/llm_labels.csv.gz")
    assert set(llm["label_llm"]) <= LABELS and llm["model"].nunique() == 2
    assert set(labeled["review_id"]) <= set(llm["review_id"])
    lan1, lan2 = llm["model"].unique()
    assert set(labeled["label_model"]) == {lan1, lan2}
    cuoi = (llm.drop_duplicates(["review_id", "model"], keep="last")
            .pivot(index="review_id", columns="model", values="label_llm"))
    cuoi = cuoi[lan2].fillna(cuoi[lan1])
    assert (labeled.set_index("review_id")["label"] == cuoi.loc[labeled["review_id"]]).all()


def test_check_sample(labeled, tasks):
    mau = labeled[labeled["check_sample"]]
    ids = [t["data"]["review_id"] for t in tasks]
    # bỏ trùng giữ một bản sao khác của vài nội dung trong mẫu, nên mẫu còn lại là phần giao
    assert len(ids) == 1500 and set(mau["review_id"]) <= set(ids) and len(mau) >= 1450
    assert labeled["label_check"].notna().sum() == len(mau) and set(mau["label_check"]) <= LABELS
    ls = json.loads((MC / "label_studio_tasks_llm.json").read_text(encoding="utf-8"))
    nhan = mau.set_index("review_id")["label"].map(LABEL_VI)
    assert len(ls) == len(mau)
    for t in ls:
        assert t["predictions"][0]["result"][0]["value"]["choices"][0] == nhan[t["data"]["review_id"]]
    choices = ET.parse(MC / "label_studio_config.xml").getroot().find("Choices")
    assert {c.get("value") for c in choices.findall("Choice")} == set(LABEL_VI.values())


def test_notebook_and_figures():
    nb = nbformat.read(GOC / "02_gan_nhan_EDA.ipynb", as_version=4)
    assert not [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    for i in (1, 2):
        assert list((GOC / "figures").glob(f"h{i}_*.png")), f"thiếu hình {i}"
