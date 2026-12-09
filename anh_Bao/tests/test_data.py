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
MAX_PER_GROUP = 2000


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(GOC / "data/raw/reviews_raw.csv.gz", parse_dates=["review_date"], low_memory=False)


@pytest.fixture(scope="module")
def labeled():
    return pd.read_csv(GOC / "data/labeled/reviews_labeled.csv", parse_dates=["review_date"])


@pytest.fixture(scope="module")
def tasks():
    return json.loads((MC / "label_studio_tasks.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def nd():
    return pd.read_csv(MC / "content_labels.csv")


def test_raw(raw):
    assert raw["review_id"].is_unique
    assert not {"userName", "userImage"} & set(raw.columns)
    assert (raw["star"] == raw["crawl_star_filter"]).all()
    assert (raw["review_date"] >= START_DATE).all()
    assert raw.groupby(["bank", "star"])["review_date"].min().max() <= LATEST_FIRST_DATE
    meta = pd.read_csv(GOC / "data/raw/app_meta.csv")
    assert set(raw["bank"]) == set(meta["bank"]) and len(meta) == 10


def test_labeled_schema(labeled, raw):
    assert list(labeled.columns) == ["review_id", "bank", "bank_type", "star", "label", "check_sample", "label_content",
                                     "label_ls", "content", "n_words", "review_date", "app_version", "thumbs_up",
                                     "has_reply"]
    assert labeled["review_id"].is_unique
    assert set(labeled["review_id"]) <= set(raw["review_id"])


def test_labeled_rules(labeled):
    assert (labeled["star"].map(STAR_TO_LABEL) == labeled["label"]).all()
    assert (labeled["n_words"] >= 2).all()
    assert labeled["content"].str.lower().is_unique
    assert labeled.groupby(["bank", "star"]).size().max() <= MAX_PER_GROUP
    for col in ["label_content", "label_ls"]:
        assert set(labeled[col].dropna()) <= LABELS


def test_check_sample(labeled, tasks, nd):
    mau = labeled[labeled["check_sample"]]
    assert (mau["label"].value_counts() == 500).all()
    ids = [t["data"]["review_id"] for t in tasks]
    assert set(ids) == set(mau["review_id"]) and len(ids) == 1500
    assert all(set(t["data"]) == {"review_id", "bank", "text"} for t in tasks)
    assert set(nd["review_id"]) == set(ids)
    theo_id = lambda d: d.set_index("review_id")["label_content"].sort_index()  # noqa: E731
    assert theo_id(mau).equals(theo_id(nd))


def test_label_studio_files(nd):
    choices = ET.parse(MC / "label_studio_config.xml").getroot().find("Choices")
    assert {c.get("value") for c in choices.findall("Choice")} == set(LABEL_VI.values())
    goi_y = nd.set_index("review_id")["label_content"].map(LABEL_VI)
    tasks = json.loads((MC / "label_studio_tasks_prelabeled.json").read_text(encoding="utf-8"))
    co_goi_y = ["predictions" in t for t in tasks]
    assert co_goi_y == [False] * 300 + [True] * 1200
    for t in tasks[300:]:
        assert t["predictions"][0]["result"][0]["value"]["choices"][0] == goi_y[t["data"]["review_id"]]


def test_annotation_export(labeled):
    path = MC / "annotation.json"
    if not path.exists():
        pytest.skip("chưa có annotation.json từ Label Studio")
    items = json.loads(path.read_text(encoding="utf-8"))
    assert len(items) == 1500 and all(len(i["annotations"]) == 1 for i in items)
    assert labeled["label_ls"].notna().sum() == len(items)


def test_notebook_and_figures():
    nb = nbformat.read(GOC / "02_gan_nhan_EDA.ipynb", as_version=4)
    assert not [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    for i in range(1, 10):
        assert list((GOC / "figures").glob(f"h{i}_*.png")), f"thiếu hình {i}"
