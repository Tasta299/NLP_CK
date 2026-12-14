"""Bước 01 (M01) - Crawl toàn bộ đánh giá tiếng Việt từ START_DATE của 10 app ngân hàng trên Google Play.

Chạy: python 01_crawl_google_play.py        (--test: 1 ngân hàng, 300 đánh giá mỗi mức sao)
Kết quả: data/raw/reviews_raw.csv.gz, data/raw/app_meta.csv
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, app, reviews

APPS = {
    "Vietcombank": "com.VCB",
    "BIDV": "com.vnpay.bidv",
    "VietinBank": "com.vietinbank.ipay",
    "Agribank": "com.vnpay.Agribank3g",
    "MB Bank": "com.mbmobile",
    "Techcombank": "vn.com.techcombank.bb.app",
    "Cake": "xyz.be.cake",
    "TNEX": "vn.tnex.consumer",
    "Timo": "io.lifestyle.plus",
    "Liobank": "com.ocb.liobank",
}
DIGITAL_ONLY = ["Cake", "TNEX", "Timo", "Liobank"]
START_DATE = datetime(2024, 1, 1)
LANG, COUNTRY = "vi", "vn"
PAGE_SIZE, SLEEP, MAX_RETRY = 200, 0.3, 3
OUT_DIR = Path(__file__).parent / "data" / "raw"


def fetch_page(app_id, star, token):
    for attempt in range(1, MAX_RETRY + 1):
        try:
            if token is None:
                return reviews(app_id, lang=LANG, country=COUNTRY, sort=Sort.NEWEST,
                               count=PAGE_SIZE, filter_score_with=star)
            return reviews(app_id, continuation_token=token)
        except Exception as e:
            if attempt == MAX_RETRY:
                raise RuntimeError(f"{app_id} {star}★: lỗi {MAX_RETRY} lần liên tiếp") from e
            print(f"    lỗi {type(e).__name__}, thử lại lần {attempt}")
            time.sleep(5 * attempt)


def crawl_star(app_id, star, limit=None):
    rows, seen, token = [], set(), None
    while True:
        batch, token = fetch_page(app_id, star, token)
        new = [r for r in batch if r["reviewId"] not in seen]
        if not new:
            break
        seen.update(r["reviewId"] for r in new)
        rows += [r for r in new if r["at"] >= START_DATE]
        if min(r["at"] for r in new) < START_DATE or (limit and len(rows) >= limit):
            break
        time.sleep(SLEEP)
    return rows[:limit] if limit else rows


def to_frame(rows, bank, app_id, star):
    return pd.DataFrame([{
        "review_id": r["reviewId"],
        "bank": bank,
        "app_id": app_id,
        "star": r["score"],
        "content": r["content"],
        "thumbs_up": r["thumbsUpCount"],
        "app_version": r.get("reviewCreatedVersion"),
        "review_date": r["at"],
        "reply_content": r.get("replyContent"),
        "replied_at": r.get("repliedAt"),
        "crawl_star_filter": star,
    } for r in rows])


def crawl_meta(apps):
    meta = []
    for bank, app_id in apps.items():
        a = app(app_id, lang=LANG, country=COUNTRY)
        hist = a.get("histogram") or [None] * 5
        meta.append({"bank": bank, "app_id": app_id, "title": a["title"], "developer": a.get("developer"),
                     "score": a.get("score"), "ratings": a.get("ratings"), "reviews": a.get("reviews"),
                     "installs": a.get("installs"), "version": a.get("version"),
                     **{f"ratings_{i}_star": hist[i - 1] for i in range(1, 6)},
                     "crawled_at": datetime.now().strftime("%Y-%m-%d %H:%M")})
    meta = pd.DataFrame(meta)
    meta.insert(1, "bank_type", meta["bank"].map(lambda b: "digital" if b in DIGITAL_ONLY else "traditional"))
    return meta


def main(test=False):
    apps = dict(list(APPS.items())[:1]) if test else APPS
    out_dir = OUT_DIR.parent / "test" if test else OUT_DIR
    parts_dir = out_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    meta = crawl_meta(apps)
    meta.to_csv(out_dir / "app_meta.csv", index=False, encoding="utf-8-sig")
    print(meta[["bank", "title", "reviews", "score"]].to_string(index=False))

    t0 = time.time()
    for bank, app_id in apps.items():
        for star in range(1, 6):
            part = parts_dir / f"{app_id}_{star}.csv"
            if part.exists():
                continue
            df = to_frame(crawl_star(app_id, star, limit=300 if test else None), bank, app_id, star)
            df.to_csv(part, index=False, encoding="utf-8-sig")
            print(f"{bank:12s} {star}★: {len(df):6d}  ({time.time() - t0:.0f}s)")

    raw = pd.concat([pd.read_csv(p) for p in sorted(parts_dir.glob("*.csv"))], ignore_index=True)
    raw = raw.drop_duplicates("review_id").sort_values(["bank", "review_date"]).reset_index(drop=True)
    raw.insert(2, "bank_type", raw["bank"].map(lambda b: "digital" if b in DIGITAL_ONLY else "traditional"))
    raw.to_csv(out_dir / "reviews_raw.csv.gz", index=False, encoding="utf-8")
    print(f"\nTổng: {len(raw)} đánh giá từ {START_DATE:%d/%m/%Y}")
    print(pd.crosstab(raw["bank"], raw["star"], margins=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    main(parser.parse_args().test)
