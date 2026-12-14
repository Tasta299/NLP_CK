# NLP_CK

| Folder | Chi tiết file |
| :--- | :--- |
| **anh Bảo** | **M01**: Crawl dữ liệu từ Google Play.<br> **M02**: Xử lý gán nhãn, thống kê và trực quan hóa EDA.
| **Phương** | **M03–M04:** M03: Xây dựng chương trình tiền xử lý văn bản.<br>M04: Xây dựng phương pháp vector hóa văn bản.
| **Thành** | **M05:** Xây dựng ba mô hình học máy: Logistic Regression, Linear SVM, Random Forest; đánh giá và so sánh kết quả.
| **Khang** | **M06–M07:** Xây dựng mô hình LSTM và phát triển ứng dụng Banking Review Analyzer

## M01–M02: Thu thập, làm sạch và gán nhãn

Thư mục `anh_Bao/`, gồm 4 bước chạy theo thứ tự số: `01_crawl_google_play.py` → `02_lam_sach.ipynb` →
`03_gan_nhan_llm.py` → `04_kiem_tra_nhan_eda.ipynb`. File bàn giao cho M03 là
`anh_Bao/data/labeled/reviews_labeled.csv` (117.137 đánh giá, cột nhãn `label_llm`).
Chi tiết từng bước, cách chạy và mô tả cột: [`anh_Bao/README.md`](anh_Bao/README.md).

## M03–M04: Tiền xử lý và vector hóa

Dùng Python 3.13 (Python 3.15 hiện chưa build được các dependency native
Underthesea/Gensim) và cài dependencies từ thư mục gốc:

```bash
py -3.13 -m pip install -r phuong/requirements.txt
```

Chạy M03 trên dữ liệu đã gán nhãn của M02:

```bash
py -3.13 phuong/preprocess_reviews.py
```

M03 xuất `phuong/data/processed/reviews_cleaned.csv`, giữ nguyên các cột gốc và
bổ sung `processed_text` cùng `split` (stratified 80/10/10, seed 42). Pipeline
chuẩn hóa Unicode/teencode, tách từ bằng Underthesea, lọc stopword và ghép từ
phủ định với từ kế tiếp; các từ phủ định được giữ lại. Dòng không còn token
sau xử lý được loại khỏi dữ liệu.

Chạy M04 trên kết quả M03:

```bash
py -3.13 phuong/vectorize_reviews.py
```

M04 chỉ fit FastText và TF-IDF trên tập train. Thư mục
`phuong/data/vectorized/` chứa TF-IDF vectorizer, ma trận embedding FastText,
từ điển token và các file `features_{train,validation,test}.npz`. Mỗi file
features có `review_ids`, `labels`, `X_weighted` (trung bình FastText có trọng
số TF-IDF cho M05) và `X_sequences` (token IDs cho M06); padding có ID 0 và
token chưa gặp có ID 1.

Kiểm tra:

```bash
py -3.13 -m pytest phuong/tests -q
```
