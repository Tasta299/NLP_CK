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

M03 đọc cột nhãn `label_llm` của M02 và xuất
`phuong/data/processed/reviews_cleaned.csv`, giữ nguyên cột nhãn này cùng các
cột đầu vào khác, đồng thời bổ sung `processed_text` và `split` (stratified
80/10/10, seed 42). Pipeline
chuẩn hóa Unicode/teencode, tách từ bằng Underthesea, lọc stopword và ghép từ
phủ định với từ kế tiếp; các từ phủ định được giữ lại. Dòng không còn token
sau xử lý được loại khỏi dữ liệu.

Chạy M04 trên kết quả M03:

```bash
py -3.13 phuong/vectorize_reviews.py
```

M04 fit TF-IDF và FastText riêng biệt, chỉ trên tập train. TF-IDF dùng
unigram và bigram (`ngram_range=(1, 2)`) trên văn bản đã được M03 tách token.
Thư mục
`phuong/data/vectorized/` chứa:

- `tfidf_{train,validation,test}.npz`: ma trận CSR TF-IDF chuẩn scipy, dùng
  riêng làm đầu vào cho Logistic Regression, Linear SVM hoặc Random Forest.
- `labels_{train,validation,test}.npz`: `review_ids` và `labels` theo đúng thứ
  tự hàng trong ma trận TF-IDF tương ứng.
- `fasttext_{train,validation,test}.npz`: vector câu `X_sentence` (trung bình
  không trọng số các embedding FastText) và chuỗi `X_sequences` (token IDs);
  dùng vector câu độc lập cho các mô hình học máy, chuỗi cho BiLSTM.
- `embedding_matrix.npy` và `vocabulary.json`: embedding FastText và ánh xạ từ
  token sang ID cho BiLSTM; padding có ID 0, token ngoài vocabulary có ID 1.
- `tfidf_vectorizer.joblib` và `metadata.json`.

Hai phương pháp không kết hợp: `X_sentence` không dùng trọng số TF-IDF.

Kiểm tra:

```bash
py -3.13 -m pytest phuong/tests -q
```
