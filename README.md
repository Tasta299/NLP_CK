# NLP_CK
LINK APP Ở ĐÂY: https://banking-review.streamlit.app/
| Folder | Chi tiết file |
| :--- | :--- |
| **anh Bảo** | **M01**: Crawl dữ liệu từ Google Play.<br> **M02**: Xử lý gán nhãn, thống kê và trực quan hóa EDA.
| **Phương** | **M03–M04:** M03: Xây dựng chương trình tiền xử lý văn bản.<br>M04: Xây dựng phương pháp vector hóa văn bản.
| **Thành** | **M05:** Xây dựng ba mô hình học máy: Logistic Regression, Linear SVM, Random Forest; đánh giá và so sánh kết quả. phát triển ứng dụng Banking Review Intelligence
| **Khang** | **M06–M07:** Xây dựng mô hình LSTM và phát triển ứng dụng Banking Review Intelligence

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
M03 đồng thời xuất bảng phân bố nhãn
`phuong/data/processed/label_distribution.csv`, gồm tổng số mẫu và số lượng,
tỷ lệ phần trăm từng nhãn trong mỗi split; và
`phuong/data/processed/preprocessing_summary.csv`, thống kê số review đầu vào,
số review giữ lại và số bị loại vì không còn token.

Chạy M04 trên kết quả M03:

```bash
py -3.13 phuong/vectorize_reviews.py
```

M04 chỉ fit FastText trên tập train. Các mô hình học máy và học sâu dùng chung
embedding FastText 100 chiều, không kết hợp TF-IDF. Thư mục
`phuong/data/vectorized/` chứa:

- `fasttext_{train,validation,test}.npz`: `X_sentence` (Mean Pooling, chuẩn
  hóa L2) cho mô hình học máy và `X_sequences` (token IDs) cho BiLSTM.
  Trong `fasttext_train.npz`, `sample_weights` được căn chỉnh theo thứ tự mẫu
  và tính theo công thức `N / (K * n_i)` từ nhãn tập train. Mã huấn luyện cần
  truyền trường này vào `sample_weight` khi gọi `fit`.
- OOV trong `X_sentence` dùng vector subword do Gensim FastText sinh ra; nếu
  không có subword khả dụng thì dùng vector fallback. `X_sequences` vẫn ánh xạ
  OOV về ID 1 để giữ tương thích với Embedding Layer hiện tại của BiLSTM.
- `labels_{train,validation,test}.npz`: `review_ids` và `labels` theo đúng thứ
  tự hàng trong các đặc trưng tương ứng.
- `embedding_matrix.npy` và `vocabulary.json`: embedding FastText và ánh xạ từ
  token sang ID cho BiLSTM; padding có ID 0, token ngoài vocabulary có ID 1.
- `metadata.json`: kích thước và thông tin các đặc trưng FastText.

Kiểm tra:

```bash
py -3.13 -m pytest phuong/tests -q
```
