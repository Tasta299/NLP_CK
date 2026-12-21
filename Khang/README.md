# M06 — Xây dựng, Huấn luyện và Lựa chọn Mô hình Học sâu (BiLSTM & MLP)

## 1. Mục tiêu
Notebook thực hiện bước **M06** trong đồ án *Phân tích cảm xúc (Sentiment Analysis) bình luận tiếng Việt của người dùng đối với ứng dụng ngân hàng số trên Google Play*:
* Xây dựng, huấn luyện và tinh chỉnh mô hình học sâu trên **hai bộ biểu diễn độc lập** từ M04: **FastText** (`X_sequences`) và **TF-IDF** (`tfidf_*.npz`).
* Khảo sát không gian chiều giảm của TF-IDF qua **`TruncatedSVD`** (dùng **Elbow point** xác định vùng ứng viên và tối ưu trực tiếp theo **Validation Macro-F1**).
* Tổng quát hóa chiến lược xử lý mất cân bằng lớp qua tham số mũ $w_c(\alpha) = (w_{c,\text{balanced}})^\alpha$ với $\alpha \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$.
* Theo dõi trực tiếp `classification_report` (Precision, Recall, F1 của từng lớp `negative`, `neutral`, `positive`) để giải thích tác động của `class_weight`.
* Lựa chọn mô hình tốt nhất dựa trên **`Macro-F1`** trên tập **Validation** (giữ kín tập **Test** cho M07) và xuất artifact bàn giao cho **M07 (Đánh giá & So sánh)** và **M08 (Streamlit)**.

---

## 2. Dữ liệu đầu vào (từ M04)
Dữ liệu nạp từ `../phuong/data/vectorized/` (seed cố định `42`, TensorFlow `2.22.0`, chạy CPU):
* **Nhãn (`labels_{train,validation,test}.npz`):** 3 lớp `['negative', 'neutral', 'positive']`, mã hóa `{0, 1, 2}` qua `LabelEncoder`.
  * Tập Validation: `11.710` mẫu (`negative`: `8.978`, `neutral`: `645`, `positive`: `2.087`).
  * `class_weight (alpha=0.0 / None)`: `None`
  * `class_weight (alpha=0.5 / sqrt)`: `{0: 0.659, 1: 2.46, 2: 1.367}`
  * `class_weight (alpha=1.0 / balanced)`: `{0: 0.435, 1: 6.052, 2: 1.87}`
* **FastText (`fasttext_{train,validation,test}.npz` & `embedding_matrix.npy`):**
  * `X_sequences` shape: `(93684, 31)` (độ dài trung bình `10.33`, P95 = `31`, P99 = `31`).
  * `embedding_matrix` shape: `(35545, 100)`.
* **TF-IDF (`tfidf_{train,validation,test}.npz`):**
  * Ma trận thưa unigram + bigram, shape: `(93684, 359660)`.

---

## 3. Cơ sở thiết kế kiến trúc & Thực nghiệm

### 3.1. Tại sao dùng MLP đại diện cho nhánh TF-IDF thay vì BiLSTM?
* **`TF-IDF + SVD`** là vector đặc trưng tĩnh cấp văn bản (*document-level vector*), **không có thứ tự từ hay trục thời gian**. Việc ép vector tĩnh vào `BiLSTM` (kể cả `1-step`) không tạo ra ý nghĩa ngữ pháp tuần tự.
* Thực nghiệm đối chứng `Exp.2.2` (`BiLSTM 1-step, 64u`) trên `SVD-192` chỉ đạt **`Macro-F1 = 0.7619`** (với `sqrt`) và **`0.7327`** (với `balanced`), thấp hơn `MLP` trên cùng đầu vào (`0.7682`–`0.7738`).
* Do đó, **`MLP`** là đại diện học sâu phù hợp nhất cho biểu diễn tĩnh `TF-IDF`, còn **`BiLSTM`** là đại diện học sâu tuần tự cho chuỗi `FastText`.

### 3.2. Quy trình chọn số chiều `TruncatedSVD` cho TF-IDF
* Khảo sát phương sai tích lũy (**Explained Variance**):
  | `n_components` ($k$) | Phương sai tích lũy |
  | :---: | :---: |
  | 64 | 8.11% |
  | 128 | 11.88% |
  | 192 (Điểm Elbow làm tròn) | 14.54% |
  | 256 | 16.58% |
  | 384 | 19.71% |
  | **512 (Tối ưu theo Macro-F1)** | **22.01%** |
* Do **Explained Variance** là thước đo không giám sát (không đồng nghĩa với khả năng phân loại cảm xúc), điểm Elbow (`k=192`) chỉ dùng làm vùng ứng viên ban đầu. Bước `Exp.2.3` quét trực tiếp $k \in \{128, 192, 256, 384, 512\}$ theo **Validation Macro-F1** (cố định `MLP 256u, alpha=0.5`) và chọn được **`best_k = 512` (`Macro-F1 = 0.7885`)**.

---

## 4. Kết quả thực nghiệm trên tập Validation (`11.710` mẫu)

### 4.1. Nhánh FastText + BiLSTM (`Exp.1.1` → `Exp.1.4`)

| Model | ClassWeight | Accuracy | Precision | Recall | Macro-F1 | Neutral P / R / F1 | Prediction Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiLSTM (128u, frozen)** | **alpha=0.25** | **0.9478** | **0.8355** | **0.8499** | **0.8423** | **0.5986 / 0.6496 / 0.6230** | **5.9490** |
| BiLSTM (128u, frozen) | alpha=0.0 | 0.9496 | 0.8497 | 0.8346 | 0.8416 | 0.6569 / 0.5938 / 0.6238 | 7.5833 |
| BiLSTM (128u, frozen) | alpha=0.5 | 0.9393 | 0.8119 | 0.8707 | 0.8351 | — | 7.1156 |
| BiLSTM (64u, frozen) | alpha=0.5 | 0.9392 | 0.8102 | 0.8708 | 0.8351 | — | 6.3402 |
| BiLSTM (64u, fine-tune) | alpha=0.5 | 0.9383 | 0.8119 | 0.8568 | 0.8296 | — | 4.3007 |
| BiLSTM (128u, frozen) | alpha=0.75 | 0.9348 | 0.8025 | 0.8712 | 0.8271 | 0.4890 / 0.7566 / 0.5940 | 8.1235 |
| BiLSTM (128u, fine-tune) | alpha=0.5 | 0.9377 | 0.8081 | 0.8512 | 0.8266 | — | 7.8224 |
| BiLSTM (64u, fine-tune) | alpha=1.0 | 0.9288 | 0.7907 | 0.8584 | 0.8158 | — | 5.8436 |
| BiLSTM (64u, frozen) | alpha=1.0 | 0.9220 | 0.7840 | 0.8784 | 0.8115 | — | 5.5787 |

### 4.2. Nhánh TF-IDF + SVD (`Exp.2.1` → `Exp.2.5`, kết quả đại diện theo từng cấu hình)

| Vectorization | Model | ClassWeight | Accuracy | Precision | Recall | Macro-F1 | Neutral P / R / F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF (SVD-512) | MLP (512u) — *Exp.2.4* | alpha=0.5 | 0.9200 | 0.7752 | 0.8224 | 0.7924 | 0.4471 / 0.6481 / 0.5291 |
| TF-IDF (SVD-512) | MLP (256u) — *Exp.2.3* | alpha=0.5 | 0.9192 | 0.7727 | 0.8149 | 0.7885 | 0.4451 / 0.6279 / 0.5209 |
| **TF-IDF (SVD-512)** | **MLP (512u) — *Exp.2.5 (Đã lưu)*** | **alpha=0.5** | **0.9195** | **0.7703** | **0.8145** | **0.7871** | **0.4397 / 0.6217 / 0.5151** |
| TF-IDF (SVD-512) | MLP (128u) — *Exp.2.4* | alpha=0.5 | 0.9190 | 0.7742 | 0.8030 | 0.7842 | 0.4396 / 0.5984 / 0.5069 |
| TF-IDF (SVD-512) | MLP (512u) — *Exp.2.5* | alpha=0.75 | 0.9123 | 0.7601 | 0.8236 | 0.7821 | 0.4114 / 0.6589 / 0.5066 |
| TF-IDF (SVD-384) | MLP (256u) — *Exp.2.3* | alpha=0.5 | 0.9172 | 0.7656 | 0.7995 | 0.7787 | 0.4315 / 0.5814 / 0.4954 |
| TF-IDF (SVD-512) | MLP (512u) — *Exp.2.5* | alpha=0.0 | 0.9265 | 0.7914 | 0.7664 | 0.7781 | 0.5178 / 0.4512 / 0.4822 |
| TF-IDF (SVD-512) | MLP (512u) — *Exp.2.5* | alpha=0.25 | 0.9213 | 0.7759 | 0.7815 | 0.7779 | 0.4608 / 0.5194 / 0.4883 |
| TF-IDF (SVD-256) | MLP (256u) — *Exp.2.3* | alpha=0.5 | 0.9083 | 0.7508 | 0.7974 | 0.7671 | 0.3906 / 0.5922 / 0.4707 |
| TF-IDF (SVD-192) | MLP (256u) — *Exp.2.3* | alpha=0.5 | 0.9105 | 0.7540 | 0.7800 | 0.7637 | 0.4098 / 0.5426 / 0.4670 |
| TF-IDF (SVD-192) | BiLSTM (1-step, 64u) — *Exp.2.2* | alpha=0.5 | 0.9063 | 0.7497 | 0.7879 | 0.7619 | 0.3845 / 0.5783 / 0.4619 |
| TF-IDF (SVD-128) | MLP (256u) — *Exp.2.3* | alpha=0.5 | 0.9044 | 0.7421 | 0.7903 | 0.7585 | 0.3743 / 0.5814 / 0.4554 |
| TF-IDF (SVD-192) | BiLSTM (1-step, 64u) — *Exp.2.2* | alpha=1.0 | 0.8651 | 0.7202 | 0.8196 | 0.7327 | 0.2828 / 0.7550 / 0.4115 |
| TF-IDF (SVD-192) | MLP (K-best, balanced) — *Exp.2.1* | alpha=1.0 | 0.8607 | 0.7132 | 0.7912 | 0.7177 | 0.2685 / 0.7039 / 0.3887 |

> **Nhận xét chính:**
> 1. **Tác động của $\alpha$ lên lớp `neutral`:** Khi tăng $\alpha$ từ `0.0` $\rightarrow$ `0.75`, **Recall lớp `neutral`** tăng mạnh (từ `0.5938` lên `0.7566` trên FastText; từ `0.4512` lên `0.6589` trên TF-IDF), nhưng **Precision** giảm tương ứng. Điểm cân bằng tốt nhất là **`alpha=0.25`** cho **FastText + BiLSTM** (`Macro-F1 = 0.8423`) và **`alpha=0.5`** cho **TF-IDF (SVD-512) + MLP** (`Macro-F1 = 0.7871` ở lượt lưu `Exp.2.5`, đạt `0.7924` ở `Exp.2.4`).
> 2. **Tăng `k` cho SVD cải thiện rõ rệt khả năng phân loại:** Khi nâng từ `k=192` lên `k=512`, `Macro-F1` tăng từ `0.7637` lên `0.7885` (+2.48%), và ổn định quanh `0.7871`–`0.7924` khi mở rộng `MLP` lên `512u`.
> 3. **FastText + BiLSTM** vượt trội hơn **TF-IDF + MLP** khoảng **`+5.0%`–`+5.5%` Macro-F1**, khẳng định lợi thế của việc mô hình hóa ngữ cảnh hai chiều trên chuỗi từ thực thụ.

---

## 5. Artifact bàn giao (`../Khang/best_models/`)

| Tên file | Mô tả |
| :--- | :--- |
| `best_bilstm_fasttext.keras` | Mô hình tốt nhất nhánh FastText: **`BiLSTM (128u, frozen), alpha=0.25`** (`Macro-F1 = 0.8423`) |
| `best_dl_tfidf.keras` | Mô hình tốt nhất nhánh TF-IDF (lưu từ `Exp.2.5`): **`MLP (512u), SVD-512, alpha=0.5`** (`Macro-F1 = 0.7871`) |
| `tfidf_svd_512.joblib` | Bộ giảm chiều `TruncatedSVD(n_components=512)` đã `fit` trên tập `train` |
| `label_encoder.joblib` | Bộ mã hóa nhãn `LabelEncoder` (`0: negative, 1: neutral, 2: positive`) |
| `svd_explained_variance.png` | Biểu đồ đường cong phương sai tích lũy & điểm khuỷu tay `k = 192` |

*Lưu ý:* Do các file mô hình đều nặng và bị chặn khi push lên Github, hãy truy cập vào link Drive sau để tải về sử dụng (nếu không muốn chạy lại file): [https://drive.google.com/drive/folders/1x6GjF0ts_XyXRxoFwA9KCxsDjtkdqqhP?usp=sharing]

---

## 6. Hướng dẫn sử dụng cho M07 (Đánh giá & So sánh trên tập Test)

```python
import joblib
import numpy as np
import tensorflow as tf
from scipy.sparse import load_npz
from sklearn.metrics import classification_report

DATA_DIR = "../phuong/data/vectorized"
MODEL_DIR = "../Khang/best_models"

# 1. Nạp nhãn test và các bộ chuyển đổi
y_test_raw = np.load(f"{DATA_DIR}/labels_test.npz")["labels"]
le = joblib.load(f"{MODEL_DIR}/label_encoder.joblib")
svd = joblib.load(f"{MODEL_DIR}/tfidf_svd_512.joblib")

# 2. Dự đoán với BiLSTM (FastText)
X_test_seq = np.load(f"{DATA_DIR}/fasttext_test.npz")["X_sequences"]
model_ft = tf.keras.models.load_model(f"{MODEL_DIR}/best_bilstm_fasttext.keras")
y_pred_ft = le.inverse_transform(np.argmax(model_ft.predict(X_test_seq), axis=1))

# 3. Dự đoán với MLP (TF-IDF SVD-512)
X_test_tfidf = load_npz(f"{DATA_DIR}/tfidf_test.npz")
X_test_svd = svd.transform(X_test_tfidf).astype(np.float32)
model_tfidf = tf.keras.models.load_model(f"{MODEL_DIR}/best_dl_tfidf.keras")
y_pred_tfidf = le.inverse_transform(np.argmax(model_tfidf.predict(X_test_svd), axis=1))

# 4. In kết quả đánh giá
print("=== FastText + BiLSTM (Best: 128u, frozen, alpha=0.25) ===")
print(classification_report(y_test_raw, y_pred_ft, digits=4))
print("=== TF-IDF (SVD-512) + MLP (512u, alpha=0.5) ===")
print(classification_report(y_test_raw, y_pred_tfidf, digits=4))
```

---

## 7. M08 — Ứng dụng Streamlit Hỗ trợ CSKH & Theo dõi Mô hình

### 7.1. Mục tiêu & Tính năng chính
Ứng dụng web chạy cục bộ trên **Streamlit** phục vụ trực tiếp hai nhu cầu thực tế của đội ngũ **CSKH** và **Product** ngân hàng số:
1. **Phân tích tức thời (Single Review):**
   * Nhập một bình luận mới và cho phép chuyển đổi giữa **5 mô hình** đại diện:
     * **2 mô hình Học sâu (M06):** `BiLSTM (FastText - 128u, frozen, alpha=0.25)`, `MLP (TF-IDF SVD-512 - 512u, alpha=0.5)`.
     * **3 mô hình Học máy mặc định (Sklearn):** `LinearSVC (TF-IDF, CalibratedClassifierCV)`, `LogisticRegression (FastText)`, `RandomForestClassifier (TF-IDF)`.
   * Hiển thị nhãn dự đoán (`negative` / `neutral` / `positive`), **độ tin cậy dự đoán** ($P_{\max} = \max(p_{\text{neg}}, p_{\text{neu}}, p_{\text{pos}})$), biểu đồ xác suất 3 lớp và **nhãn hành động CSKH** theo quy tắc *Cost-Sensitive Triage*:
     | Nhãn dự đoán | Điều kiện xác suất | Hành động CSKH đề xuất |
     | :--- | :---: | :--- |
     | `negative` | $P(\text{neg}) \ge 0.80$ (tùy chỉnh qua slider) | 🔴 Ưu tiên cao — Phản hồi ngay |
     | `negative` | $P(\text{neg}) < 0.80$ | 🟠 Cần kiểm tra thủ công |
     | `neutral` | Mọi mức | 🟡 Theo dõi / Ghi nhận góp ý |
     | `positive` | Mọi mức | 🟢 Tích cực — Lưu trữ / Cảm ơn |
   * Xử lý an toàn hai trường hợp biên: từ ngoài từ điển (**OOV** gán `ID = 1` cho FastText, tự bỏ qua cho TF-IDF) và câu vượt **`max_len = 31`** (cắt tự động với `truncating="post"` theo P95/P99 của dữ liệu huấn luyện).
2. **Thông số mô hình & Từ khóa nổi bật:**
   * Bảng so sánh và **grouped bar chart** đối chiếu `Accuracy` và `Macro-F1` của cả 5 mô hình trên tập Validation (`11.710` mẫu).
   * Thống kê **Top 20 từ khóa đặc trưng theo từng nhãn** dựa trên điểm TF-IDF trung bình (giá trị nằm khoảng `0.0073 – 0.0225` do đặc thù trung bình cộng trên ma trận thưa `359.660` chiều, dùng để xếp hạng mức độ nổi bật tương đối giữa các từ khóa trong cùng nhãn).

### 7.2. Đồng bộ tiền xử lý với M03 & M04
Ứng dụng **`import` trực tiếp** các hàm từ `../phuong/preprocess_reviews.py` (M03) và `../phuong/vectorize_reviews.py` (M04) để đảm bảo không lệch đặc trưng khi suy luận:
* Chuẩn hóa Unicode `NFC`, `casefold`, thay URL, sửa từ điển `TEENCODE`.
* Tách từ tiếng Việt bằng `underthesea`, lọc `STOPWORDS` và gộp từ phủ định (`không_tốt`, `chưa_nhận`...).
* Đầu vào `TF-IDF` nhận chuỗi `processed_text` đã tách từ; đầu vào `LogisticRegression (FastText)` dùng vector trung bình có **chuẩn hóa L2** (`_l2_normalize_sentence_features`).

### 7.3. Cấu trúc tệp M08 & Artifact bổ sung
```text
├── best_models/
│   ├── best_bilstm_fasttext.keras    # M06
│   ├── best_dl_tfidf.keras           # M06
│   ├── tfidf_svd_512.joblib          # M06
│   ├── label_encoder.joblib          # M06
│   ├── ml_tfidf_linearsvc.joblib     # Sinh bởi train_ml_models.py
│   ├── ml_fasttext_logreg.joblib     # Sinh bởi train_ml_models.py
│   ├── ml_tfidf_rf.joblib            # Sinh bởi train_ml_models.py
│   ├── model_metrics_val.csv         # Bảng tổng hợp hiệu năng cho Tab 2
│   └── top_keywords.json             # Top 20 từ khóa TF-IDF theo lớp
├── train_ml_models.py                # Huấn luyện 3 mô hình ML & xuất thống kê
├── app.py                            # Ứng dụng Streamlit (M08)
└── requirements.txt                  # Danh sách thư viện để tái lập môi trường
```

### 7.4. Hướng dẫn cài đặt & chạy ứng dụng
> *Lưu ý:* Không push thư mục môi trường ảo .venv/ lên GitHub (thêm .venv/ vào .gitignore).

```Bash
# 1. Tạo và kích hoạt môi trường ảo mới
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Huấn luyện 3 mô hình ML mặc định & xuất thông số (chỉ chạy 1 lần)
python train_ml_models.py

# 4. Khởi chạy Streamlit App
streamlit run app.py
```