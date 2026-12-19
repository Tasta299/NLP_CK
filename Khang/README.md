# M06 — Xây dựng, Huấn luyện và Lựa chọn Mô hình BiLSTM (Deep Learning)

## 1. Mục tiêu
Notebook này thực hiện bước **M06** trong quy trình đồ án *Phân tích cảm xúc (Sentiment Analysis) bình luận tiếng Việt trên ứng dụng ngân hàng số (Google Play)*:
* Xây dựng và huấn luyện mô hình học sâu **BiLSTM (Bidirectional Long Short-Term Memory)** trên **hai phương pháp biểu diễn dữ liệu độc lập** do M04 cung cấp: **FastText** và **TF-IDF**.
* Thử nghiệm cấu hình siêu tham số, áp dụng xử lý mất cân bằng dữ liệu (`class_weight`) và lựa chọn mô hình BiLSTM tốt nhất dựa trên **Macro-F1** trên tập Validation.
* Xuất các artifact (mô hình đã huấn luyện, bộ giảm chiều SVD, LabelEncoder) để bàn giao trực tiếp cho **M07 (So sánh & Đánh giá trên tập Test)** và **M08 (Triển khai ứng dụng Streamlit)**.

---

## 2. Dữ liệu đầu vào (từ M04)
Dữ liệu được nạp từ thư mục `../phuong/data/vectorized/`:
| Tên file | Mô tả | Vai trò trong M06 |
| :--- | :--- | :--- |
| `labels_{train,validation,test}.npz` | Mảng nhãn cảm xúc (`negative`, `neutral`, `positive`) | Mã hóa số nguyên (`0, 1, 2`) qua `LabelEncoder` |
| `fasttext_{train,validation,test}.npz` | Chứa `X_sequences` (chuỗi token IDs) và `X_sentence` | Dùng `X_sequences` làm đầu vào cho BiLSTM (FastText) |
| `embedding_matrix.npy` | Ma trận embedding FastText 100 chiều (`padding=0`, `OOV=1`) | Nạp vào lớp `Embedding` của BiLSTM (FastText) |
| `tfidf_{train,validation,test}.npz` | Ma trận thưa CSR TF-IDF (unigram + bigram) | Giảm chiều bằng `TruncatedSVD` rồi đưa vào BiLSTM (TF-IDF) |

---

## 3. Cơ chế kỹ thuật & Kiến trúc mô hình

### 3.1. Xử lý đầu vào cho 2 bộ Vectorizer
1. **BiLSTM trên FastText (`X_sequences`):**
   * Đầu vào là chuỗi ID từ độ dài cố định `(N, max_len)`.
   * Lớp `Embedding` nạp trọng số từ `embedding_matrix.npy` với `mask_zero=True` để bỏ qua các token padding (`ID=0`).
2. **BiLSTM trên TF-IDF (`TruncatedSVD` + Reshape):**
   * Vì TF-IDF là ma trận thưa có số chiều rất lớn, việc ép kiểu đặc (`.toarray()`) để đưa trực tiếp vào lớp LSTM sẽ gây tràn bộ nhớ RAM (OOM).
   * Giải pháp: Sử dụng **`TruncatedSVD`** (phân rã giá trị suy biến rút gọn — LSA) để nén trực tiếp ma trận thưa xuống `256` chiều đặc trên tập `train`, sau đó `reshape` thành `(N, 16, 16)` (`16 timesteps x 16 features/step`) làm đầu vào 3D cho BiLSTM.

### 3.2. Kiến trúc mạng BiLSTM
Cả hai mô hình đều sử dụng chung phần lõi phân loại để đảm bảo so sánh công bằng:
* **FastText:** `Input(max_len)` $\rightarrow$ `Embedding(100d, mask_zero=True)` $\rightarrow$ `BiLSTM(units, return_sequences=True)` $\rightarrow$ `GlobalMaxPooling1D` $\rightarrow$ `Dropout` $\rightarrow$ `Dense(64, relu)` $\rightarrow$ `Dropout` $\rightarrow$ `Dense(3, softmax)`
* **TF-IDF:** `Input(16, 16)` $\rightarrow$ `BiLSTM(units, return_sequences=True)` $\rightarrow$ `GlobalMaxPooling1D` $\rightarrow$ `Dropout` $\rightarrow$ `Dense(64, relu)` $\rightarrow$ `Dropout` $\rightarrow$ `Dense(3, softmax)`

> **Ghi chú:** Lớp `GlobalMaxPooling1D` được sử dụng thay vì chỉ lấy trạng thái ẩn cuối cùng nhằm giữ lại tín hiệu cảm xúc mạnh nhất ở bất kỳ vị trí nào trong câu (ví dụ các cụm phủ định như *không_tốt*, *rất_tệ*).

### 3.3. Huấn luyện, Tối ưu hóa & Kiểm soát Overfitting
* **Thư viện:** TensorFlow / Keras (dễ đọc, tối ưu API cho việc lưu/nạp mô hình sang M08).
* **Hàm mất mát (Loss):** `sparse_categorical_crossentropy` kết hợp với **`class_weight='balanced'`** để tăng trọng số phạt đối với các lớp thiểu số (đặc biệt là lớp `neutral`), giúp tối ưu **Macro-F1**.
* **Thuật toán tối ưu (Optimizer):** `Adam` (`learning_rate = 1e-3`), tự động điều chỉnh tốc độ học cho từng tham số.
* **Callbacks kiểm soát quá trình học:**
  * `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`: Dừng sớm khi loss trên tập validation không giảm sau 3 epoch và khôi phục bộ trọng số tốt nhất.
  * `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)`: Giảm một nửa tốc độ học khi quá trình hội tụ chậm lại.
* **Cấu hình thử nghiệm:**
  * `64u` / `128u`: Số nơ-ron (chiều hidden state) ở **mỗi chiều** của BiLSTM (đầu ra hai chiều là `128` hoặc `256`).
  * `frozen emb` (`trainable=False`) so với `fine-tune emb` (`trainable=True`) trên FastText để đánh giá hiệu quả của việc cập nhật vector từ theo miền ngân hàng số.
* **Chống rò rỉ dữ liệu (Data Leakage):** Tập `Test` hoàn toàn **không** được sử dụng trong suốt quá trình chọn siêu tham số và dừng sớm ở M06.

---

## 4. Đầu ra bàn giao (Outputs)
Sau khi chạy xong `BiLSTM.ipynb`, đầu ra sẽ bao gồm các mô hình để thành viên thực hiện **M07** sử dụng:

| Tên file | Mô tả |
| :--- | :--- |
| `best_bilstm_fasttext.keras` | Mô hình BiLSTM tốt nhất huấn luyện trên FastText (lựa chọn theo Macro-F1 validation) |
| `best_bilstm_tfidf.keras` | Mô hình BiLSTM tốt nhất huấn luyện trên TF-IDF (SVD-256) |
| `tfidf_svd_256.joblib` | Đối tượng `TruncatedSVD` đã `fit` trên tập `train` (dùng `.transform()` cho tập `test` ở M07 và văn bản mới ở M08) |
| `label_encoder.joblib` | Đối tượng `LabelEncoder` dùng để ánh xạ ngược dự đoán số (`0, 1, 2`) về nhãn chữ (`negative`, `neutral`, `positive`) |

Do các file này đều nặng và bị chặn khi push lên Github, hãy truy cập vào link Drive sau để tải về sử dụng (nếu không muốn chạy lại file): [(https://drive.google.com/drive/folders/1x6GjF0ts_XyXRxoFwA9KCxsDjtkdqqhP?usp=sharing)]

---

## 5. Hướng dẫn dành cho thành viên M07 (Đánh giá & So sánh)

Để đánh giá công bằng trên tập **Test** (`*_test.npz`) cùng với 3 mô hình ML từ M05, thành viên M07 thực hiện theo đoạn code mẫu sau:

```python
import joblib
import numpy as np
import tensorflow as tf
from scipy.sparse import load_npz
from sklearn.metrics import classification_report, confusion_matrix, f1_score

DATA_DIR = "../phuong/data/vectorized"
MODEL_DIR = "./saved_models_bilstm"

# 1. Nạp nhãn và công cụ chuyển đổi
y_test_raw = np.load(f"{DATA_DIR}/labels_test.npz")["labels"]
le = joblib.load(f"{MODEL_DIR}/label_encoder.joblib")
svd = joblib.load(f"{MODEL_DIR}/tfidf_svd_256.joblib")

# 2. Dự đoán với BiLSTM (FastText)
X_test_seq = np.load(f"{DATA_DIR}/fasttext_test.npz")["X_sequences"]
model_ft = tf.keras.models.load_model(f"{MODEL_DIR}/best_bilstm_fasttext.keras")
y_pred_ft = le.inverse_transform(np.argmax(model_ft.predict(X_test_seq), axis=1))

# 3. Dự đoán với BiLSTM (TF-IDF SVD)
X_test_tfidf = load_npz(f"{DATA_DIR}/tfidf_test.npz")
X_test_svd_3d = svd.transform(X_test_tfidf).astype(np.float32).reshape(-1, 16, 16)
model_tfidf = tf.keras.models.load_model(f"{MODEL_DIR}/best_bilstm_tfidf.keras")
y_pred_tfidf = le.inverse_transform(np.argmax(model_tfidf.predict(X_test_svd_3d), axis=1))

# 4. Đánh giá
print("=== BiLSTM FastText ===")
print(classification_report(y_test_raw, y_pred_ft, digits=4))
print("=== BiLSTM TF-IDF (SVD) ===")
print(classification_report(y_test_raw, y_pred_tfidf, digits=4))
```