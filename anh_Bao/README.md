# M01–M02: Thu thập, làm sạch và gán nhãn dữ liệu

Đánh giá tiếng Việt của 10 ứng dụng ngân hàng trên Google Play (từ 01/01/2024), gán nhãn cảm xúc
`negative` / `neutral` / `positive` theo nội dung. Kết quả bàn giao cho M03 là `data/labeled/reviews_labeled.csv`.

## Các bước

Chạy theo đúng thứ tự số. Mỗi bước đọc đầu ra của bước trước.

| Bước | File | Việc làm | Đầu ra |
| :--- | :--- | :--- | :--- |
| 01 | `01_crawl_google_play.py` | Crawl đánh giá có chữ của 10 app, theo từng mức sao | `data/raw/reviews_raw.csv.gz`, `data/raw/app_meta.csv` |
| 02 | `02_lam_sach.ipynb` | Chuẩn hoá Unicode; bỏ đánh giá không có chữ, viết bằng hệ chữ khác, spam quảng cáo vay; bỏ trùng | `data/interim/reviews_clean.csv.gz` |
| 03 | `03_gan_nhan_llm.py` | Gán nhãn theo nội dung bằng LLM qua Message Batches API, hai lượt | `data/labeled/llm_labels.csv.gz` |
| 04 | `04_kiem_tra_nhan_eda.ipynb` | Ghép nhãn, so sánh với số sao, phân bố nhãn, độ dài đánh giá | `data/labeled/reviews_labeled.csv` |

Số dòng qua từng bước: 199.032 đánh giá thô → 117.137 đánh giá sau làm sạch
(bỏ 733 không có chữ, 16 viết bằng hệ chữ khác, 676 spam, 80.470 trùng nội dung).

Phân bố nhãn: `negative` 89.779 (76,6%), `neutral` 6.471 (5,5%), `positive` 20.887 (17,8%).

## Cách chạy

```bash
pip install -r anh_Bao/requirements.txt
cd anh_Bao
python 01_crawl_google_play.py              # không cần chạy lại: data/raw/ đã có trong repo
# mở 02_lam_sach.ipynb (Jupyter hoặc VS Code), chọn Run All
python 03_gan_nhan_llm.py                   # lượt 1; cần ANTHROPIC_API_KEY trong biến môi trường
python 03_gan_nhan_llm.py --lan2            # lượt 2: gán lại các đánh giá dễ sai
# mở 04_kiem_tra_nhan_eda.ipynb, chọn Run All
```

Nhãn của bước 03 đã có sẵn trong `data/labeled/llm_labels.csv.gz`, nên muốn tái tạo file bàn giao chỉ cần chạy bước 02 và 04.
Khoá API đặt bằng lệnh `export ANTHROPIC_API_KEY=...` trong terminal, không ghi vào code hay repo.

## File bàn giao `data/labeled/reviews_labeled.csv`

| Cột | Ý nghĩa |
| :--- | :--- |
| `review_id` | Mã đánh giá do Google Play cấp (duy nhất) |
| `bank` | Ngân hàng: Vietcombank, BIDV, VietinBank, Agribank, MB Bank, Techcombank, Cake, TNEX, Timo, Liobank |
| `bank_type` | `traditional` (ngân hàng truyền thống) hoặc `digital` (ngân hàng số) |
| `star` | Số sao người dùng chấm (1–5); không dùng làm đặc trưng khi huấn luyện |
| `label_llm` | **Nhãn huấn luyện**: `negative`, `neutral`, `positive` |
| `content` | Nội dung đánh giá (đã chuẩn hoá Unicode NFKC, bỏ khoảng trắng thừa; chưa tiền xử lý) |
| `n_words` | Số từ của đánh giá |
| `review_date` | Thời điểm đánh giá (lần chỉnh sửa gần nhất) |
| `app_version` | Phiên bản app khi viết đánh giá (có thể trống) |
| `thumbs_up` | Số lượt người khác bấm "hữu ích" |
| `has_reply` | Ngân hàng đã phản hồi đánh giá hay chưa |

## Đối chứng nhãn `data/labeled/mau_200_nguoi_ra_soat.csv`

200 đánh giá chọn ngẫu nhiên (`random_state=2026`) từ file bàn giao. Người rà soát đọc nội dung (không xem số sao),
giữ nhãn LLM nếu đúng, sửa nếu sai; kết quả ở cột `label_human`. Cột `label_star` là nhãn suy từ số sao
(1–2 sao `negative`, 3 sao `neutral`, 4–5 sao `positive`).

| Cặp nhãn | Số đánh giá | Tỉ lệ trùng | Kappa |
| :--- | ---: | ---: | ---: |
| `label_llm` và `label_human` | 200 | 98,0% | 0,950 |
| `label_star` và `label_human` | 200 | 78,0% | 0,546 |
| `label_llm` và `label_star` (toàn bộ file bàn giao) | 117.137 | 83,7% | 0,627 |

## Kiểm tra tự động

`tests/test_data.py` kiểm tra dữ liệu thô, file bàn giao, nhãn và notebook. CI (`.github/workflows/m01-m02-kiem-tra.yml`)
chạy ruff, pytest, chạy lại bước 02 và 04, rồi so để chắc dữ liệu tái tạo y hệt bản đã commit.

```bash
pip install -r anh_Bao/requirements-dev.txt
cd anh_Bao && ruff check . && pytest tests -q
```
