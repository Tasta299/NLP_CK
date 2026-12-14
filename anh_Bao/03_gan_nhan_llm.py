"""Bước 03 (M02) - Gán nhãn cảm xúc cho toàn bộ đánh giá bằng LLM theo nội dung (không đưa số sao vào câu lệnh).

Dùng Message Batches API (xử lý bất đồng bộ, chi phí bằng một nửa gọi thường).
Khoá API đặt trong biến môi trường ANTHROPIC_API_KEY ở terminal, không ghi vào code hay repo.

Lượt 1 (model nhỏ) gán mọi đánh giá. Lượt 2 (model lớn hơn) gán lại các đánh giá dễ sai:
nhãn lượt 1 khác nhãn suy từ số sao, hoặc là neutral. Nhãn cuối cùng lấy lượt 2 nếu có.

Chạy:  python 03_gan_nhan_llm.py [--limit 200]          lượt 1: gán phần còn thiếu
       python 03_gan_nhan_llm.py --lan2 [--limit 200]   lượt 2: gán lại phần dễ sai
       Chạy lại sẽ tiếp tục batch đang chờ hoặc gửi phần còn thiếu.
Đầu vào: data/interim/reviews_clean.csv.gz (bước 02_lam_sach.ipynb tạo)
Đầu ra:  data/labeled/llm_labels.csv.gz (review_id, label_llm, model), mỗi lượt một dòng
"""

import argparse
import json
import time
from pathlib import Path

import anthropic
import pandas as pd
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

GOC = Path(__file__).parent
INP = GOC / "data/interim/reviews_clean.csv.gz"
OUT = GOC / "data/labeled/llm_labels.csv.gz"
PENDING = GOC / "data/labeled/_batch_dang_cho.json"   # batch đã gửi, chưa lấy kết quả (không commit)
MODEL_1 = "claude-haiku-5-5"
MODEL_2 = "claude-sonnet-5-5"
STAR_TO_LABEL = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}
PER_REQUEST = 100        # số đánh giá trong một lần gọi
LABELS = ["negative", "neutral", "positive"]

HUONG_DAN = """Bạn gán nhãn cảm xúc cho đánh giá tiếng Việt về ứng dụng ngân hàng trên Google Play.
Chỉ dựa vào nội dung chữ (không có số sao). Mỗi đánh giá nhận đúng một nhãn:
- negative: ý chính là phàn nàn, báo lỗi, không dùng được, chê phí, chê dịch vụ hoặc chăm sóc khách hàng;
  kể cả khi có khen nhẹ nhưng trọng tâm là chê.
- neutral: câu hỏi, đề nghị, góp ý không rõ thái độ, khen và chê ngang nhau, mô tả trung lập,
  nội dung không liên quan hoặc không hiểu được.
- positive: ý chính là khen, hài lòng, cảm ơn, đánh giá tốt; góp ý nhẹ nhưng tổng thể hài lòng.
Chú ý viết tắt và không dấu (ko = không, đc = được, tk = tài khoản, ck = chuyển khoản).
Đánh giá ngắn hoặc gõ sai vẫn suy theo ý: "ok", "ooke", "tốt", "hữu it" (= hữu ích) là positive.
Từ lóng, chửi thề ("dell", "đéo", "vãi") đi kèm chê, câu mỉa mai, đòi bỏ tính năng hoặc phản đối phí,
chính sách ("nuốt ít thôi", "sai lắm") là negative. Câu hỏi kèm báo lỗi, không làm được việc là negative.
Mỗi dòng đầu vào có dạng "<id>\\t<đánh giá>". Trả về nhãn cho mọi id, giữ đúng id."""

SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "label": {"type": "string", "enum": LABELS}},
        "required": ["id", "label"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False,
}


def tao_request(custom_id, texts, model):
    noi_dung = "\n".join(f"{i}\t{t}" for i, t in enumerate(texts))
    return Request(custom_id=custom_id, params=MessageCreateParamsNonStreaming(
        model=model, max_tokens=16000, system=HUONG_DAN,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": noi_dung}]))


def gui_batch(client, con, model):
    nhom = {f"r{k}": con.iloc[s:s + PER_REQUEST] for k, s in enumerate(range(0, len(con), PER_REQUEST))}
    batch = client.messages.batches.create(
        requests=[tao_request(cid, g["content"].tolist(), model) for cid, g in nhom.items()])
    PENDING.write_text(json.dumps({"batch_id": batch.id, "model": model,
                                   "ids": {cid: g["review_id"].tolist() for cid, g in nhom.items()}}))
    print(f"Đã gửi batch {batch.id}: {len(nhom)} request, {len(con)} đánh giá")


def lay_ket_qua(client):
    cho = json.loads(PENDING.read_text())
    while (b := client.messages.batches.retrieve(cho["batch_id"])).processing_status != "ended":
        print(f"  đang xử lý: {b.request_counts.processing} request còn lại   ", end="\r")
        time.sleep(30)
    dong, loi, tok_in, tok_out = [], 0, 0, 0
    for r in client.messages.batches.results(cho["batch_id"]):
        ids = cho["ids"][r.custom_id]
        if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
            loi += len(ids)
            continue
        msg = r.result.message
        tok_in, tok_out = tok_in + msg.usage.input_tokens, tok_out + msg.usage.output_tokens
        text = next(c.text for c in msg.content if c.type == "text")
        nhan = {x["id"]: x["label"] for x in json.loads(text)["labels"]}
        dong += [(rid, nhan[i]) for i, rid in enumerate(ids) if i in nhan]
        loi += sum(i not in nhan for i in range(len(ids)))
    moi = pd.DataFrame(dong, columns=["review_id", "label_llm"]).assign(model=cho["model"])
    moi.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    PENDING.unlink()
    print(f"\nNhận {len(moi)} nhãn, {loi} đánh giá lỗi (chạy lại để gửi lại). "
          f"Token: vào {tok_in:,}, ra {tok_out:,}")


def can_gan(lan2):
    df = pd.read_csv(INP, usecols=["review_id", "star", "content"])
    nhan = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["review_id", "label_llm", "model"])
    if not lan2:
        return df[~df["review_id"].isin(nhan["review_id"])], MODEL_1
    lan1 = nhan[nhan["model"] == MODEL_1].drop_duplicates("review_id", keep="last").set_index("review_id")["label_llm"]
    df["lan1"] = df["review_id"].map(lan1)
    de_sai = (df["lan1"] != df["star"].map(STAR_TO_LABEL)) | (df["lan1"] == "neutral")
    da_gan_lai = df["review_id"].isin(nhan.loc[nhan["model"] == MODEL_2, "review_id"])
    return df[df["lan1"].notna() & de_sai & ~da_gan_lai], MODEL_2


def main(limit=None, lan2=False):
    # chỉ nhận nén gzip: tránh lỗi khi máy cài gói brotli cũ (brotlipy)
    client = anthropic.Anthropic(default_headers={"Accept-Encoding": "gzip"})
    if not PENDING.exists():
        con, model = can_gan(lan2)
        print(f"Cần gán {len(con)} đánh giá (model {model})")
        if limit:
            con = con.sample(min(limit, len(con)), random_state=42)
        if con.empty:
            return
        gui_batch(client, con, model)
    lay_ket_qua(client)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="chỉ gán thử n đánh giá (lấy ngẫu nhiên)")
    ap.add_argument("--lan2", action="store_true", help="lượt 2: gán lại phần dễ sai bằng model lớn hơn")
    a = ap.parse_args()
    main(a.limit, a.lan2)
