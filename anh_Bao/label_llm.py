"""M02 - Gán nhãn cảm xúc cho toàn bộ đánh giá bằng LLM theo nội dung (không đưa số sao vào câu lệnh).

Dùng Message Batches API (xử lý bất đồng bộ, chi phí bằng một nửa gọi thường).
Khoá API đặt trong biến môi trường ANTHROPIC_API_KEY ở terminal, không ghi vào code hay repo.

Chạy:  python label_llm.py --limit 200   chạy thử 200 đánh giá
       python label_llm.py               gán phần còn thiếu; chạy lại sẽ tiếp tục batch đang chờ hoặc gửi phần còn thiếu
Đầu vào: data/interim/reviews_clean.csv.gz (notebook 02 tạo)
Đầu ra:  data/labeled/llm_labels.csv.gz (review_id, label_llm, model)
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
MODEL = "claude-haiku-5-5"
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


def tao_request(custom_id, texts):
    noi_dung = "\n".join(f"{i}\t{t}" for i, t in enumerate(texts))
    return Request(custom_id=custom_id, params=MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=8000, system=HUONG_DAN,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": noi_dung}]))


def gui_batch(client, con):
    nhom = {f"r{k}": con.iloc[s:s + PER_REQUEST] for k, s in enumerate(range(0, len(con), PER_REQUEST))}
    batch = client.messages.batches.create(
        requests=[tao_request(cid, g["content"].tolist()) for cid, g in nhom.items()])
    PENDING.write_text(json.dumps({"batch_id": batch.id,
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
    moi = pd.DataFrame(dong, columns=["review_id", "label_llm"]).assign(model=MODEL)
    moi.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    PENDING.unlink()
    print(f"\nNhận {len(moi)} nhãn, {loi} đánh giá lỗi (chạy lại để gửi lại). "
          f"Token: vào {tok_in:,}, ra {tok_out:,}")


def main(limit=None):
    # chỉ nhận nén gzip: tránh lỗi khi máy cài gói brotli cũ (brotlipy)
    client = anthropic.Anthropic(default_headers={"Accept-Encoding": "gzip"})
    if not PENDING.exists():
        df = pd.read_csv(INP, usecols=["review_id", "content"])
        da_co = set(pd.read_csv(OUT)["review_id"]) if OUT.exists() else set()
        con = df[~df["review_id"].isin(da_co)]
        print(f"Tổng {len(df)}, đã có nhãn {len(da_co)}, cần gán {len(con)} (model {MODEL})")
        if limit:
            con = con.sample(min(limit, len(con)), random_state=42)
        if con.empty:
            return
        gui_batch(client, con)
    lay_ket_qua(client)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="chỉ gán thử n đánh giá (lấy ngẫu nhiên)")
    main(ap.parse_args().limit)
