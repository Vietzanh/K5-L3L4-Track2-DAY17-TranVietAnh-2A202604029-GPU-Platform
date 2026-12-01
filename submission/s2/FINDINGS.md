# S2 · Findings

> Soạn với hỗ trợ AI (Claude) từ số đo của chính mình; coach cho phép. Số liệu lấy nguyên từ `results/s2/*.json`.

**Máy đo:** laptop Windows 11, 16 logical CPU, Python 3.13.5, start method `spawn`, `n_workers = 8`.
Dự đoán commit `85b543a` trước lần chạy matrix đầu tiên; không sửa sau khi đo.

## 1 · Dự đoán so với số đo (speed-up so với sequential, n = 8)

Nguồn: `results/s2/matrix.json` (sequential: W1 1.95 s, W2 1.86 s, W3 6.81 s).

| Việc | Cách chạy | Dự đoán | Đo được | Lệch |
|---|---|---:|---:|---|
| W1 Python thuần | threads | 0.95× | **0.96×** | đúng |
| | processes | 3.5× | **2.55×** | đoán cao |
| | async | 1.0× | **0.98×** | đúng |
| W2 sha256 (C) | threads | 5.0× | **2.49×** | **đoán cao nhiều** |
| | processes | 3.0× | **2.55×** | gần đúng |
| | async | 1.0× | **1.06×** | đúng |
| W3 chờ IO 60 ms | threads | 7.5× | **7.88×** | đúng |
| | processes | 5.0× | **5.26×** | đúng |
| | async | 7.5× | **7.41×** | đúng |

**Phần đoán đúng — vì sao:** W1 bằng threads/async không nhanh hơn vì Python thuần giữ GIL: tại mỗi thời điểm chỉ một thread chạy bytecode, còn async chạy mọi thứ trong một thread và hàm W1 không có `await` nào để nhường. W3 với threads/async đạt gần 8× vì khi chờ socket GIL được nhả, 8 yêu cầu chờ chồng lên nhau: 96 × 60 ms ≈ 5.8 s chia 8 ≈ 0.72 s + chi phí kết nối.

**Các ô đoán sai:**

- **W2 threads (5.0 → 2.49×).** `hashlib` có nhả GIL khi băm khối lớn (1 MB/lần update), nên threads *có* song song thật — hướng đoán đúng, độ lớn sai. Hai lý do: (1) sha256 trên 160 MB là việc đọc bộ nhớ liên tục, 8 core cùng kéo dữ liệu thì băng thông bộ nhớ/cache chung thành giới hạn; (2) laptop giảm xung nhịp khi nhiều core cùng chạy (turbo boost chỉ giữ được với 1–2 core), và 16 logical CPU là 8 core vật lý có hyper-threading nên 8 thread nặng không được 8 core "nguyên". Bằng chứng là kết quả **dao động mạnh**: lần chạy matrix đầu tiên (trước khi sửa processes) W2 threads đo được **6.30×**, lần sau 2.49× — cùng code, khác trạng thái nhiệt/xung của máy. Bài học: một lần đo trên laptop chưa đủ để kết luận độ lớn, chỉ đủ để kết luận hướng.
- **W1 processes (3.5 → 2.55×).** Processes là cách duy nhất tránh được GIL cho Python thuần, nhưng chỉ có 16 task (~0.12 s/task) nên thời gian song song thật rất ngắn so với chi phí cố định: spawn 8 interpreter mới trên Windows, mỗi process import lại module, pickle hàm và tham số qua pipe. Cộng thêm cùng hiệu ứng giảm xung khi nhiều core bận.

## 2 · Đường scaling W1 và Amdahl

Nguồn: `results/s2/scale_w1_processes.json`.

| n process | Thời gian | S(n) | Hiệu suất S(n)/n | Amdahl với s = 0.164 |
|---:|---:|---:|---:|---:|
| 1 | 2.40 s | 1.00 | 100% | 1.00 |
| 2 | 1.33 s | 1.80 | 90% | 1.72 |
| 4 | 0.82 s | 2.93 | 73% | 2.68 |
| 8 | 0.67 s | 3.61 | 45% | 3.73 |

Fit bình phương tối thiểu `S(n) = 1 / (s + (1 − s)/n)` cho **s ≈ 0.16**, tức khoảng 16% thời gian chạy hành xử như phần tuần tự, và speed-up tối đa lý thuyết là 1/s ≈ **6.1×** dù có bao nhiêu process.

Phần "không song song được" ở đây không nằm trong bản thân W1 (16 task độc lập hoàn toàn) mà là **chi phí của cách chạy**: khởi động process `spawn` và import lại module, pickle/gửi task và nhận kết quả, chờ task cuối cùng (16 task chia 8 process là 2 lượt, task nào chậm hơn kéo dài cả lượt), cộng hiệu ứng phần cứng (hyper-threading, giảm xung) mà Amdahl gộp chung vào `s`. Hệ quả cho thiết kế: thêm process cho bước tiền xử lý Python sau ~4 process thì hiệu suất rơi dưới 75%; muốn scale tiếp nên giảm chi phí cố định (pool sống lâu, task lớn hơn) hoặc scale ra nhiều máy.

Ghi chú: S(8) trong lệnh scale (3.61×) khác ô W1/processes trong matrix (2.55×) vì hai lần đo khác thời điểm và mốc so sánh khác nhau (scale so với 1 *process*, matrix so với chạy tuần tự trong process chính — không có chi phí spawn).

## 3 · Shard

Nguồn: `results/s2/shard.json`. 6,000 kiện, 4 process: xử lý đúng một lần **6,000**, trùng **0**, mất **0**, lệch tải **1.02×** (1,464 – 1,535 kiện mỗi worker).

Hai lỗi đã sửa trong `lab/s2/shard.py`:
1. **Khóa chia theo kho** (`HCM`, `HN`, …): 9/20 kho là HCM nên một worker gánh gần một nửa số kiện. Đổi sang khóa là toàn bộ mã kiện (duy nhất cho mỗi kiện) → phân tán đều.
2. **`hash()` của Python không ổn định giữa process:** chuỗi được băm với salt ngẫu nhiên mỗi lần khởi động interpreter (`PYTHONHASHSEED`), nên mỗi process `spawn` tính ra chủ sở hữu khác nhau → kiện bị mất hoặc trùng. Lỗi này chỉ xuất hiện khi các process không chung bộ nhớ. Đổi sang `zlib.crc32`, kết quả giống nhau ở mọi process và mọi máy.

## 4 · Policy A (CPU, kiểu HPA) so với policy B (queue)

Nguồn: `results/s2/autoscale_cpu_sim.json`, `autoscale_queue_sim.json` — cùng trace seed 1642, cùng `T_cold = 0.32 s` lấy từ `results/s1.json`.

| | A · CPU | B · queue |
|---|---:|---:|
| p95 thời gian chờ | **219 s** | **3 s** |
| Tỉ lệ task chờ quá SLO 2 s | 96.6% | 10.4% |
| Worker-giây | 305 | 525 |
| Task-giây trễ quá SLO | 260,140 | 251 |
| **Chi phí** (worker-s + 0.2 × trễ) | **52,333** | **575** |
| Số lần đổi quy mô | 0 | 7 |

**Vì sao A không phản ứng:** việc của worker là IO-bound; một worker bận 100% chỉ dùng ~15% CPU. Policy A nhắm CPU 60%, nên dù hàng đợi lên hàng trăm task, CPU vẫn ≤ 15% < mục tiêu → HPA kết luận "đang thừa" và **không scale lần nào**. Nó tiết kiệm worker-giây (305) nhưng khách chờ trung vị vài phút; chi phí trễ chiếm gần hết. CPU không phải tín hiệu của tải khi nút thắt là chờ IO.

**Policy B làm gì** (`policy_queue`):
- Ước lượng tốc độ đến λ ≈ số task đã phục vụ + mức tăng hàng đợi trong khoảng quyết định, làm mượt 50/50 để không dao động theo nhiễu Poisson.
- Số worker cần = λ / capacity + backlog / (capacity × horizon), horizon ≥ một cold start (không có lý do lên kế hoạch xả nhanh hơn lúc worker mới kịp Ready), thêm 10% headroom.
- Worker đang khởi động đã nằm trong `ready + starting` nên không bị gọi hai lần.
- Scale-down chỉ xuống mức cao nhất được đề xuất trong cửa sổ ≥ max(15 s, cold start), tránh tắt worker rồi phải trả cold start lại.

B dùng **nhiều worker-giây hơn 72%** (525 so với 305) nhưng giảm trễ ~1,000 lần, nên tổng chi phí rẻ hơn **~91×**.

**Khi cold start dài:** trên các seed công khai với `T_cold = 40 s` (`python run.py grade`), p95 của B tăng lên ~32–35 s: burst kéo dài 8–15 s, ngắn hơn một cold start, nên worker mới Ready khi burst đã qua — không policy phản ứng nào cứu được, chỉ có headroom sẵn (min replicas cao hơn) hoặc giảm cold start. Chi phí của B so với policy tham chiếu trên 6 trường hợp công khai: ×1.02, ×1.09, ×0.97, ×1.09, ×1.18, ×1.03 (≤ 1.25). Kiểm thêm 160 tổ hợp seed 100–139 × cold 10/20/30/40 s: B rẻ hơn A trong mọi trường hợp (trung vị chi phí B/A = 0.16), nên policy không phụ thuộc vào trace công khai.
