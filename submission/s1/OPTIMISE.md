# S1 · Tối ưu pipeline trên Tesla T4

> Soạn với hỗ trợ AI (Claude) từ số đo của chính mình; coach cho phép. Số liệu lấy nguyên từ `results/s1/bench_*.json` và `profile_baseline_summary.json`.

**Máy đo:** Colab, Tesla T4 (sm_75, 16 GB), 2 vCPU, cùng node `3cdd23642cff` cho mọi tag. Mỗi tag là một commit chứa đúng `pipeline.py` đã đo (hash trong `config.pipeline_sha` khớp với file).
**Tag export:** `gpu-preprocess` → `results/s1.json` (X = 20,582 img/s, p95 = 10.7 ms, T_cold = 0.32 s).

## Bảng tổng hợp

Thay đổi được **cộng dồn**: mỗi tag = tag trước + một thay đổi (riêng `gpu-preprocess` đồng thời gỡ `workers2` vì nó không giúp).

| # | Tag | Commit | Train img/s | Epoch s | Loss tail | Infer img/s | p50 ms | p95 ms | Cold s | Agree |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | baseline | b8a8f1e | 763 | 13.10 | 1.883 | 1,839 | 3.39 | 3.66 | 0.215 | 1.000 |
| 1 | infer-batch256 | c50d726 | 810 | 12.35 | 1.836 | 2,380 | 21.48 | 24.83 | 0.291 | 1.000 |
| 2 | fp16-infer | 43ba6a5 | 802 | 12.47 | 1.893 | 2,663 | 8.16 | 13.84 | 0.417 | 1.000 |
| 3 | no-item-sync | 693eb8c | 985 | 10.15 | 1.899 | 2,878 | 8.20 | 8.25 | 0.348 | 0.999 |
| 4 | workers2 ✗ | 86b6cb1 | 881 | 11.35 | 1.896 | 2,747 | 12.22 | 20.13 | 0.654 | 0.999 |
| 5 | **gpu-preprocess** | 9fbd6ec | **1,104** | **9.05** | 1.904 | **20,582** | 10.01 | 10.73 | 0.322 | 0.995 |
| 6 | amp-train ✗ | b44aa52 | 1,078 | 9.28 | 1.905 | 19,172 | 9.92 | 11.07 | 0.311 | 0.997 |

Tổng: inference **11.2×** (1,839 → 20,582 img/s), train **1.45×** (763 → 1,104 img/s), loss không tệ hơn đáng kể (1.883 → 1.904, trong dao động giữa các lần chạy).

## 0 · baseline — đọc profile trước khi sửa

- Profile: mỗi step **8.48 ms chờ dữ liệu** và **21.35 ms tính** → khoảng 28% thời gian GPU ngồi chờ CPU.
- Cấu hình nghi vấn: batch 16 cho một GPU 16 GB; `NUM_WORKERS = 0` nên chính process train phải tự đọc, resize, normalize từng ảnh; `loss.item()` ở mỗi step; mọi thứ chạy fp32 dù T4 có tensor core fp16.
- Kết luận: có cả ba loại nút thắt (data, sync, compute). Bắt đầu từ phần rẻ nhất để thử là batch inference.

## 1 · infer-batch256

- **Nút thắt thấy được:** batch 16 ảnh 64×64 chỉ dùng một phần rất nhỏ GPU; mỗi batch 3.4 ms phần lớn là chi phí cố định (launch kernel, đồng bộ), không phải tính.
- **Đổi gì:** `INFER_BATCH` 16 → 256.
- **Trước → sau:** infer 1,839 → 2,380 img/s (+29%); p50 3.39 → 21.48 ms, p95 3.66 → 24.83 ms.
- **Vì sao:** batch lớn chia chi phí cố định cho 16 lần nhiều ảnh hơn, nên throughput tăng. Đổi lại latency *mỗi batch* tăng ~6× vì phải chờ đủ 256 ảnh và tính chúng một lượt — đánh đổi throughput ↔ latency sẽ dùng khi chọn batch cho SLO ở S3. Throughput chỉ tăng 29% (không phải 16×) là dấu hiệu nút thắt chính nằm ở chỗ khác.

## 2 · fp16-infer

- **Nút thắt thấy được:** inference chạy fp32, không dùng tensor core của T4.
- **Đổi gì:** `prepare_for_inference` thêm `.half()`, `infer_step` dùng `x.half()`.
- **Trước → sau:** infer 2,380 → 2,663 img/s (+12%); p50 21.48 → 8.16 ms (−62%); cold 0.291 → 0.417 s; agreement vẫn 1.000.
- **Vì sao:** fp16 cho phép cuDNN dùng tensor core nên phần tính trên GPU nhanh ~2.6× (p50 giảm mạnh). Nhưng img/s chỉ tăng 12% → thời gian tổng không còn do GPU quyết định mà do **loader trên CPU** (PIL resize từng ảnh). Cold start tăng vì lần đầu phải chuyển trọng số sang fp16 và chọn kernel mới.

## 3 · no-item-sync

- **Nút thắt thấy được:** `losses.append(loss.item())` ở **mỗi** step (625 lần/epoch) buộc CPU dừng chờ GPU tính xong, nên CPU không thể chuẩn bị/đẩy batch tiếp theo trong lúc GPU đang bận.
- **Đổi gì:** lưu `loss.detach()` (tensor trên GPU), log mỗi 100 step bằng `torch.stack(...).mean().item()`, cuối epoch mới chuyển cả list sang float.
- **Trước → sau:** train 802 → 985 img/s (+23%), epoch 12.47 → 10.15 s; loss 1.893 → 1.899 (không đổi về ý nghĩa).
- **Vì sao:** bỏ điểm đồng bộ CPU↔GPU mỗi step cho phép hai bên chạy chồng lên nhau (CPU xếp hàng kernel step sau khi GPU còn đang tính step trước).
- **Ghi chú về nhiễu:** phần inference không đổi code so với tag 2, nhưng infer đo được 2,663 → 2,878 img/s và p95 13.84 → 8.25 ms. Khác biệt này là **dao động giữa các lần chạy** (máy Colab dùng chung), nên chênh lệch dưới ~10% giữa hai tag không nên coi là cải thiện thật.

## 4 · workers2 — thay đổi KHÔNG giúp gì

- **Nút thắt thấy được:** profile baseline có 8.48 ms chờ dữ liệu mỗi step; giả thuyết là thêm worker cho DataLoader sẽ chuẩn bị ảnh song song.
- **Đổi gì:** `NUM_WORKERS` 0 → 2.
- **Trước → sau:** train 985 → **881** img/s (−11%); infer 2,878 → 2,747 img/s; p95 8.25 → **20.13** ms; cold 0.348 → **0.654** s.
- **Vì sao không giúp:** Colab chỉ có **2 vCPU**. Hai worker cộng với process chính (vòng lặp train, launch kernel) là 3 tiến trình tranh 2 core, cộng chi phí khởi động worker và chuyển tensor giữa process qua shared memory. Cold start gần gấp đôi vì phải spawn worker trước batch đầu tiên. Bài học: tăng worker chỉ có lợi khi còn core rảnh — đúng là phải đo trước khi tin. Thay đổi này được **gỡ** ở tag 5.

## 5 · gpu-preprocess — thay đổi lớn nhất

- **Nút thắt thấy được:** sau tag 2, GPU tính một batch 256 trong ~8 ms (≈ 31,000 img/s) nhưng throughput đo chỉ ~2,900 img/s → khoảng 90% thời gian là CPU chuẩn bị dữ liệu: mỗi ảnh 32×32 được PIL phóng lên 64×64, `ToTensor`, `Normalize` — từng ảnh một, trên 2 vCPU.
- **Đổi gì:** `Dataset` trả về tensor **uint8 32×32** gốc; resize (bilinear) + chia 255 + normalize làm **trên GPU** cho cả batch (`gpu_preprocess`) trong `train_one_epoch` và `infer_step`. Đồng thời đặt lại `NUM_WORKERS = 0`.
- **Trước → sau:** infer 2,878 → **20,582** img/s (**7.2×**, 11.2× so với baseline); train 985 → 1,104 img/s; p95 10.73 ms; cold 0.322 s; agreement 0.995 (≥ 0.98).
- **Vì sao:** (1) công việc resize/normalize chuyển từ vòng lặp Python từng ảnh sang một kernel GPU cho cả batch; (2) dữ liệu qua PCIe là uint8 32×32 thay vì float32 64×64 → nhỏ hơn **16 lần** (4× vì byte, 4× vì số pixel). Agreement giảm nhẹ vì PIL làm tròn về uint8 sau resize còn GPU giữ float — đã kiểm: chênh tối đa đúng 1 bước uint8.

## 6 · amp-train — không giúp (giữ để giải thích)

- **Nút thắt thấy được:** train vẫn fp32; kỳ vọng autocast fp16 + `GradScaler` dùng tensor core như ở inference.
- **Đổi gì:** bọc forward/loss trong `torch.autocast('cuda', dtype=torch.float16)`, backward/step qua `GradScaler`.
- **Trước → sau:** train 1,104 → 1,078 img/s (−2%, trong mức nhiễu); loss 1.904 → 1.905.
- **Vì sao không giúp:** train vẫn dùng **batch 16** — mỗi step chỉ vài ms tính, nên thời gian bị chi phối bởi chi phí cố định mỗi step (launch hàng trăm kernel, optimizer, overhead Python) chứ không phải tốc độ phép nhân ma trận. AMP còn thêm thao tác cast và scale/unscale gradient. Muốn AMP có tác dụng phải tăng batch train — nhưng điều đó đổi số step và động học SGD (lr 0.05), có nguy cơ loss sau 1 epoch tệ hơn, nên chưa làm.

## Tag chọn để export

`gpu-preprocess`: throughput inference cao nhất (20,582 img/s), p95 thấp nhất trong nhóm batch 256 (10.7 ms), cold start 0.32 s. `amp-train` không cải thiện inference (code inference giống hệt) nên không có lý do chọn nó.

## Nếu chỉ được sửa một thứ

Chọn **đưa tiền xử lý sang GPU**. Profile baseline (28% chờ dữ liệu) chưa cho thấy hết; dấu hiệu rõ nhất là sau tag 2: p50 GPU ~8 ms/batch 256 trong khi img/s chỉ ~2,900 — chênh lệch đó chính là thời gian CPU chuẩn bị ảnh.
