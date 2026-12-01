# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Trần Việt Anh
- MSSV: 2A202604029
- Lớp: L3L4-Track2
- Email: 26ai.anhtv2@vinuni.edu.vn
- Link repo bài nộp: https://github.com/Vietzanh/K5-L3L4-Track2-DAY17-TranVietAnh-2A202604029-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường S1: Google Colab, **Tesla T4** (sm_75, 16 GB), driver 580.82.07, CUDA 13.0, cuDNN 9.28, PyTorch 2.14.1+cu130, 2 vCPU — [env.json](../../results/env.json)
- Môi trường S2/S3: laptop Windows 11, 16 logical CPU, Python 3.13.5 — [local.json](../../results/local.json)
- Nguồn S1: **số đo GPU thật của mình** trên Colab, không dùng fixture.

## 2. Tóm tắt cách làm

1. **CP1:** tạo `submission/student.txt`, kiểm tra laptop (spawn, IO server đạt) và GPU Colab (T4 nhận diện được).
2. **CP2 – S1:** đo baseline + profile trước khi sửa, rồi tối ưu `lab/s1/pipeline.py` theo từng tag, mỗi tag một thay đổi và một commit. Phát hiện quan trọng nhất: sau khi tăng batch và dùng fp16, GPU tính một batch trong ~8 ms nhưng throughput chỉ ~2,900 img/s → nút thắt là CPU resize ảnh bằng PIL. Đưa tiền xử lý lên GPU cho inference **11.2×** baseline.
3. **CP3 – S2:** ghi và commit dự đoán trước khi đo; chạy matrix (4 ô lỗi có chủ đích), sửa spawn/pickle/async để đạt 12/12; đo đường scaling W1 và fit Amdahl.
4. **CP4 – S2:** sửa hai lỗi chia dữ liệu (khóa lệch theo kho, `hash()` không ổn định giữa process); viết `policy_queue` scale theo hàng đợi.
5. **CP5 – S3:** thiết kế scale ứng dụng phân loại ảnh kiện hàng LogiX-VN lên 100 trạm, dùng số đo S1/S2 làm đầu vào sizing.

Đã hoàn thành CP1–CP5. Giới hạn bằng chứng: S1 đo trên Colab dùng chung (có nhiễu giữa các lần chạy, đã ghi nhận trong OPTIMISE); một số con số S3 là giả định chưa đo (đánh dấu "cần đo" trong DESIGN).

## 3. Kết quả và bằng chứng

### S1 — GPU

Phân tích: [STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · kết quả export: [s1.json](../../results/s1.json)

| Tag | Commit | Raw benchmark | Train img/s | Infer img/s | p95 ms |
|---|---|---|---:|---:|---:|
| baseline | b8a8f1e | [bench_baseline.json](../../results/s1/bench_baseline.json), [profile](../../results/s1/profile_baseline_summary.json) | 763 | 1,839 | 3.66 |
| infer-batch256 | c50d726 | [bench_infer-batch256.json](../../results/s1/bench_infer-batch256.json) | 810 | 2,380 | 24.83 |
| fp16-infer | 43ba6a5 | [bench_fp16-infer.json](../../results/s1/bench_fp16-infer.json) | 802 | 2,663 | 13.84 |
| no-item-sync | 693eb8c | [bench_no-item-sync.json](../../results/s1/bench_no-item-sync.json) | 985 | 2,878 | 8.25 |
| workers2 ✗ | 86b6cb1 | [bench_workers2.json](../../results/s1/bench_workers2.json) | 881 | 2,747 | 20.13 |
| **gpu-preprocess** (export) | 9fbd6ec | [bench_gpu-preprocess.json](../../results/s1/bench_gpu-preprocess.json) | 1,104 | **20,582** | 10.73 |
| amp-train ✗ | b44aa52 | [bench_amp-train.json](../../results/s1/bench_amp-train.json) | 1,078 | 19,172 | 11.07 |

Tag export: `gpu-preprocess` (commit 6918342) → X = 20,582 img/s, p95 10.7 ms, T_cold = 0.32 s.

Thay đổi không giúp ích: **workers2** — train giảm 985 → 881 img/s, p95 tăng 8.25 → 20.13 ms, cold start 0.35 → 0.65 s, vì Colab chỉ có 2 vCPU nên 2 worker DataLoader tranh core với process chính. Thêm **amp-train** không giúp (1,104 → 1,078 img/s) vì train vẫn batch 16, thời gian bị chi phối bởi chi phí cố định mỗi step chứ không phải phép tính.

### S2 — Cụm worker

Dự đoán: [predictions.yaml](../../submission/s2/predictions.yaml), commit **85b543a** — trước commit matrix 12/12 (1f0adb3) và trước lần chạy matrix đầu tiên. Phân tích: [FINDINGS.md](../../submission/s2/FINDINGS.md) · tổng hợp: [s2.json](../../results/s2.json)

- **Spawn:** [demo_spawn.py](../../lab/s2/demo_spawn.py) chạy sạch dưới `spawn` (thêm guard `__main__`).
- **Matrix 12/12:** [matrix.json](../../results/s2/matrix.json) — W1 processes 2.55×, W2 threads 2.49×, W3 threads 7.88× / async 7.41×; code ở [executors.py](../../lab/s2/executors.py).
- **Scaling W1:** [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) — S(1/2/4/8) = 1.00 / 1.80 / 2.93 / 3.61, Amdahl **s ≈ 0.16**.
- **Shard:** [shard.json](../../results/s2/shard.json) — 6,000 kiện, 0 trùng, 0 mất, lệch tải 1.02×; code ở [shard.py](../../lab/s2/shard.py).
- **Policy:** [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) — p95 chờ 219 s vs 3 s, chi phí 52,333 vs 575; code ở [policy.py](../../lab/s2/policy.py).

### S3 — Thiết kế scale

Ứng dụng: **phân loại ảnh kiện hàng LogiX-VN cho 100 trạm** (dùng lại model ở S1).

- [design.yaml](../../submission/s3/design.yaml) · [DESIGN.md](../../submission/s3/DESIGN.md)
- Manifest: [classifier.yaml](../../submission/s3/manifests/classifier.yaml) · [ingest.yaml](../../submission/s3/manifests/ingest.yaml) · [route-writer.yaml](../../submission/s3/manifests/route-writer.yaml)
- Tám câu hỏi nằm theo đúng thứ tự mục 1–8 trong DESIGN.md. `python run.py s3 check`: 22/22.

Không làm bonus.

## 4. Quyết định kỹ thuật

- **Đưa tiền xử lý ảnh lên GPU (S1, commit 9fbd6ec).** Sau fp16, p50 GPU ~8 ms/batch 256 (≈ 31,000 img/s) mà throughput đo chỉ ~2,900 img/s → khoảng 90% thời gian là CPU. Truyền uint8 32×32 thay vì float32 64×64 nhỏ hơn 16 lần qua PCIe. Đã kiểm chênh lệch resize GPU với PIL tối đa 1 bước uint8; agreement 0.995.
- **Export `gpu-preprocess` thay vì `amp-train`** (Colab tự export tag cuối): throughput cao hơn (20,582 vs 19,172), p95 thấp hơn; code inference giống hệt nên không có lý do chọn tag sau.
- **Shard bằng `zlib.crc32(parcel_id)`** (3124ad8): `hash()` của Python được salt khác nhau ở mỗi process `spawn`, còn khóa theo kho làm một worker gánh ~45% kiện.
- **Policy queue** (650e6ba): ước lượng λ từ số đã phục vụ + mức tăng hàng đợi, xả backlog trong horizon ≥ một cold start, scale-down theo cửa sổ ≥ một cold start. Kiểm thêm 160 tổ hợp seed/cold ngoài seed công khai: luôn rẻ hơn policy CPU.
- **S3: một T4 dedicated, ρ = 0.5, scale theo lịch ca** vì cold start pod GPU ~90 s → λ·T_cold = 108,000 ảnh đến trong lúc chờ; không thể chỉ autoscale phản ứng.

**Con số bảo vệ trong vấn đáp — T_cold = 0.32 s** ([s1.json](../../results/s1.json), tag gpu-preprocess): `lab/s1/bench.py` đo bằng giây từ lúc dựng model + nạp trọng số từ checkpoint, qua `prepare_for_inference` (chuyển lên GPU, fp16), lấy batch đầu tiên từ loader, đến khi batch inference đầu tiên xong trên GPU. Nó chỉ gồm phần trong process; cold start pod thật còn kéo image, khởi động container, tải trọng số (S3 ước 90 s). Nếu bật `torch.compile` nó sẽ tăng mạnh (biên dịch); với `workers2` nó tăng lên 0.65 s vì phải spawn worker DataLoader trước batch đầu. Trong S2, T_cold dùng làm thời gian worker mới "Running nhưng chưa Ready" của autoscaler.

## 5. Khó khăn và cách xử lý

- **Lần chạy Colab đầu không đổi tag** (`TAG = "change-me"`, `pipeline.py` chưa sửa): phát hiện vì `pipeline_sha` của `bench_change-me` trùng baseline. Không đưa file này vào repo (bộ chấm sẽ tính nhầm là một lượt tối ưu), chạy lại với tag đặt theo thay đổi.
- **Giữ code đúng với từng tag khi đo trên Colab:** sau mỗi bench lưu bản `pipeline.py` vào `snap/`, tải về rồi commit lần lượt; kiểm tra sha256 từng bản khớp `config.pipeline_sha` trong bench.
- **`UnicodeEncodeError` trên Windows** khi chạy `run.py status`: console dùng cp1252 → đặt `PYTHONIOENCODING=utf-8`.
- **`BrokenProcessPool` ở `demo_spawn`:** process con import lại module và tạo pool đệ quy → đưa phần chạy vào `if __name__ == "__main__":`.
- **`Can't get local object ... <lambda>`** ở `run_processes`: lambda không pickle được → hàm `_call` ở cấp module.
- **Số đo W2 threads dao động** 6.30× rồi 2.49× giữa hai lần chạy matrix: ghi nhận trong FINDINGS là nhiễu của laptop (xung nhịp, băng thông bộ nhớ), không kết luận độ lớn từ một lần đo.
- **Zip Colab lần đầu 250 MB** do kèm checkpoint `.pt`: loại `*.pt` ở lần sau; không commit checkpoint.

## 6. Tự đánh giá

| Checkpoint | Trạng thái |
|---|---|
| CP1 chuẩn bị | ✓ env.json (T4), local.json |
| CP2 S1 | ✓ baseline + 6 tag hợp lệ, 2 tag không giúp, STACK + OPTIMISE, s1.json |
| CP3 S2 | ✓ dự đoán commit trước, matrix 12/12, spawn, scaling + Amdahl |
| CP4 S2 | ✓ shard đúng (lệch 1.02), policy queue, s2.json |
| CP5 S3 | ✓ design.yaml, DESIGN.md, 3 manifest, s3 check 22/22 |

`python run.py status`: 14/14. `python run.py grade` (ước tính phần script, ngưỡng GPU chưa hiệu chuẩn): **65/67**. Mục chưa đạt: **train speed-up 1.45×** so với mục tiêu 1.8× cho T4 (2/4 điểm) — muốn tăng phải tăng batch train, có rủi ro loss sau 1 epoch tệ hơn nên chưa làm. 33 điểm TA và vấn đáp chưa chấm.

**Sử dụng AI:** dùng **Claude Code (Claude Opus)** trong VS Code, được lab coach cho phép mở rộng phạm vi vì đề gửi muộn:
- giải thích đề, khái niệm (GIL, spawn, Amdahl, HPA/KEDA) và đọc lỗi;
- sinh các ô patch `pipeline.py` cho Colab, sửa code S2 (`demo_spawn`, `executors`, `shard`, `policy_queue`);
- soạn `STACK.md`, `OPTIMISE.md`, `predictions.yaml` (trước khi đo matrix), `FINDINGS.md`, toàn bộ S3 và bản nháp báo cáo này;
- kiểm tra file tải từ Colab, commit theo tag.

Tự kiểm chứng: mọi số đo do lệnh của lab sinh ra (không sửa tay JSON); đối chiếu hash code với từng bench; chạy lại `s2 matrix`, `s2 shard`, `s3 check`, `grade` sau mỗi thay đổi; tự review các giả định S3 đánh dấu "cần đo".

## 7. Tài liệu tham khảo

- Dữ liệu: CIFAR-10 (Krizhevsky, 2009), tải qua `torchvision.datasets.CIFAR10` bởi `lab/s1/prepare_data.py`.
- PyTorch docs: [`torch.autocast` / AMP](https://pytorch.org/docs/stable/amp.html), [`torch.nn.functional.interpolate`](https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html).
- Python docs: [`concurrent.futures`](https://docs.python.org/3/library/concurrent.futures.html), [`asyncio.Semaphore`](https://docs.python.org/3/library/asyncio-sync.html), [`multiprocessing` start methods](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods).
- Kubernetes [HPA](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/), [KEDA redis-streams scaler](https://keda.sh/docs/latest/scalers/redis-streams/), [Kueue](https://kueue.sigs.k8s.io/).
- Ngoài ra chỉ dùng tài liệu trong repo đề bài.
