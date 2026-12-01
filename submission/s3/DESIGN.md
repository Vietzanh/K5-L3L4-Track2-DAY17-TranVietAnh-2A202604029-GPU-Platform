# LogiX-VN · Phân loại ảnh kiện hàng cho 100 trạm phân loại

> Soạn với hỗ trợ AI (Claude) từ số đo S1/S2 của chính mình; coach cho phép. Các con số máy kiểm nằm trong `design.yaml`.

**Tóm tắt 30 giây.** Model ResNet-18 ở S1 đang chạy cho 1 trạm thử. Mở rộng lên 100 trạm (1,200 ảnh/s lúc cao điểm), **một T4 là đủ** cho phần GPU (chỉ dùng ~24% công suất đã quy đổi). Nút thắt thật khi scale là **tầng CPU giải mã ảnh** (7 pod lúc cao điểm) và **cold start** (90 s cho pod GPU → không thể chỉ dựa vào autoscale phản ứng). Chi phí ≈ **$22.6/ngày**, ≈ **$0.00065 / 1,000 ảnh**.

## 1. Ứng dụng và tải

- **Người dùng:** hệ thống điều khiển băng chuyền ở trạm phân loại. Camera chụp mỗi kiện, model trả nhãn (10 loại kiện), bộ gạt (diverter) đẩy kiện vào đúng làn.
- **Đường đi một request:** camera → ingest (giải mã JPEG, cắt vùng kiện, thu về 32×32 uint8) → classifier GPU (resize 64×64 + normalize trên GPU, ResNet-18 fp16) → route-writer (ghi lệnh xuống PLC của diverter + log DB).
- **Giả định tải (λ peak = 1,200 ảnh/s):** 100 trạm × 3 băng chuyền × 2 kiện/s × 2 camera. 2 kiện/s ≈ 7,200 kiện/giờ cho một băng — mức của băng phân loại trung bình.
- **Cao điểm/trung bình = 3:** ca tối và ngày sale đông, ban đêm vắng → trung bình ≈ 400 ảnh/s.
- **SLO p95 = 200 ms:** kiện đi từ camera đến diverter ~0.3 m ở 0.5 m/s = 600 ms; giữ 3× biên cho mạng, PLC và jitter.
- **Nếu giả định sai:** nếu mỗi băng chạy 4 kiện/s (gấp đôi) → λ = 2,400; ingest cần ceil(2400/175.8) = 14 pod, GPU vẫn 1 (ceil(2400/2500) = 1) nhưng ρ GPU lên 0.96 → khi đó thêm T4 thứ hai. Thiết kế chịu được sai gấp 2 mà chỉ đổi số replica.

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

| Bước | Loại | Bằng chứng |
|---|---|---|
| Giải mã JPEG + crop | **CPU-bound, Python/C** | S1: trên Colab 2 vCPU, PIL resize từng ảnh khiến GPU chỉ đạt ~2,900 img/s dù tính được ~31,000 img/s (`OPTIMISE.md` tag 2→5). Đây là việc phải tách ra tầng CPU riêng. |
| Phân loại | **GPU-bound** nhưng dư | S1 `results/s1.json`: **X = 20,582 img/s**, p95 10.7 ms/batch 256, sau khi đưa tiền xử lý lên GPU và dùng fp16. |
| Ghi lệnh PLC + DB | **IO-bound** | S2: W3 (chờ IO 60 ms) đạt 7.4× bằng async với 8 yêu cầu đồng thời; threads/async hợp với IO, processes thì tốn spawn (5.3×). |

**Số process cho ingest lấy từ S2:** đường scaling W1 (Python thuần) có hiệu suất 90% / 73% / 45% ở 2 / 4 / 8 process, Amdahl s ≈ 0.16. Vì vậy mỗi pod ingest dùng **4 process** (S(4) = 2.93) rồi scale ra nhiều pod, thay vì nhồi 8 process vào một pod.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, Little `L = λ·W`, headroom `λ·T_cold`.

| Tầng | X / replica | ρ | Replica peak | W | L = λW | Cold start | λ·T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|
| ingest | 293 ảnh/s | 0.6 | ⌈1200/175.8⌉ = **7** | 15 ms | 18 | 15 s | 18,000 |
| classifier | 5,000 ảnh/s | 0.5 | ⌈1200/2500⌉ = **1** | 30 ms | 36 | 90 s | 108,000 |
| route-writer | 1,000 lệnh/s | 0.6 | ⌈1200/600⌉ = **2** | 20 ms | 24 | 10 s | 12,000 |

- **ingest X = 293:** giả định 100 ảnh/s mỗi process (~10 ms giải mã JPEG 1280×960 + crop), × S(4) = 2.93 từ S2. *Cần đo lại trên ảnh camera thật.*
- **classifier X = 5,000:** S1 đo 20,582 img/s với batch 256 trong một process. Phục vụ thật dùng batch động nhỏ (≤ 32 ảnh, chờ ≤ 20 ms để giữ SLO) và thêm gRPC/serialize, nên lấy ~25% con số bench. ρ = 0.5 để một T4 chịu được đột biến 2× mà không phải chờ cold start 90 s.
- **W classifier = 30 ms:** tối đa 20 ms chờ gom batch + ~10 ms tính. Tổng đường đi ≈ 15 + 30 + 20 ms + mạng ~20 ms ≈ **85 ms** < SLO 200 ms.
- **Cold start:** S1 đo **T_cold = 0.32 s** — đó chỉ là phần *trong process* (model lên GPU + batch đầu). Pod thật còn phải kéo image CUDA ~5 GB, khởi động container, tải trọng số và warm-up → ước tính 90 s. Headroom λ·T_cold = 108,000 ảnh sẽ đến trong lúc chờ một pod GPU mới → **không thể chỉ autoscale phản ứng** cho GPU; phải giữ dư sẵn (ρ 0.5) và scale theo lịch ca.
- **VRAM:** ResNet-18 ≈ 11.7 M tham số → ~23 MB ở fp16; activation batch 32 ảnh 64×64 vài chục MB. T4 16 GB dư rất nhiều — không phải giới hạn.

## 4. Kiến trúc

```mermaid
flowchart LR
  subgraph Trạm["100 trạm phân loại"]
    CAM[Camera ×2 / băng] --> EDGE[Edge gateway]
    DIV[Diverter / PLC]
  end
  EDGE -- "JPEG, gRPC" --> ING
  subgraph K8s["Cụm K8s · namespace logix-sort"]
    ING["ingest · Deployment<br/>CPU · 2–10 pod · HPA cpu 60%"]
    CLS["classifier · Deployment<br/>T4 dedicated · 1 pod (+1 ngày sale)<br/>batch ≤32 / 20 ms · fp16"]
    Q[("Redis stream<br/>sort-decisions")]
    WR["route-writer · Deployment<br/>async · 2–8 pod · KEDA queue"]
    ING -- "uint8 32×32" --> CLS
    CLS --> Q --> WR
  end
  WR --> DIV
  WR --> DB[(Sort log DB)]
```

| Tầng | Loại | Scale theo | Vì sao |
|---|---|---|---|
| ingest | Deployment | **CPU** (HPA 60%) | Tầng này thật sự CPU-bound, nên CPU phản ánh đúng tải. |
| classifier | Deployment (có thể là KServe InferenceService) | **concurrency** + **lịch ca** | Cold start 90 s quá dài để phản ứng; GPU utilisation không tỉ lệ với số request khi batch động. |
| route-writer | Deployment | **độ dài hàng đợi** (KEDA) | IO-bound: S2 cho thấy policy CPU **không scale lần nào** (CPU ≤ 15% khi worker bận 100%) → p95 chờ 219 s; policy theo hàng đợi p95 3 s, chi phí rẻ hơn ~91×. |

Hàng đợi chỉ đặt **sau** classifier: quyết định phân loại phải về kịp trong 200 ms nên đường ingest → classifier là gọi đồng bộ; còn ghi DB/PLC có thể đệm qua stream để không chặn GPU khi DB chậm.

## 5. GPU

- **Loại / số lượng:** 1 × **T4** (16 GB, có tensor core fp16, rẻ). S1 cho thấy fp16 + tiền xử lý trên GPU đủ 11× baseline; model nhỏ nên không cần A100/L4.
- **Dedicated**, không time-slicing cho tầng serving: SLO 200 ms và đây là tầng duy nhất quyết định kiện đi làn nào; time-slicing chia GPU theo lát thời gian, model khác chạy cùng sẽ làm p95 dao động. **MIG không có trên T4** (chỉ A100/H100/A30); MPS khả thi nhưng không cần vì một model đã dùng chưa hết GPU.
- **Nhiều team dùng chung:** đội data science cần GPU để huấn luyện lại model hàng tuần. Dùng **Kueue**: ClusterQueue `serving` được bảo đảm 2 T4 (không bị chiếm), ClusterQueue `training` có quota 4 T4 và được mượn phần `serving` đang rảnh vào ban đêm, bị thu hồi khi serving cần.

## 6. Manifest

Trong `manifests/`:
- `classifier.yaml` — Deployment 1 × `nvidia.com/gpu: 1`, `maxUnavailable: 0`, **startupProbe + readinessProbe trên `/ready` chỉ trả 200 sau khi model đã load lên GPU và chạy xong một batch warm-up**, Service, PodDisruptionBudget.
- `ingest.yaml` — Deployment 4 process/pod + HPA theo CPU 60%, scale-down chờ 5 phút.
- `route-writer.yaml` — Deployment async (32 lệnh đồng thời) + KEDA ScaledObject theo số entry đang chờ trong Redis stream.

## 7. Khi nó hỏng

| Tình huống (riêng của ứng dụng này) | Phát hiện bằng | Phản ứng |
|---|---|---|
| **Camera một trạm bị bẩn / đèn hỏng / lệch góc** → model vẫn trả nhãn nhưng sai | Trung bình max-softmax theo `station_id` (5 phút) giảm > 15% so với 7 ngày trước; tỉ lệ ảnh mờ (variance of Laplacian thấp) tăng | Kiện có confidence < 0.6 → làn kiểm tay; báo kỹ thuật đúng trạm đó; các trạm khác không bị ảnh hưởng |
| **Đầu ca / ngày sale**: 100 trạm mở cùng lúc, tải từ ~400 lên 1,200 ảnh/s trong vài phút | p95 end-to-end > 150 ms; số request chờ ở ingest; lịch ca từ hệ thống điều phối kho | Scale theo lịch 10 phút trước ca; ρ GPU 0.5 hấp thụ 2×; nếu vẫn vượt SLO, diverter mặc định đẩy kiện sang làn tay **thay vì đoán** |
| **Nâng driver node GPU / image mới thiếu `sm_75`** → pod CrashLoop với `no kernel image is available` hoặc `driver insufficient` (đúng hai lỗi phân tích trong `STACK.md`) | readinessProbe không pass, restart count, DCGM XID, log khởi động | `maxUnavailable: 0` giữ pod cũ phục vụ; ghim version driver trên node pool; CI chạy smoke test trên T4 trước khi promote; rollback image |
| **Model version mới sai một lớp** → kiện đi nhầm tuyến, phát hiện muộn ở trạm đích | Shadow traffic: agreement model mới với model đang chạy < 98% (cùng ngưỡng S1); tỉ lệ kiện bị trả về tăng | Canary 5% số trạm trong 1 ca; tự động rollback khi vượt ngưỡng |

## 8. Chi phí và phương án rẻ hơn

**Giả định giá:** T4 + VM 4 vCPU đi kèm ≈ **$0.55/giờ**; vCPU thường ≈ $0.03/giờ.

| | Tối thiểu (ngày thường) | Peak (ngày sale) |
|---|---:|---:|
| GPU-giờ/ngày | 24 (1 T4 × 24 h) | 48 (thêm 1 T4 dự phòng zone khác) |
| Chi phí GPU/ngày | $13.2 | $26.4 |
| CPU/ngày (ingest trung bình 3 pod × 4 vCPU + writer 2 × 0.5 vCPU) | ≈ $9.4 | ≈ $9.4 + phần peak |
| **Tổng/ngày** | **≈ $22.6** | ≈ $36+ |

Request/ngày ở mức trung bình: 400 ảnh/s × 86,400 s = 34.56 triệu → **≈ $0.00065 / 1,000 ảnh** ($22.6 / 34,560).

**Phương án rẻ hơn 1 · GPU spot** (rẻ hơn ~60%): tiết kiệm ~$8/ngày. Cái giá: bị thu hồi với 30 s báo trước, mà pod mới mất 90 s → khoảng trống ~60 s không có GPU. Chỉ dùng được nếu có đường dự phòng (phương án 2) hoặc giữ thêm một pod on-demand.

**Phương án rẻ hơn 2 · Bỏ GPU, chạy model trên CPU — điểm hòa vốn.** Giả định ResNet-18 64×64 fp32 trên 4 vCPU ≈ 180 ảnh/s ở ρ 0.6 (*cần đo*, chưa đo trong lab). Số vCPU cần = 4 × λ / 180; chi phí CPU = số vCPU × $0.03/giờ; GPU = $0.55/giờ cố định.
→ hòa vốn khi 4 × λ / 180 × 0.03 = 0.55 ⇒ **λ ≈ 825 ảnh/s**. Dưới ~825 ảnh/s (đêm, ngày thường thấp điểm) CPU rẻ hơn; trên đó GPU rẻ hơn và có p95 ổn định hơn. Thiết kế lai: ban đêm tắt T4, chạy model trên pod CPU; bật T4 theo lịch trước ca tối (cold start 90 s nằm trong lịch nên không ảnh hưởng SLO).

**Phương án 3 · Chia GPU cho team khác (time-slicing):** tầng serving chỉ dùng ~24% công suất T4 lúc peak (1,200 / 5,000), ban đêm còn thấp hơn. Cho job huấn luyện mượn qua Kueue vào ban đêm thay vì mua GPU riêng cho training — cái giá là phải thu hồi đúng giờ trước ca.
