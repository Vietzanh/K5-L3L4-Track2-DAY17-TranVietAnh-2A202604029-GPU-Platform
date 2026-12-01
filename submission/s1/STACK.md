# S1 · Stack từ phần cứng đến framework

> BẢN NHÁP do AI (Claude) soạn từ `results/env.json` — cần tự review, đối chiếu output `python run.py check env` và viết lại bằng lời của mình. Khai báo việc dùng AI trong báo cáo cá nhân.

Nguồn: `results/env.json` (Colab, đo ngày Day17).

## Chuỗi stack của máy đo

```
┌──────────────────────────────────────────────┐
│ Code: lab/s1/pipeline.py (ResNet-18)          │
├──────────────────────────────────────────────┤
│ Framework: PyTorch 2.14.1+cu130 (Python 3.13) │  ← wheel tự mang CUDA runtime + cuDNN
├──────────────────────────────────────────────┤
│ Thư viện: cuDNN 9.28 (92800), cuBLAS          │
├──────────────────────────────────────────────┤
│ CUDA runtime 13.0 (libcudart, trong wheel)    │
├──────────────────────────────────────────────┤
│ NVIDIA driver 580.82.07 (libcuda + kernel mod)│  ← do máy chủ Colab cài, không đi theo wheel
├──────────────────────────────────────────────┤
│ OS: Linux 6.6 (x86_64), 2 vCPU                │
├──────────────────────────────────────────────┤
│ GPU: Tesla T4, 15360 MiB, compute cap. 7.5    │  ← kiến trúc Turing, sm_75, có tensor core fp16
└──────────────────────────────────────────────┘
```

Driver 580 hỗ trợ CUDA tới 13.x, nên runtime 13.0 trong wheel chạy được.

## Câu 1 · Wheel build cho CUDA mới hơn mức driver hỗ trợ

- Triệu chứng: `torch.cuda.is_available()` trả về `False` kèm cảnh báo kiểu
  *"The NVIDIA driver on your system is too old (found version …)"*; gọi CUDA trực tiếp thì lỗi
  `CUDA driver version is insufficient for CUDA runtime version` (`cudaErrorInsufficientDriver`).
- Tầng lỗi: **ranh giới driver ↔ CUDA runtime**. Runtime (libcudart, nằm trong wheel) yêu cầu
  driver API (libcuda) tối thiểu một phiên bản; driver của máy cũ hơn nên từ chối. Code và
  framework không sai — cách sửa là nâng driver hoặc cài wheel build cho CUDA cũ hơn
  (trong cùng major version thì có minor-version compatibility).

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU này (T4, `sm_75`)

- Triệu chứng: PyTorch cảnh báo *"Tesla T4 with CUDA capability sm_75 is not compatible with
  the current PyTorch installation"*, rồi khi chạy kernel gặp
  `CUDA error: no kernel image is available for execution on the device`.
- Lý do: binary chỉ chứa SASS cho Hopper (sm_90) và/hoặc PTX `compute_90`; PTX chỉ JIT được lên
  kiến trúc **mới hơn hoặc bằng**, không xuống 7.5. Driver và CUDA runtime vẫn ổn.
- Tầng lỗi: **kernel đã biên dịch trong framework/thư viện** (fatbin của PyTorch/cuDNN), không
  phải driver. Cách sửa: build lại với `TORCH_CUDA_ARCH_LIST` có `7.5` (hoặc PTX ≤ 7.5), hoặc dùng
  wheel chính thức có sẵn sm_75.
