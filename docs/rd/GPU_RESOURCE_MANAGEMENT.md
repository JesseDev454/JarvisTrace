# JARVIS Trace — GPU Resource Management & Optimization Report (Milestones R10 & Section 12)

> **12 December 2026 · current status** Reserve is 768 MiB by default with board and CUDA checks where available. Priority is nonpreemptive between jobs. The search overlapping worker recovery took 16.30 seconds. No evidence that changing reserve alone solves latency. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Machine-readable telemetry source: [`outputs/rd_benchmarks/r10_optimization.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r10_optimization.json) and [`outputs/rd_benchmarks/r13_fault_injection.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r13_fault_injection.json).
Implementation: [`src/fine_grained/gpu_manager.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/gpu_manager.py).

## 1. Target Hardware Envelope

- **Host:** HP Victus 16-r0xxx, Intel Core i7-13620H (10C/16T), 39.7 GB DDR5 RAM, 1,058 GB free NVMe SSD.
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU, **8,188 MiB GDDR6 VRAM**, Driver 621.40, CUDA 13.0 (`torch 2.14.0+cu130`).
- **Windows DWM / Display Baseline Overhead:** ~1,100–2,000 MiB NVML resident on desktop Windows.
- **Enforced Inference VRAM Cap:** `5,800 MiB` default (`5,200 MiB` tested in R10 eviction stress), preserving >2.0 GiB headroom so Windows desktop, hardware decode, and concurrent services never trigger unrecoverable CUDA OOM.

## 2. Architecture: Lazy Loading, LRU Eviction, and OOM Recovery

`GPUResourceManager` enforces single-process bounded GPU memory with:

1. **Lazy On-Demand Loading:** No heavy VLM is resident at startup. Routine ingestion runs with only `YOLO11s` (~40–141 MiB) + `OpenCLIP ViT-B-32` (~580–626 MiB), leaving >5.5 GiB free.
2. **Thread-Safe Budgeted LRU Eviction:** Before loading a model whose `estimated_vram_mb` would breach the budget, least-recently-used unpinned models are moved off CUDA, deleted, `gc.collect()`ed, and `torch.cuda.empty_cache()`d.
3. **Automatic CUDA OOM Recovery + CPU Fallback:** On `torch.cuda.OutOfMemoryError`, all cached CUDA models are evicted and loading is retried once on CUDA before falling back to CPU when `allow_cpu_fallback=True`. Verified in [`r13_fault_injection.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r13_fault_injection.json) (`gpu_oom_eviction_and_cpu_fallback`: PASS, 2 CUDA attempts -> 1 eviction -> clean CPU fallback).
4. **Recording Isolation:** Live RTSP ingestion (`MediaMTX` + FFmpeg segment writer) runs completely outside the Python AI worker process. Inference failures, model load errors, or VRAM pressure cannot interrupt recording or live playback (`model_load_failure_degraded_fallback`: PASS).
5. **CPU/ONNX Offloading for Non-GPU Stages:** `RapidOCR PP-OCRv4 ONNX` (14.2 MB), `OpenCV HSV/Geometry` (5.94 ms/crop), and `OpenCV SIFT+RANSAC` (22.0 ms/pair) execute strictly on CPU (0 MiB VRAM), preventing GPU contention with ingestion and search.

## 3. Measured Multi-Model Eviction Lifecycle (R10)

Measured on RTX 4060 Laptop GPU under a strict `5,200 MiB` budget (`r10_optimization.json`):

| Transition Step | Loaded Models | PyTorch Allocated (MiB) | Free Device VRAM (MiB) | Load Latency (s) | Cumulative Evictions |
| --- | --- | ---: | ---: | ---: | ---: |
| 1. `load_yolo11s` | `yolo11s` | 8.12 | 7,058.0 | 0.150 | 0 |
| 2. `load_openclip_b32` | `yolo11s`, `openclip_b32` | 587.73 | 6,424.0 | 3.602 | 0 |
| 3. `load_qwen3_vl_2b_triggers_eviction` | `openclip_b32`, `qwen3_vl_2b` (`yolo11s` evicted) | **4,646.69** | 2,402.0 | 12.604 | 1 |
| 4. `reload_yolo11s_after_eviction` | `yolo11s` (`openclip_b32` & `qwen3_vl_2b` evicted) | 8.12 | 7,058.0 | 0.136 | 3 |
| 5. `unload_all` | *(empty)* | 8.12 | 7,058.0 | — | 4 |

- **Peak PyTorch Allocated / Reserved:** `4,646.69 MiB` / `4,672.0 MiB` (during full R9 search: `4,881.27 MiB` allocated / `5,132.0 MiB` reserved, NVML total `7,070.44 / 8,188 MiB`).
- **OOM Failures:** `0` (`stayed_under_8gb_oom: true`).

## 4. Precision & Runtime Optimization Parity Benchmarks (R10)

Every optimization was validated against its original FP32 checkpoint before adoption (Section 12 rule: never accept blind quantization or precision changes without parity validation).

### 4.1 `YOLO11s` PyTorch FP32 vs FP16 vs ONNX (`JT-V03` 1280×720 real CCTV frame, 15 runs)

| Runtime / Precision | Mean (ms) | P50 (ms) | P95 (ms) | Peak VRAM (MiB) | Boxes Detected | Mean IoU vs FP32 | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch FP32 (`imgsz=640`) | 54.42 | 56.39 | 64.22 | 70.54 | 18 | 1.0000 (ref) | Baseline |
| **PyTorch FP16 (`half=True`)** | **47.68** | **46.66** | **59.26** | **40.35** | 17 | **0.9928** | **Adopted** (`1.141x` faster, `-42.8%` VRAM) |
| ONNX Export (`onnxruntime 1.31.1`) | *deferred* | — | — | — | — | — | Offline guard blocked Ultralytics auto-pip of `onnx` exporter wheel; `onnxruntime` CPU/Azure verified via `PP-OCRv4`. |

### 4.2 `OpenCLIP ViT-B-32` FP32 vs FP16 Autocast (batch=8 real CCTV crops, 10 runs)

| Precision | Mean (ms) | P50 (ms) | P95 (ms) | Peak VRAM (MiB) | Min Cosine Fidelity | Max Abs Diff | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **PyTorch FP32** | **36.39** | **19.10** | **113.98** | **609.21** | 1.000000 (ref) | 0.000000 | **Retained** |
| PyTorch FP16 Autocast | 103.53 | 64.69 | 267.83 | 777.59 | 0.999998 | 0.000359 | **Rejected** (`0.352x` slower + `+168 MiB` VRAM due to autocast casting overhead on small ViT-B-32) |

### 4.3 `Qwen3-VL-2B-Instruct` Single-Pass Reranker vs Legacy Blind Captioning

| Strategy | Warm P50 Search Latency | Peak VRAM (MiB) | Real CCTV NegFAR | Verdict |
| --- | ---: | ---: | ---: | --- |
| Legacy Stage 8.4 `SmolVLM2` blind captioning | 255,000–401,000 ms (offline index) | ~5,500+ | High (no query-conditioned verifier) | Superseded |
| **`Qwen3-VL-2B-Instruct` BF16 single-pass Yes/No logit reranker (top-5)** | **835–1,752 ms** (`2,279 ms` P95 full E2E) | **4,881.27 MiB** | **0.125 (1/8)** (down from 1.00) | **Adopted** |

## 5. Additional Workload Controls Implemented

- **Selective Sampling & Crop Budgeting:** Routine indexing samples at `0.5 FPS` (1 frame / 2.0 s) and caps routine detections per frame before encoding; SAHI 512×512 overlapping tiling (`303 ms/frame`) is reserved strictly for on-demand deep search or designated wide-room ROIs rather than every live frame.
- **Single-GPU Container Topology (`deploy/docker-compose.yml`):** Only `vision-worker` reserves the NVIDIA GPU (`device_ids`/`count: 1`). `backend`, `ocr-worker` (ONNX CPU), `mediamtx`, `postgres`, and `redis` hold zero GPU memory, eliminating multi-container CUDA context duplication (~400–600 MiB wasted per extra CUDA process).
- **TensorRT / ONNX GPU Next Steps:** TensorRT engine compilation and `onnxruntime-gpu` (`1.32.0` resolved in `.venv-rd`) remain straightforward post-broadband optimizations once the `onnx` wheel is installed and commercial detector licensing (`RT-DETRv2` / Apache-2.0 vs Ultralytics Enterprise) is finalized.
