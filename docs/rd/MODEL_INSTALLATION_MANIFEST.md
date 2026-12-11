# JARVIS Trace — Model Installation Manifest (Milestone R1)

> **12 December 2026 · current status** DINO Tiny and DINOv2 passed pinned integrity and offline inference. Both YOLOE models and YOLO-World passed asset hash checks and default-vocabulary inference. Text conditioning remains blocked. Eight HF transfers timed out. Preserve .gateb.part files. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Machine-readable registry with exact SHA-256 checkpoint digests: [`docs/rd/MODEL_REGISTRY.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/MODEL_REGISTRY.json).
Reproducible acquisition command: `python scripts/download_models.py` (supports `--only <model_id...>` and `--skip-download`).

## Verified Locally Installed & Offline-Ready Models

| Model ID | Role | Revision / File | Size | Offline GPU/CPU Status |
| --- | --- | --- | ---: | --- |
| `yolo11n` | Routine detector (baseline) | `models/yolo11n.pt` (`0ebbc80d...`) | 5.4 MB | **Verified Offline (CUDA)** |
| `yolo11s` | Routine detector (upgraded 640 & 960) | `models/yolo11s.pt` (freshly downloaded) | 18.4 MB | **Verified Offline (CUDA)** |
| `yolo11m` | Medium detector benchmark | `yolo11m.pt` (`d5ffc1a6...`) | 38.8 MB | **Verified Offline (CUDA)** |
| `openclip-vit-b-32-laion2b` | Multi-granularity frame/tile/crop semantic embedder | HF rev `1a25a44671` | 577.1 MB | **Verified Offline (CUDA)** |
| `qwen3-vl-2b-instruct` | Single-pass Yes/No reranker, structured attribute extractor, VLM OCR | HF rev `89644892e4` | 4,069.0 MB | **Verified Offline (CUDA BF16)** |
| `rapidocr-ppocrv4-onnx` | Official PaddleOCR PP-OCRv4 text detector + recognizer | `rapidocr-onnxruntime==1.4.4` | 14.2 MB | **Verified Offline (ONNX CPU)** |
| `lightglue-aliked` | Learned keypoint + transformer geometric local matcher | `cvg/LightGlue` (`5a650c44`) + `aliked-n16.pth` + `aliked_lightglue_v0-1_arxiv.pth` | 48.0 MB | **Verified Offline (CUDA)** |
| `opencv-sift-orb-hsv` | Deterministic SIFT/ORB+RANSAC matcher, HSV color & marking analyzer, CLAHE | `opencv-python 5.0.0.93` | Built-in | **Verified Offline (CPU)** |
| `bytetrack` / `botsort` | Multi-object tracking | `ultralytics 8.4.202` + `lap 0.5.14` | Built-in | **Verified Offline (CUDA/CPU)** |
| `sahi` | Overlapping tiled small-object detection wrapper | `sahi==0.14.2` | 0.2 MB | **Verified Offline** |
| `all-minilm-l6-v2` | Reviewed text semantic channel | HF rev `1110a243fd` | 87.3 MB | **Verified Offline** |
| `smolvlm2-2.2b-instruct` | Historical baseline comparison verifier | HF rev `be92141c8d` | 8,574.4 MB | **Verified Offline (CUDA)** |

## Pinned Uncached & Gated Candidates (Reproducible Manifest Ready)
- **Uncached due to ~50 KB/s WAN bandwidth cap (pinned in `scripts/download_models.py` for broadband host):** `yoloe-11s-seg.pt` (26.5 MB), `yoloe-26s-seg.pt` (27 MB), `yolov8s-worldv2.pt` (25 MB), `facebook/dinov2-small` (88 MB), `facebook/sam2.1-hiera-tiny` (148.7 MB), `omlab/omdet-turbo-swin-tiny-hf` (440.4 MB), `microsoft/Florence-2-base` (441.8 MB), `google/owlv2-base-patch16-ensemble` (591.2 MB), `IDEA-Research/grounding-dino-tiny` (689.4 MB, prior partial download failed SHA-256), `google/siglip2-base-patch16-384` (1,469 MB), `google/siglip2-base-patch16-512` (1,470 MB), `Qwen/Qwen3-VL-Embedding-2B` (4,073 MB), `Qwen/Qwen3-VL-Reranker-2B` (4,073 MB).
- **Gated (Requires Manual Human HF Authorization):** `facebook/dinov3-vits16-pretrain-lvd1689m`, `facebook/sam3`.
