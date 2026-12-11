# JARVIS Trace — Model Compatibility & Environment Report (Milestone R1)

## 1. Python Environment Architecture (Solving Windows Multi-Framework Conflicts)
- **Baseline Production Environment (Untouched):** `C:\Users\hp\Documents\group8-visual-asset-retrieval\.venv` — Python 3.13.17, PyTorch `2.14.0+cu130`, Ultralytics `8.4.202`, Transformers `5.23.0`, OpenCLIP `3.3.0`. Preserved read-only.
- **Isolated R&D Vision Environment (`.venv-vision`):** Python 3.13.17 inheriting baseline CUDA PyTorch read-only via `_baseline_shared.pth` (zero baseline mutation, zero 1.9 GB duplicate PyTorch download) + newly installed R&D stack:
  - `sahi==0.14.2`, `qwen-vl-utils==0.0.14`, `rapidfuzz==3.14.7`, `rapidocr-onnxruntime==1.4.4`, `lightglue==0.0` (commit `5a650c44`), `kornia==0.9.2`, `kornia_rs==0.2.0`, `redis==8.2.0`, `rq==3.1.0`, `einops==0.8.2`, `pyclipper==1.4.0`, `shapely==2.2.0`.
  - Exact freeze saved to [`requirements-rd-lock.txt`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/requirements-rd-lock.txt).
- **Isolated Python 3.12 Environment (`.venv-rd`):** Created via `uv` with `CPython 3.12.16` specifically validated via dry-run to resolve `paddlepaddle==3.3.1` + `paddleocr==3.8.0` + `boxmot==25.0.0` + `onnxruntime-gpu==1.32.0` cleanly without conflicting with Python 3.13 or PyTorch CUDA DLLs.

## 2. Upstream API & `trust_remote_code` Audit
Verified natively in `transformers 5.23.0` (ALL classes built-in — **ZERO `trust_remote_code=True` execution required!**):
- `GroundingDinoForObjectDetection`: Native (`True`)
- `Owlv2ForObjectDetection`: Native (`True`)
- `OmDetTurboForObjectDetection`: Native (`True`)
- `Siglip2Model` / `Siglip2Processor`: Native (`True`)
- `Qwen3VLForConditionalGeneration` / `Qwen3VLModel`: Native (`True`)
- `Florence2ForConditionalGeneration`: Native (`True`) — eliminates historic remote-code risk!
- `Dinov2Model` / `DINOv3ViTModel`: Native (`True`)
- `Sam2Model` / `Sam3Model`: Native (`True`)

Verified natively in `ultralytics 8.4.202`:
- `yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`, `yoloe-11s-seg.pt`, **`yoloe-26s-seg.pt`** (officially present in Ultralytics v8.4 asset catalog!), `yolov8s-worldv2.pt`, `sam2.1_t.pt`.

## 3. Verified Local Integrity, Gated Blocks & Bandwidth Findings
1. **Prior `grounding-dino-tiny` Cache Audit Finding:** An earlier `.verified-download.part` temp file (`689,359,096` bytes) had SHA-256 `cadfff7e...` != official HuggingFace LFS SHA-256 `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` and was rejected. Independent QA verification subsequently confirmed that the HF hub snapshot `model.safetensors` (`689,359,096` bytes) **does** exact-match `1a2412ef...`, failing offline load solely because `refs/main`, `.gitattributes`, and `README.md` metadata pointers were missing under `local_files_only=True`. Running `scripts/download_models.py --only grounding-dino-tiny` online will complete the lightweight metadata pointers without re-downloading the 689 MB weight blob.
2. **Empty Cache Directories Caught:** Pre-existing `laion/CLIP-ViT-L-14` and `timm/vit_large_patch14_clip_224.openai` cache folders contained 0.0 MB weight blobs. Our registry script (`scripts/download_models.py`) enforces a `> 1 MB` weight-blob check before marking any model `installed`.
3. **Gated Models Requiring Manual Human Authorization (Not Bypassed):**
   - `facebook/dinov3-vits16-pretrain-lvd1689m` (`gated=manual`, Meta DINOv3 custom license)
   - `facebook/sam3` (`gated=manual`, Meta SAM 3 custom license)
4. **Network Bandwidth Constraint Measured:** During R1 acquisition, the host WAN downlink averaged **~30–110 KB/s** (~2–6 MB/min), and HuggingFace Xet stalled on slow connections unless `HF_HUB_DISABLE_XET=1` is set. Multi-gigabyte uncached models (`Qwen3-VL-Embedding-2B` 4.07 GB, `Qwen3-VL-Reranker-2B` 4.07 GB, `SigLIP2-384/512` 1.47 GB each, `OWLv2` 591 MB, `Florence-2` 442 MB, `OmDet-Turbo` 440 MB) are pinned in `scripts/download_models.py` with exact commit SHAs and redundant-file exclusions (`pytorch_model.bin`, `sam2.1_hiera_tiny.pt`) for fast broadband/server acquisition, while our full R3–R13 benchmark & integration suite ran locally offline on the verified high-capability models already acquired (`YOLO11n/s/m`, `OpenCLIP ViT-B-32`, `Qwen3-VL-2B-Instruct`, `RapidOCR PP-OCRv4`, `LightGlue+ALIKED`, `OpenCV SIFT/ORB/HSV/CLAHE`, `ByteTrack`, `BoT-SORT`, `SmolVLM2-2.2B`, `all-MiniLM-L6-v2`).
