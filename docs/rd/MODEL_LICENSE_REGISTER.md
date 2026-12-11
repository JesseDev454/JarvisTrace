# JARVIS Trace — Model License Register (Section 6)

Every candidate model's **code license** and **checkpoint weights license** are tracked separately so commercial deployments have zero hidden copyleft or gated-license surprises.

| Model ID | Official Source | Code License | Checkpoint Weights License | Commercial Deployment Status | Recommendation |
| --- | --- | --- | --- | --- | --- |
| `openclip-vit-b-32-laion2b` | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | MIT (`open_clip`) | MIT | **Permitted** | Commercial-safe baseline & fast embedding backbone |
| `openclip-vit-l-14-laion2b` | `laion/CLIP-ViT-L-14-laion2B-s32B-b82K` | MIT (`open_clip`) | MIT | **Permitted** | Optional higher-capacity embedder (not downloaded due to link cap) |
| `qwen3-vl-2b-instruct` | `Qwen/Qwen3-VL-2B-Instruct` | Apache-2.0 (`transformers`) | Apache-2.0 | **Permitted** | **Selected** for single-pass Yes/No reranking, structured attributes & VLM OCR |
| `qwen3-vl-embedding-2b` | `Qwen/Qwen3-VL-Embedding-2B` | Apache-2.0 | Apache-2.0 | **Permitted** | High-RAM/4GB candidate; queued for broadband server install |
| `qwen3-vl-reranker-2b` | `Qwen/Qwen3-VL-Reranker-2B` | Apache-2.0 | Apache-2.0 | **Permitted** | Dedicated reranker candidate; queued for broadband server install |
| `siglip2-base-patch16-384` / `512` | `google/siglip2-base-patch16-*` | Apache-2.0 | Apache-2.0 | **Permitted** | Primary broadband upgrade candidate to replace OpenCLIP ViT-B-32 |
| `grounding-dino-tiny` | `IDEA-Research/grounding-dino-tiny` | Apache-2.0 | Apache-2.0 | **Permitted** | Commercial-safe open-vocab localizer (corrupt prior partial download rejected via SHA-256 audit; clean re-download queued) |
| `owlv2-base-patch16-ensemble` | `google/owlv2-base-patch16-ensemble` | Apache-2.0 | Apache-2.0 | **Permitted** | Commercial-safe open-vocab detector candidate |
| `omdet-turbo-swin-tiny` | `omlab/omdet-turbo-swin-tiny-hf` | Apache-2.0 | Apache-2.0 | **Permitted** | Commercial-safe real-time open-vocab detector candidate |
| `florence-2-base` | `microsoft/Florence-2-base` | MIT (`transformers` native) | MIT | **Permitted** | Commercial-safe lightweight caption/attribute candidate (no `trust_remote_code` required in `transformers 5.23`) |
| `rapidocr-ppocrv4-onnx` | `PaddlePaddle/PaddleOCR` (PP-OCRv4 via `rapidocr-onnxruntime`) | Apache-2.0 | Apache-2.0 | **Permitted** | **Selected** fast CPU/ONNX OCR engine |
| `dinov2-small` | `facebook/dinov2-small` | Apache-2.0 | Apache-2.0 | **Permitted** | Commercial-safe visual appearance embedder |
| `dinov3-vits16` | `facebook/dinov3-vits16-pretrain-lvd1689m` | Custom Meta DINOv3 License | Custom Meta DINOv3 License (`gated=manual`) | **Blocked — Human Authorization & Legal Review Required** | Excluded from automated install; never bypassed |
| `lightglue` + `aliked` | `cvg/LightGlue` + `Shiaoming/ALIKED` | Apache-2.0 (LightGlue) / BSD-3-Clause (ALIKED) | Apache-2.0 / BSD-3-Clause | **Permitted** | Commercial-safe learned local feature verifier |
| `opencv-sift` / `opencv-orb` | `opencv-python` | Apache-2.0 | N/A (algorithmic; SIFT patent expired 2020) | **Permitted** | **Selected** zero-VRAM deterministic geometric verifier |
| `sam2.1-hiera-tiny` | `facebook/sam2.1-hiera-tiny` | Apache-2.0 (`transformers` native) | Apache-2.0 | **Permitted** (via `transformers`; avoid AGPL Ultralytics wrapper in proprietary commercial builds) | Commercial-safe promptable mask model |
| `sam3` | `facebook/sam3` | Custom Meta SAM 3 License | Custom Meta SAM 3 License (`gated=manual`) | **Blocked — Human Authorization & Legal Review Required** | Excluded from automated install; never bypassed |
| `yolo11n`, `yolo11s`, `yolo11m` | `ultralytics/assets` (`ultralytics 8.4.202`) | **AGPL-3.0** | **AGPL-3.0 / Ultralytics Enterprise License** | **Commercial Restriction (AGPL-3.0)** | Validated for academic FYP & R&D. For closed-source commercial deployment: either purchase an Ultralytics Enterprise License, release AGPL-3.0 compliant source, OR swap to Apache-2.0 RT-DETR / ONNX Apache-2.0 weights! |
| `yoloe-11s-seg`, `yoloe-26s-seg` | `ultralytics` / `THU-MIG/yoloe` | **AGPL-3.0** (Ultralytics) / Apache-2.0 (THU-MIG upstream) | Upstream YOLOE-11 Apache-2.0; Ultralytics runtime AGPL-3.0 | **Commercial Restriction via Ultralytics** | Benchmark candidate; commercial use requires Enterprise license or Apache-2.0 ONNX runtime |
| `yolov8s-worldv2` | `AILab-CVC/YOLO-World` / `ultralytics` | **GPL-3.0 / AGPL-3.0** | **GPL-3.0** | **Copyleft Research Only** | Retain strictly as research benchmark candidate; exclude from proprietary commercial release |
| `smolvlm2-2.2b-instruct` / `500m` | `HuggingFaceTB/SmolVLM2-*` | Apache-2.0 | Apache-2.0 | **Permitted** | Retained as pre-cached baseline comparison (superseded by Qwen3-VL-2B single-pass reranking) |
| `all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | Apache-2.0 | **Permitted** | Existing reviewed-text semantic channel |

## Commercial Licensing Action Item
Before commercial sale of a closed-source JARVIS Trace appliance, **resolve the Ultralytics AGPL-3.0 dependency** by either (a) purchasing an Ultralytics Commercial/Enterprise license, (b) exporting/deploying an Apache-2.0 detector backbone (e.g., `RT-DETRv2` / `OmDet-Turbo` / `Grounding DINO Tiny` via Apache-2.0 `transformers` + `onnxruntime`), or (c) complying with AGPL-3.0 source-disclosure terms. All other selected components (`OpenCLIP`, `Qwen3-VL-2B-Instruct`, `RapidOCR PP-OCRv4`, `LightGlue/ALIKED`, `OpenCV SIFT/ORB/HSV`, `DINOv2`) are strictly **Apache-2.0 / MIT / BSD-3-Clause** permissive!
