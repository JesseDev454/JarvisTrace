# JARVIS Trace — Final Production Model Stack Selection (Milestones R3–R10 & Gate D.2)

> **13 December 2026 · Gate D.2 Integrated Candidate Stack (`gate-d2-v1`, Frozen for Physical Validation):**
> The active R&D application stack (`JARVISTRACE_RETRIEVAL_STACK=d2`) now runs the fully validated Gate D.1 / Gate D.2 evidence-association stack across both Native Windows and Docker Compose (`0013_d2_siglip768_assoc`, `Vector(768)` HNSW). **Crucially, replacing AGPL-3.0 `YOLO11s` with `OmDet-Turbo` + `Grounding DINO Tiny` makes the entire active Gate D.2 stack 100% commercial-permissive (`Apache-2.0` / `BSD-3-Clause`)**, eliminating the prior Ultralytics commercial license blocker.
>
> | Pipeline Stage | Active Gate D.2 Model (`gate-d2-v1`) | Exact Pinned Revision / Hash | License | Measured Gate D.2 Role & Telemetry |
> | --- | --- | --- | --- | --- |
> | **Primary Open-Vocab Detector** | `omlab/omdet-turbo-swin-tiny-hf` | `0baefcd002897ce30b1f5e840591fe0e7b99d3fb` | **Apache-2.0** | Pass 1 (16 primary portable objects + anchors) + Pass 2 (7 unfamiliar portable objects) |
> | **Cross-Arch Specialist Detector** | `IDEA-Research/grounding-dino-tiny` | `a2bb814dd30d776dcf7e30523b00659f4f141c71` | **Apache-2.0** | Pass 3 cross-architecture proposals (NMS `0.65`, `<= 24`/frame) |
> | **Component-Preserving Segmentation** | `facebook/sam2.1-hiera-tiny` | `de431c4043854a71d8101e17995dfe596bf101a5` | **Apache-2.0** | Pixel masks for hierarchical object-feature association & non-destructive views |
> | **Semantic & Visual Embedder** | `google/siglip2-base-patch16-384` | `f775b65a79762255128c981547af89addcfe0f88` | **Apache-2.0** | 768-dim `pgvector` HNSW embeddings (`0.5*soft + 0.5*tight` + frame/2×2 tile safeguard); `OpenCLIP ViT-B-32` retained strictly as frozen comparison control |
> | **Visual Verifier & Abstention Gate** | `Qwen/Qwen3-VL-2B-Instruct` (BF16) | `89644892e4d85e24eaac8bacfd4f463576704203` | **Apache-2.0** | Single-pass Yes/No dual-view verifier (`hybrid_staged` / `fixed4_diverse`); Peak VRAM `5,415–5,571 MiB`; `17/19` `dev` & `11/12` unseen `gen` Joint@1, `0%` NegFAR, `0` WrongBox, `0` Incomplete |
> | **Representative-Track OCR** | `PP-OCRv6 Small ONNX` (`RapidOCR` CPU) | det `28fe5895...` / rec `b8f84f0b...` (SHA-256 verified) | **Apache-2.0** | `0 MiB` GPU; `-75.5%` calls & `2.98×` faster via track-representative selection + `ContentAddressedOCRCache` |
> | **Selective Optical Flow** | `torchvision RAFT Small` | `sha256:01064c6dba73b0fc...` | **BSD-3-Clause** | Invoked only on displaced tracks via exact sequential `cap.grab()` single-frame pairs |
>
> All pins, thresholds, and scoring criteria are sealed in [`PHYSICAL_EVALUATION_FREEZE.json`](PHYSICAL_EVALUATION_FREEZE.json) (`SHA-256: da305db70dd9a4ed427ee11d4d50e3cda96872e13122aeee2c64e1fe245de723`). **No production merge, commercial deployment, or Level 5 claim is permitted until the sealed 21-recording / 6-session physical CCTV evaluation passes.** See [`GATE_D2_INTEGRATION_REPORT.md`](GATE_D2_INTEGRATION_REPORT.md) and [`GATE_D2_RUNTIME_BENCHMARKS.md`](GATE_D2_RUNTIME_BENCHMARKS.md). Historical Gate B / R3–R10 notes are preserved below.

> **12 December 2026 · follow-up** [Review checkpoint and reproduction](GATE_B_REVIEW.md) supersedes earlier status below. Native search with Compose PostgreSQL and Linux recorder transport verified separately. Full GPU Compose, controlled reranking and physical validation remain open. No Level 5 or production promotion.

> **12 December 2026 · current status** Keep YOLO11s-960 and OpenCLIP as the existing R&D baseline. No general deployment selection for tiled DINO, YOLOE, DINOv2, LightGlue or alternate language models. The full reranker remains unverified under contention. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Every production component below was selected strictly on measured accuracy, negative-query false acceptance rate (NegFAR), latency, RTX 4060 8 GB VRAM footprint, offline reliability, and license compatibility.

## 1. Selected Candidate Production Stack (Verified Offline on RTX 4060 8 GB)

| Pipeline Stage | Selected Model / Engine | Measured Performance | Peak VRAM | License (Code / Weights) | Justification Over Alternatives |
| --- | --- | --- | ---: | --- | --- |
| **Routine Detection** | **`YOLO11s` (`imgsz=960`, FP16)** | 3/3 (100%) verified portable bags on real CCTV probes (`60.9 ms` FP32 / `47.7 ms` FP16@640, `0.9928` IoU parity) | 40–141 MiB | **AGPL-3.0** *(commercial license action required — see Section 3)* | Baseline `YOLO11n-640` missed 3/3 portable bags (`0%`). `YOLO11m-640` was slower (`73.1 ms`) and still missed `g507_clip_c_16s` bag. |
| **Small-Object / On-Demand Deep Localization** | **`SAHI` (512×512, 20% overlap) + `YOLO11s`** | Unlocks `cell phone` in wide waiting room (`g507_clip_c_16s`: 39 detections vs 14) & `50%` distant controlled recall (`303 ms/frame`) | 111 MiB | MIT (`sahi`) + AGPL-3.0 (`yolo11s`) | Invoked selectively on-demand or ROI-only so live indexing stays fast (`0.5 FPS`). |
| **Multi-Granularity Semantic Embedder** | **`OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`, FP32)** | Multi-granularity (`frame + 2x2 tiles + object context crops`) doubled real CCTV `R@1` from `0.40 -> 0.80` (`19.1 ms` P50 batch-8) | 609–664 MiB | MIT / MIT (**Commercial-safe**) | FP32 outperformed FP16 autocast (`19.1 ms` vs `64.7 ms`, `-168 MiB` VRAM). Retains frame/tile recall safeguard when detectors miss an object. |
| **Query-Conditioned Cross-Modal Reranker & Abstention Gate** | **`Qwen3-VL-2B-Instruct` (BF16, single-pass `Yes`/`No` logit scoring)** | Slashed real CCTV NegFAR from `1.00 -> 0.125` (1/8) and controlled NegFAR to **`0.000` (0/6)** while keeping `R@5=0.80` (pre-fix) and **`2,279 ms` P95** | 4,647–4,881 MiB | Apache-2.0 / Apache-2.0 (**Commercial-safe**) | Replaces 255–401 s offline blind captioning with sub-2.3 s query-conditioned forensic verification. Raw cosine floors failed (`NegFAR=0.75`, hurt recall). |
| **Fast Deterministic Attributes & Quality Gate** | **`OpenCV HSV + Geometry + Quality` (`opencv-hsv-geometry-v1`)** | `94.12%` clean color accuracy, `100%` low-quality uncertainty flagging, `5.94 ms/crop` | **0 MiB** (CPU) | Apache-2.0 (**Commercial-safe**) | Beat `Qwen3-VL-2B-Instruct` JSON captioning on color (`94.12%` vs `88.24%`), uncertainty flagging (`100%` vs `75%`), and speed (`3,000x` faster: `5.94 ms` vs `17.84 s/crop`). |
| **Routine OCR Channel** | **`RapidOCR PP-OCRv4 ONNX` (raw crop; conditional CLAHE on low-light only)** | `0.0612` CER (`5/7` exact, `0%` non-text hallucination) | **0 MiB** (CPU ONNX) | Apache-2.0 / Apache-2.0 (**Commercial-safe**) | Zero GPU contention. Blind CLAHE degraded clean crops (`0.3265` CER) by turning spiral bindings into `000000000000`, so CLAHE is strictly gated on low exposure/contrast. |
| **Escalated Hard-Crop OCR** | **`Qwen3-VL-2B-Instruct` OCR mode (on-demand)** | **`0.000` CER (`7/7` exact: `SEN 403`, `NASA`, `HYDRO`, `Introduction to Algorithms`, `20000mAh`, `BIO 101`)**, `228 ms/crop` | 4,095 MiB (shared VLM slot) | Apache-2.0 / Apache-2.0 (**Commercial-safe**) | Resolves spacing/font confusions (`SEN403` vs `SEN 403`, `BI0101` vs `BIO 101`) on high-priority crops without fabricating text. |
| **Reference-Image Local Verification (Primary Fast)** | **`OpenCV SIFT + RANSAC`** | `85.7%` Top-1, **`0` false geometric merges**, `22.0 ms/pair` | **0 MiB** (CPU) | Apache-2.0 (**Commercial-safe**) | Zero false merges; ideal default fast geometric verifier paired with global embeddings. |
| **Reference-Image Local Verification (High-Recall Escalation)** | **`LightGlue + ALIKED` (`aliked-n16`) + RANSAC** | **`100%` Top-1 (`7/7`) & `100%` hard-distractor discrimination (`7/7`)**, `187 ms` P50/pair | 1,510 MiB | Apache-2.0 / BSD-3-Clause (**Commercial-safe**) | Beats SIFT on low-texture/small stickers (`laptop_red_sticker`: 54 vs 0 inliers). Produced 3 false merges on blank bezels — therefore used strictly as an **advisory hypothesis ranker**, never automatic identity merging. |
| **Object Tracking & Spatial/Temporal Engine** | **`ByteTrack` / `BoT-SORT` + Grounded Geometry (`spatial_temporal.py`)** | `100%` controlled spatial (`3/3`) and temporal movement/placement (`2/2`) retrieval; observable-only gap warnings | 95–141 MiB (shared detector) | MIT / AGPL-3.0 wrapper | Deterministic grounded geometry (`beside`, `on`, `underneath`, `near`) prevents VLM hallucinated spatial claims. |

## 2. Pinned Broadband Upgrade Candidates (Adapters Built & Tested, Checkpoints Deferred by ~50 KB/s WAN)

All adapters are implemented in `src/eval_lab/adapters/` and pinned by exact commit SHA in [`scripts/download_models.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/scripts/download_models.py):

1. **`google/siglip2-base-patch16-384` / `512` (Apache-2.0):** Top priority broadband swap for `OpenCLIP ViT-B-32` — provides sigmoid-calibrated logits and higher spatial resolution for small markings/stickers.
2. **`IDEA-Research/grounding-dino-tiny` & `omlab/omdet-turbo-swin-tiny-hf` (Apache-2.0):** Primary open-vocabulary detectors for non-COCO portable objects (earbud cases, power banks, chargers, notebooks, wallets) AND an Apache-2.0 replacement path for Ultralytics. *(Prior local partial cache of Grounding DINO failed SHA-256 verification and was quarantined.)*
3. **`facebook/dinov2-small` (Apache-2.0):** Dedicated self-supervised instance appearance embedding to strengthen cross-view reference-image retrieval alongside `LightGlue + ALIKED`.
4. **`Qwen/Qwen3-VL-Reranker-2B` & `Qwen/Qwen3-VL-Embedding-2B` (Apache-2.0):** Dedicated reranking/embedding counterparts to evaluate against `Qwen3-VL-2B-Instruct` single-pass logits on broadband hardware.
5. **`facebook/sam2.1-hiera-tiny` (Apache-2.0 via `transformers`):** Promptable foreground masks to eliminate background clutter in color/HSV extraction and occlusion checks.
6. **`microsoft/Florence-2-base` (MIT):** Lightweight region captioning candidate for side-by-side comparison against `OpenCV + Qwen3-VL`.

### Excluded / Gated Models
- **`facebook/dinov3-vits16-pretrain-lvd1689m`** & **`facebook/sam3`**: Explicitly gated on HuggingFace (`gated=manual`, custom Meta licenses). Excluded without bypass; require human license acceptance.
- **`yolov8s-worldv2`**: GPL-3.0 / AGPL-3.0 copyleft; retained strictly as a research benchmark candidate, excluded from proprietary commercial deployment.

## 3. Commercial License Clearance Path

Every selected component **except Ultralytics (`YOLO11s`)** uses a commercial-permissive license (**Apache-2.0 / MIT / BSD-3-Clause**). Before shipping a closed-source commercial appliance, resolve the Ultralytics **AGPL-3.0** license via one of:
1. Purchasing an **Ultralytics Enterprise License**, OR
2. Swapping the routine detector to an **Apache-2.0** backbone (`RT-DETRv2` / `OmDet-Turbo` / `Grounding DINO Tiny` via `transformers` or `onnxruntime`), OR
3. Distributing the service under AGPL-3.0 compliant source-availability terms.
