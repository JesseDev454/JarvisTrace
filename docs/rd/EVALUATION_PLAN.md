# JARVIS Trace — Unified Model Evaluation Plan (Milestone R2)

## 1. Evaluation Philosophy
- **Installation ≠ Performance:** Downloading or importing a model proves Level 1 readiness only. Production selection requires measured improvement on reproducible benchmarks under identical inputs and hardware budgets.
- **Strict Separation of Data Sources:**
  1. **Real Authorized CCTV Benchmarks** (MEVID G507 Round 2, MEVID G507 A–C, JT-V01..03, Visym CAP, CAVIAR) — reported strictly as operational/real-video evidence.
  2. **Controlled Fine-Grained Portable-Object Fixtures** (`datasets_rd/controlled_fine_grained/`) — explicitly tagged as `controlled_synthetic_engineering_fixture` to evaluate stickers, book titles, course labels (`SEN 403`), earbud cases, power banks, spatial relations, movement windows, reference photos, and hard same-category distractors with exact pixel-level ground truth.
- **Zero Metric Hiding:** Every benchmark reports stratified performance (by category, query complexity, object pixel size, illumination/blur condition) and explicit negative-query false acceptance rate (FAR).

## 2. Visibility Criteria & Minimum Image Quality Thresholds (Pre-Declared Before Held-Out Scoring)

Defined deterministically in `src/eval_lab/quality.py`:

| Task Capability | Minimum Object Side (px) | Minimum Laplacian Sharpness | Exposure Bounds (0–255) | Minimum Overall Quality Score |
| --- | ---: | ---: | --- | ---: |
| Category recognition | ≥ 20 px | — | — | ≥ 0.20 |
| Dominant color recognition | ≥ 24 px | — | 28 – 235 (dyn range ≥ 18) | ≥ 0.25 |
| Small markings / stickers / zippers / stripes | ≥ 56 px | ≥ 40.0 | 28 – 235 | ≥ 0.42 |
| OCR (book titles, course codes, sticker text) | ≥ 64 px | ≥ 55.0 | dyn range ≥ 30 | ≥ 0.48 |

Observations falling below these thresholds are NEVER silently excluded from evaluation; they are explicitly scored under the `insufficient_visual_detail` stratum to verify honest uncertainty handling.

## 3. Benchmark Suite Matrix

| Milestone | Script | Models Benchmarked | Datasets Evaluated | Primary Metrics |
| --- | --- | --- | --- | --- |
| **R3 — Detection & SAHI** | `tools/rd_bench_detectors.py` | YOLO11n (baseline), YOLO11s, YOLO11m, YOLOE-11s/26s (where downloaded), Grounding DINO Tiny, OWLv2/OmDet (where downloaded), + SAHI overlapping tile wrapper | Controlled fine-grained stills (clean + distant/low-light) & real G507/JT frames | Precision, Recall, F1, AP@50, Mean IoU, Recall by pixel size (`<32`, `32–64`, `64–128`, `>128`), Latency, Peak VRAM |
| **R4 — Semantic Retrieval & Reranking** | `tools/rd_bench_retrieval.py` | OpenCLIP ViT-B-32 (baseline), SigLIP2-B/16-384 (where downloaded), Qwen3-VL-2B single-pass Yes/No reranker, SmolVLM2-2.2B baseline comparison; Full-frame vs Crop vs Frame+Tile+Crop Fusion | Real G507 A–C + JT-V01..03 (15 queries) + G507 Round 2 (5 queries) + Controlled fine-grained (25 queries) | P@1, P@5, R@1, R@5, R@10, MRR, mAP, **Negative FAR**, Latency P50/P95, VRAM |
| **R5 — Fine-Grained Attributes & OCR** | `tools/rd_bench_attributes_ocr.py` | OpenCV HSV+Geometry, Qwen3-VL-2B-Instruct structured JSON, Florence-2 (where downloaded), RapidOCR/PaddleOCR (raw vs forensic CLAHE), Qwen3-VL OCR | Controlled fine-grained crops (clean + low-light/blurred distractors) | Color Acc, Sticker/Marking Acc, OCR CER, Exact Match Acc, Quality-gated abstention accuracy |
| **R6 — Appearance & Instance Matching** | `tools/rd_bench_instance_matching.py` | OpenCLIP ViT-B-32, DINOv2-Small, OpenCV SIFT+RANSAC, OpenCV ORB+RANSAC, LightGlue+ALIKED | Reference-photo to CCTV crop pairs (true instances vs identical-category hard distractors: Laptop A red sticker vs Laptop B NASA; Algorithms vs OS textbook; Striped vs Plain backpack) | Top-1 Instance Acc, True-vs-Distractor Separation Margin, False Merge Rate, Latency |
| **R7 — Tracking, Segmentation & Temporal** | `tools/rd_bench_tracking_seg.py` | ByteTrack, BoT-SORT, IoU+Appearance Tracker, SAM 2.1 Tiny (where downloaded) | Controlled movement/placement clips (`ctrl_01`, `ctrl_02`) + Real CAVIAR `LeftBag` & `LeftBag_PickedUp` | Tracking continuity, ID switches, Fragmentation, Movement event Precision/Recall, Timestamp error, Mask IoU |
| **R8–R9 — Integrated Hybrid Pipeline** | `tools/rd_eval_hybrid_e2e.py` | Full selected production candidate stack (`HybridCCTVRetrievalEngine`) | Real authorized CCTV (G507 Round 2, G507 A–C, JT-V01..03, CAP, CAVIAR) + Controlled fine-grained 25-query suite (reported strictly separately) | All Section 9 retrieval, attribution, OCR, spatial, temporal, negative-FAR, and latency metrics |
