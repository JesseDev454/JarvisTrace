# JARVIS Trace — Consolidated Model & Pipeline Benchmark Results (Milestones R3–R13)

> **12 December 2026 · follow-up** [Review checkpoint and reproduction](GATE_B_REVIEW.md) supersedes earlier status below. Native search with Compose PostgreSQL and Linux recorder transport verified separately. Full GPU Compose, controlled reranking and physical validation remain open. No Level 5 or production promotion.

> **12 December 2026 · current status** On ten unfamiliar synthetic targets Grounding DINO matched 6 with 70 unmatched predictions. Tiling matched 8 with 249 unmatched. LightGlue+ALIKED reached 7/7 top one with three erroneous geometric verifications. These are controlled diagnostics only. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

All numbers in this report come verbatim from reproducible machine-readable JSON outputs under [`outputs/rd_benchmarks/`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/).
**Hardware:** HP Victus 16, Intel Core i7-13620H, NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM), 39.7 GB DDR5 RAM, Windows, CUDA 13.0 (`torch 2.14.0+cu130`), offline mode (`HF_HUB_OFFLINE=1`).

> [!IMPORTANT]
> Results on **Real Authorized CCTV** (MEVID `G507_ABC`, `G507_R2`, `JT-V01..03`, `CAP-03`, `CAVIAR`) are strictly separated from **Controlled Synthetic Engineering Fixtures** (`controlled_fine_grained`). No numbers are merged across dataset types.

---

## 1. R3 — Object Detection & Selective SAHI Tiling ([`r3_detectors.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r3_detectors.json))

### 1.1 Real Authorized CCTV Probe Frames (4 Frames: `g507_clip_c_16s`, `jt_v01_20s`, `jt_v02_14s`, `jt_v03_10s`)

| Detector | Resolution / Mode | Load (s) | Mean / P50 / P95 (ms) | Peak VRAM (MiB) | Verified Portable Bags Found (3 frames) | Key Small/Portable Labels Detected |
| --- | --- | ---: | --- | ---: | :---: | --- |
| `yolo11n-640` *(baseline)* | 640 full-frame | 0.708 | 52.2 / 50.2 / 74.5 | 65.5 | **0 / 3 (0%)** | `bottle` only (`jt_v01`); missed bags in all 3 scenes |
| `yolo11s-640` | 640 full-frame | 0.160 | 50.0 / 53.2 / 60.0 | 99.8 | 2 / 3 (66.7%) | `suitcase` (`g507`), `backpack`, `laptop` (`jt_v03`), `bottle` (`jt_v01`) |
| **`yolo11s-960`** *(selected routine)* | **960 full-frame** | **0.158** | **60.9 / 59.8 / 74.3** | **141.4** | **3 / 3 (100%)** | `handbag` (`g507`), `backpack`, `handbag`, `bottle` (`jt_v01`), `backpack`, `handbag`, `remote` (`jt_v03`) |
| `yolo11m-640` | 640 full-frame | 0.203 | 73.1 / 69.9 / 92.3 | 168.7 | 2 / 3 (66.7%) | Missed bag in `g507_clip_c_16s`; slower than `yolo11s-960` |
| **`yolo11s+sahi_512`** *(on-demand deep)* | **512×512 tiles, 20% overlap** | **0.122** | **303.3 / 198.6 / 673.4** | **110.6** | **2 / 3** (+small objects) | Unlocked **`cell phone`**, `handbag`, `suitcase` (`39` dets in `g507`); `backpack`, `handbag`, `laptop` (`32` dets in `jt_v03`) |

### 1.2 Controlled Fixture Detection Domain-Gap Note
On schematic synthetic crops (23 GT boxes), COCO-trained full-frame detectors achieved `0.000` label-matched recall (`0.000–0.087` **class-agnostic localization recall**) while `yolo11s+sahi_512` achieved `0.261` class-agnostic localization recall overall (`0.000` label-matched) and **`0.500`** class-agnostic recall on distant/low-light targets — confirming both the small-object localization benefit of SAHI and why neural detector selection must be grounded in real CCTV frames. Open-vocab detectors (`grounding-dino-tiny`, `owlv2`, `omdet-turbo`) are adapter-verified and queued for broadband completion (`B2`).

---

## 2. R4 — Semantic Retrieval, Multi-Granularity Indexing & Single-Pass Reranking ([`r4_retrieval.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r4_retrieval.json))

Dataset: **12 Real Authorized CCTV clips**, **13 verified queries** (`5` positive, `8` negative across `G507_ABC`, `G507_R2`, `JT_VAL`).

| Arm | Granularity | Reranker / Gate | P@1 | P@5 | R@1 | R@5 [95% CI] | MRR | mAP | NegFAR [95% CI] | All-Query P50 / P95 (ms) | Warm-Only P50 / P95 (ms) | Peak VRAM (MiB) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | --- | ---: |
| `openclip_b32_frame_only` *(baseline)* | Full frame | None | 0.40 | 0.28 | 0.40 | 0.60 `[0.20, 1.00]` | 0.50 | 0.52 | 1.000 (8/8) `[1.0, 1.0]` | 18.0 / 20.7 | 18.0 / 20.7 | 625.9 |
| `openclip_b32_multi_unfiltered` | Frame + 2×2 tiles + YOLO context crops | None | 0.80 | 0.64 | 0.80 | 0.80 `[0.40, 1.00]` | 0.80 | 0.80 | 1.000 (8/8) `[1.0, 1.0]` | 24.1 / 28.7 | 24.1 / 28.7 | 663.9 |
| `openclip_b32_multi_floor_0255` | Frame + 2×2 tiles + crops | Raw cosine `>= 0.255` | 0.60 | 0.48 | 0.60 | 0.60 `[0.20, 1.00]` | 0.60 | 0.60 | 0.750 (6/8) `[0.38, 1.0]` | 21.9 / 23.4 | 21.9 / 23.4 | 663.9 *(shared index)* |
| **`openclip_b32_multi + qwen3vl_logit`** | **Frame + 2×2 tiles + crops** | **`Qwen3-VL-2B` single-pass Yes/No logit** | **0.80** | **0.73** | **0.80** | **0.80** `[0.40, 1.00]` | **0.80** | **0.80** | **0.250 (2/8)** `[0.0, 0.50]` | **835 / 5,756** *(incl. 13.1 s cold 1st load)* | **833 / 873** *(max 893)* | **4,819.2** |

---

## 3. R5 — Fine-Grained Attribute Extraction & OCR ([`r5_attributes_ocr.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r5_attributes_ocr.json))

Dataset: **Controlled Synthetic Engineering Fixture** (`21` object crops: `17` clean, `4` low-light/blurred/distant).

### 3.1 Attribute Extraction Comparison

| Engine | Clean Primary Color Acc | Clean Marking Acc | Low-Quality Uncertainty Flagged | Mean / P50 / P95 Latency (ms) | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | --- | ---: |
| **`opencv-hsv-geometry-v1`** *(selected fast)* | **`94.12%` (16/17)** | `42.86%` (3/7) | **`100.0%` (4/4)** | **`5.94 / 4.23 / 22.49`** | **0.0** (CPU) |
| `qwen3-vl-2b-instruct` (JSON captioning) | `88.24%` (15/17) | `42.86%` (3/7) | `75.0%` (3/4) | `17,840 / 18,238 / 37,802` | 4,102.9 |

### 3.2 OCR Comparison (7 text-bearing crops + 10 non-text distractor crops)

| OCR Engine | Mean CER | Exact / Near-Exact Match | Non-Text False OCR Rate | Mean / P50 Latency (ms) | Peak VRAM (MiB) | Notes |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| **`qwen3-vl-2b-ocr`** *(selected escalation)* | **`0.0000`** | **`100.0%` (7/7)** | **`0.0%`** | **`228.1 / 176.5`** | 4,095.3 | Exact on `SEN 403`, `NASA`, `HYDRO`, `Introduction to Algorithms`, `Operating Systems`, `20000mAh`, `BIO 101` |
| **`rapidocr_ppocrv4_raw`** *(selected routine)* | **`0.0612`** | **`71.4%` (5/7)** | **`0.0%`** | `2,946 / 1,898` *(cold incl.)* | **0.0** (CPU ONNX) | Minor spacing/glyph slips (`SEN403`, `BI0101`) handled cleanly via fuzzy RapidFuzz matching |
| `rapidocr_ppocrv4_clahe` *(rejected blind)* | `0.3265` | `71.4%` (5/7) | `0.0%` | `6,039 / 5,413` | 0.0 | Blind CLAHE degraded clean notebook (`000000000000 SEN403`) -> CLAHE now strictly gated on low-light crops only |

---

## 4. R6 — Visual Appearance & Instance Matching vs Hard Distractors ([`r6_instance_matching.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r6_instance_matching.json))

Dataset: **Controlled Fixture** (`7` rotated reference photos, `17` gallery crops, `7` hard same-category distractor pairs — e.g., identical black laptops differing only by red circular vs NASA sticker, identical red textbooks differing by title).

| Matcher | Top-1 Acc | Hard-Distractor Discrimination | False Geometric Merges | Mean / P50 Pair Latency (ms) | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | --- | ---: |
| `openclip-vit-b-32` (global embedding) | `100.0%` (7/7) | `100.0%` (7/7), mean margin `+0.312` | N/A | 14,569 total (24 imgs) | 625.9 |
| **`opencv-sift-ransac`** *(selected default)* | `85.7%` (6/7) | `71.4%` (5/7) | **`0`** | **`22.0 / 21.6`** | **0.0** (CPU) |
| `opencv-orb-ransac` | `85.7%` (6/7) | `100.0%` (7/7) | 3 | `10.6 / 4.1` | 0.0 (CPU) |
| **`lightglue-aliked-ransac`** *(selected escalation)* | **`100.0%` (7/7)** | **`100.0%` (7/7)** | 3 *(blank bezels)* | `383.9 / 187.0` | 1,509.8 |

*Critical Finding:* Both `LightGlue+ALIKED` and `ORB` produced 3 false geometric verifications on shared template bezels/layouts (even when the true target had 3x–10x more inliers, e.g., `183` vs `18`). Therefore, JARVIS Trace **never automatically merges object identities** from local feature matches alone — reference-image matches are strictly presented as ranked visual hypotheses.

---

## 5. R7 — Tracking & Temporal Event Detection ([`r7_tracking_seg.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r7_tracking_seg.json))

Detector: `YOLO11s` (`imgsz=960, conf=0.12`), 90 frames per clip.

| Real CCTV Clip | Resolution / Source | Tracker | Unique Tracks | Observations | Longest Track | Continuity Ratio | Observable Events Detected | P50 / P95 (ms) | Peak VRAM (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `JT-V03` | 720p MEVID | `ByteTrack` | 2 (`backpack`, `handbag`) | 97 | 90 / 90 | **`1.00`** | 3 (`appeared`, `picked_up` w/ occlusion note) | **37.5 / 49.7** | 144.7 |
| `JT-V03` | 720p MEVID | `BoT-SORT` | 2 (`backpack`, `handbag`) | 97 | 90 / 90 | **`1.00`** | 3 (`appeared`, `picked_up` w/ occlusion note) | 52.8 / 68.5 | 122.0 |
| `CAP-03` | Real high-angle CCTV | `ByteTrack` | 4 (`suitcase`×2, `bottle`, `handbag`) | 248 | 90 / 90 | **`1.00`** | 5 (`appeared`, `picked_up`) | **21.1 / 29.1** | 122.0 |
| `CAP-03` | Real high-angle CCTV | **`BoT-SORT`** | 4 (`suitcase`×2, `bottle`, `handbag`) | **253** | 90 / 90 | **`1.00`** | **6 (incl. `moved` @ `39.8 px` displacement!)** | 38.7 / 56.9 | 122.0 |
| `video` (MEVID sample) | 1080p MEVID (people-only) | `ByteTrack` | 0 | 0 | 0 | 0.00 | 0 | 33.4 / 42.2 | 122.0 |
| `video` (MEVID sample) | 1080p MEVID (people-only) | `BoT-SORT` | 0 | 0 | 0 | 0.00 | 0 | 61.9 / 85.0 | 122.0 |
| `LeftBag` | **384×288 CAVIAR** *(legacy)* | `ByteTrack` / `BoT-SORT` | **0** | **0** | 0 | 0.00 | 0 *(288p below floor)* | 14.7 / 30.6 (`BT`), 16.1 / 28.1 (`BS`) | 141.9 |
| `LeftBag_PickedUp` | **384×288 CAVIAR** *(legacy)* | `ByteTrack` / `BoT-SORT` | **0** | **0** | 0 | 0.00 | 0 *(288p below floor)* | 14.5 / 22.2 (`BT`), 17.9 / 26.3 (`BS`) | 141.9 |

---

## 6. R8 & R9 — Complete End-to-End Hybrid Retrieval Pipeline ([`r8_r9_hybrid_e2e.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r8_r9_hybrid_e2e.json) & [`r9_real_cctv_postfix.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r9_real_cctv_postfix.json))

### 6.1 Real Authorized CCTV Suite (12 Live Clips, Live `YOLO11s-960`, `2,563` Observations + `1,010` Frame/Tile Fallbacks, `249` Tracks)

| Evaluation Iteration | P@1 | P@5 | R@1 | R@5 [95% CI] | MRR | mAP | NegFAR [95% CI] | All-Query P50 / P95 (ms) | Warm-Only P50 / P95 (ms) | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | --- | ---: |
| Baseline `OpenCLIP ViT-B-32` frame-only (R4) | 0.40 | 0.28 | 0.40 | 0.60 `[0.20, 1.00]` | 0.50 | 0.52 | 1.000 (8/8) | 18 / 21 | 18 / 21 | 625.9 |
| R8/R9 Initial Hybrid Run (`r8_r9_hybrid_e2e.json`) | 0.80 | 0.68 | 0.80 | 0.80 `[0.40, 1.00]` | 0.80 | 0.80 | **0.125 (1/8)** `[0.0, 0.375]` | **1,752 / 2,279** *(pre-warmed)* | **1,752 / 2,279** | 4,881.3 |
| **R9 Post-Fix Iteration** (`query_parser.py` clothing fix, `r9_real_cctv_postfix.json` — *in-sample on 5 positives*) | **1.00** | **0.72** | **1.00** | **1.00 `[1.00, 1.00]`** | **1.00** | **1.00** | **0.125 (1/8)** `[0.0, 0.375]` | **1,418 / 14,163** *(incl. 32.8 s cold 1st load)* | **1,413 / 1,725** *(max 1,763)* | **4,881.3** |

*Stratified by Real CCTV Collection (R9 Post-Fix):*
- `G507_ABC` (2 pos / 2 neg): `R@1 = 1.00`, `R@5 = 1.00`, **`NegFAR = 0.00 (0/2)`**
- `JT_VAL` (1 pos / 3 neg): `R@1 = 1.00`, `R@5 = 1.00`, **`NegFAR = 0.00 (0/3)`**
- `G507_R2` (2 pos / 3 neg): `R@1 = 1.00`, `R@5 = 1.00`, `NegFAR = 0.333 (1/3 — G507_R2_q04 carrying vs floor proximity)`

### 6.2 Controlled Fine-Grained Engineering Suite (4 Clips, 25 NL Queries + 7 Reference Photos, `r8_r9_hybrid_e2e.json`)

*(Uses GT boxes on synthetic schematic clips to isolate fine-grained attribute/OCR/spatial/temporal/rerank/matching channels.)*

| Capability Stratum | Queries | R@1 | R@5 | NegFAR | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Category (COCO) | 3 pos | **1.00** | **1.00** | — | Laptop, water bottle, backpack |
| Category (Open-Vocab) | 2 pos | 0.50 | 0.50 | — | Power bank matched; schematic `earbud case` abstained by VLM |
| Fine-Grained Attributes | 2 pos | **1.00** | **1.00** | — | Blue spiral notebook, bottle with yellow cap |
| Distinctive Features | 4 pos | 0.50 | 0.50 | — | Matched red circular sticker & white stripes+red zipper; `partial_match` on cover illustration, `insufficient_visual_detail` on transparent case |
| OCR Retrieval | 3 pos | **1.00** | **1.00** | — | *Introduction to Algorithms*, `SEN 403`, `NASA` sticker |
| Spatial Retrieval (Grounded Geometry) | 3 pos | **1.00** | **1.00** | — | Bottle beside laptop, backpack on chair, phone next to notebook |
| Temporal / Movement Retrieval | 2 pos | **1.00** | **1.00** | — | Bottle moved (`4.0–7.0s`), backpack placed on chair (`2.0–3.0s`) |
| Negative Queries (Absent / Wrong Color / Wrong OCR / Scoped Distractors) | 6 neg | — | — | **`0.000` (0/6)** | Zero false accepts across all 4 negative classes |
| **Overall Controlled NL (25q)** | **19 pos / 6 neg** | **0.8421** | **0.8421 `[0.684, 1.00]`** | **`0.000` `[0.0, 0.0]`** | **P50 = `672.9 ms`, P95 = `1,002.9 ms`**, Peak VRAM `4,881.3 MiB` |
| **Reference-Image Retrieval (7 rotated photos)** | **7 ref** | **1.00 (7/7)** | **1.00 (7/7)** | — | `158–266 ms/query`; separated paired sticker laptops & paired red textbooks |

---

## 7. R10 & R13 Summary (Optimization, Fault Injection & Capacity)

- **R10 Optimization (`r10_optimization.json`):** `YOLO11s` FP16 validated at `1.141x` speedup (`46.7 ms` P50) & `-42.8%` VRAM (`40.4 MiB`) with `0.9928` IoU parity vs FP32. `OpenCLIP ViT-B-32` FP32 retained after proving FP16 autocast regressed latency (`0.352x`) and VRAM (`+168 MiB`). `GPUResourceManager` completed 4 clean LRU evictions under `4,672 MiB` reserved with zero OOMs.
- **R13 Fault Injection (`r13_fault_injection.json`):** **`9/9` PASSED** (corrupted video rejection, missing file error, idempotent retry with zero duplicates, concurrent search during indexing, CUDA OOM eviction + CPU fallback, reranker load-failure graceful degradation, RTSP credential redaction, unreachable RTSP bounded 0.51 s fail-fast, disk headroom guard).
- **R13 Capacity (`r13_capacity_planning.json`):** Measured `~1.00–1.23` full fine-grained frames/sec aggregate on RTX 4060 Laptop GPU (`703.4 MiB` PyTorch VRAM) -> sustainably supports **1 busy 720p camera at `0.5 FPS`** (`1.997x` realtime); `2 busy cameras @ 0.5 FPS` is **not** sustainable (`0.958x` per-workload realtime -> requires `0.33 FPS` or motion gating), with `9.26 GB/cam/day` raw video storage.
- **R11 Regression Suites:** Backend `pytest tests/` **`250 passed, 0 failed`** (`31` skipped Postgres/live opt-ins, `81` subtests passed, including `11` fine-grained security/RBAC/unit tests); Frontend Vite build **PASS**; Playwright Chromium + Firefox **`64 passed, 0 failed`** (including fine-grained UI + axe-core accessibility audits).
