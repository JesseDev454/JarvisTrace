# JARVIS Trace — Fine-Grained Hybrid CCTV Retrieval Architecture (Section 11)

## 1. System Architecture Diagram

```mermaid
flowchart TD
    RTSP["Authorized IP Cameras / NVR / Uploads"] --> MTX["MediaMTX + FFmpeg Finalization"]
    MTX --> RAW["Original-Resolution Footage (SHA-256 Verified)"]
    RAW --> WORKER["Single-GPU Vision Worker (GPUResourceManager <= 5.8 GiB VRAM)"]

    subgraph Processing["Multi-Channel Indexing Layer (src/fine_grained/)"]
        WORKER --> DET["Routine Detector (YOLO11s-960) + Selective SAHI Tiling"]
        WORKER --> FB["Recall Safeguard: Full-Frame + 2x2 Spatial Tile Embeddings"]
        DET --> TRK["Tracking (ByteTrack/BoT-SORT) & Temporal Movement Analysis"]
        DET --> QUAL["Deterministic CCTV Quality Gate (Size, Laplacian Blur, Exposure, Blockiness)"]
        QUAL --> ATTR["Attribute Extraction (OpenCV HSV/Geometry + Selective VLM JSON)"]
        QUAL --> OCR["Forensic OCR (RapidOCR PP-OCRv4 + Non-Generative CLAHE)"]
        DET --> GEO["Grounded Spatial Relations (beside, on, underneath, near)"]
        DET --> EMB["Crop Semantic & Appearance Embeddings"]
    end

    ATTR & OCR & GEO & EMB & TRK & FB --> STORE["Structured Observation Store (SQLite WAL / PostgreSQL 0011)"]

    subgraph Search["Hybrid Retrieval & Calibration Layer"]
        NLQ["Natural Language Query"] --> PARSE["Query Parser (Category, Colors, Parts, Markings, OCR, Spatial, Temporal)"]
        REF["Reference Object Photo"] --> REFSEARCH["Appearance + Local Feature Geometric Verifier (SIFT/LightGlue RANSAC)"]
        PARSE --> FUSE["Transparent Multi-Channel Evidence Scoring + Contradiction Penalty"]
        STORE --> FUSE
        STORE --> REFSEARCH
        FUSE --> DEEP["On-Demand Deep Open-Vocab Localization (if fast index misses)"]
        FUSE --> VLM["Single-Pass Qwen3-VL-2B Yes/No Logit Reranker (Top-K, ~0.83s warm)"]
        VLM --> CAL["Calibrated Outcome Classifier (Strong / Possible / Partial / Insufficient Detail / No Reliable Match)"]
    end

    CAL & REFSEARCH --> UI["Authenticated JARVIS Trace UI + Forensic Original Playback"]
```

## 2. Key Architectural Design Decisions

1. **Object-Centric Index + Mandatory Frame/Tile Recall Safeguard:**
   Every sampled frame stores BOTH localized object observations (`fg_observations`) AND full-frame + 2×2 overlapping tile embeddings (`fg_frames`). Objects outside closed-vocabulary detector classes (e.g., earbud cases, power banks, fans, helmets, clocks) remain retrievable through spatial tiles and on-demand open-vocabulary localization.
2. **Single-Pass Logit Reranking vs Caption Generation (Breakthrough Optimization):**
   Prior `open-object-search` experiments generated full captions with Qwen3-VL-2B, costing **255–401 seconds** per benchmark run (~20 s/query) and collapsing recall. Replacing free-text generation with a **single forward-pass Yes/No logit extraction** (`Qwen3VLRerankerAdapter`) reduced warm query latency to **~0.83 seconds** across Top-5 candidates while slashing negative-query FAR from **100% -> ≤ 25%** (and **0%** on G507 A–C!) without losing multi-granularity recall.
3. **Separate Transparent Evidence Channels & Contradiction Gating:**
   Each candidate retains separate scores for `semantic_cosine`, `category_score`, `attribute_score`, `ocr_score`, `spatial_score`, `temporal_score`, `vlm_rerank_score`, `evidence_hits`, and `contradictions`. Explicit mismatches (e.g., requesting `yellow laptop` when observed primary color is `black`, or requesting `CSC 999` when OCR reads `SEN 403`) actively demote candidates instead of hiding behind an opaque average.
4. **Grounded Geometry for Spatial & Temporal Queries:**
   Spatial predicates (`beside`, `on`, `underneath`, `inside`, `near`) are computed directly from detected box/mask coordinates (`src/fine_grained/spatial_temporal.py`), never from hallucinated caption text. Temporal movement events (`appeared`, `placed`, `moved`, `picked_up`) are computed strictly from consecutive observed track frames, emitting explicit `gap_warnings` across unobservable intervals.
5. **Forensic Non-Generative Image Quality Handling:**
   `assess_observation_quality()` computes pixel size, Laplacian sharpness, exposure, dynamic range, and 8×8 compression blockiness. When an object falls below resolution/sharpness thresholds for markings or text, the system emits `insufficient_visual_detail` rather than guessing or running generative super-resolution.
6. **8 GB VRAM Lifecycle Control (`GPUResourceManager`):**
   Lazy loading + strict VRAM cap (`5,800 MiB`) + LRU eviction + automatic CUDA OOM eviction and CPU fallback ensure YOLO11s, OpenCLIP, and Qwen3-VL-2B operate safely on a single RTX 4060 Laptop GPU without ever disrupting live recording or playback.
