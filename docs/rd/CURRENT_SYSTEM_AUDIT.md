# JARVIS Trace — Current System Audit (Milestone R0)

- **Audit date (UTC):** 2026-12-11
- **Source repository:** `C:\Users\hp\Documents\group8-visual-asset-retrieval`
- **Isolated R&D worktree:** `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd`
- **Isolated R&D branch:** `rd/jarvistrace-fine-grained-retrieval` (branched from `c7de49432bc58e7be47019c0f9f117f21165c63a`)
- **Rollback procedure:**
  ```powershell
  git -C C:\Users\hp\Documents\group8-visual-asset-retrieval worktree remove C:\Users\hp\Documents\ChatGPT\jarvistrace-rd
  git -C C:\Users\hp\Documents\group8-visual-asset-retrieval branch -D rd/jarvistrace-fine-grained-retrieval
  ```
  All existing worktrees, frozen checkpoints (`main` at `d426083`, `codex/phase-4-2-relevance-retention` at `1e3c821`, `codex/stage-8-4-4-operating-profiles` at `c7de494`, `codex/open-object-search` at `c7de494`, `codex/phase-6-5-1-foundation` at `b9c7968`) remain completely unmodified.

## 1. Verified Hardware & Software Environment

| Component | Measured Value |
| --- | --- |
| Machine | HP Victus by HP Gaming Laptop 16-r0xxx |
| CPU | 13th Gen Intel Core i7-13620H (10 cores / 16 logical processors) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB VRAM (WDDM, Driver 621.40, CUDA UMD 13.5) |
| System RAM | 39.7 GB DDR5 |
| Storage (`C:\`) | 1,906.48 GB total (848.19 GB used, **1,058.29 GB free**) |
| OS | Windows host |
| Existing project Python (`.venv`) | Python 3.13.17, PyTorch `2.14.0+cu130` (`CUDA: True`), `ultralytics 8.4.202`, `open_clip_torch 3.3.0`, `transformers 5.23.0`, `timm 1.0.31`, `accelerate 1.15.0`, `huggingface_hub 2.4.0`, `opencv-python 5.0.0.93`, `chromadb 1.5.9`, `pgvector 0.5.1`, `psycopg 3.3.8`, `SQLAlchemy 2.1.8`, `alembic 1.20.1`, `fastapi 0.162.0`, `onnxruntime 1.31.1` |
| Python 3.12 via `uv` | `cpython-3.12.16` pre-installed at `C:\Users\hp\AppData\Roaming\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe` |
| Node / Frontend | Node.js + npm; React 19.3.1, Vite 8.3.0, TypeScript 6.0.3, Playwright 1.63.0, HLS.js 1.7.4 |
| Media & Infra | FFmpeg / FFprobe (WinGet Gyan.FFmpeg), MediaMTX v1.21.3 (`C:\Users\hp\Downloads\mediamtx_v1.21.3_windows_amd64\mediamtx.exe`, SHA-256 `13a0bfaa852d83ce976c94342a1af130941bd79fac2c1e95a2175879c92304c0`), Docker 29.8.2 (daemon currently stopped), native PostgreSQL 18 service (`postgresql-x64-18`, port 5432 running; Docker pgvector container on port 15432 currently stopped) |

## 2. Recovered Repository & Worktree Inventory

| Worktree / Branch | HEAD | State | Notes |
| --- | --- | --- | --- |
| `main` / `origin/main` | `d426083` | Frozen checkpoint | Phase 7.1 published and approved |
| `C:\Users\hp\Documents\group8-visual-asset-retrieval` (`codex/phase-4-2-relevance-retention`) | `1e3c821` | Dirty (uncommitted Phase 5/6 files) | Houses `.venv`, `datasets/`, `outputs/`, `mediamtx/`, `scene-search-prototype/.env`, `yolo11n.pt`, `yolo11m.pt` |
| `C:\Users\hp\.codex\worktrees\publish-phase-7-1\group8-visual-asset-retrieval` (`codex/stage-8-4-4-operating-profiles`) | `c7de494` | Clean | Latest committed production candidate (Stages 7.2–8.4.4) |
| `C:\Users\hp\.codex\worktrees\open-object-search\group8-visual-asset-retrieval` (`codex/open-object-search`) | `c7de494` | Dirty (uncommitted R&D) | Experimental open-object search, SmolVLM2/Qwen3-VL verification harness |
| `C:\Users\hp\AppData\Local\Temp\jarvistrace-main-5773bdba39` (`codex/phase-6-5-1-foundation`) | `b9c7968` | Dirty | Historical Phase 6.5.1 worktree |
| `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd` (`rd/jarvistrace-fine-grained-retrieval`) | `c7de494` | Active isolated R&D | Created for this directive |

## 3. Existing Implemented Capabilities (Verified from Source at `c7de494`)

1. **Ingestion & Media Transport (`src/camera_infrastructure.py`, `src/stage12_ingest.py`, `src/ts_finalization.py`, `config/mediamtx/mediamtx.yml`)**
   - MediaMTX RTSP/HLS proxy with scoped per-camera authorization (`/api/cameras/{camera_id}/live/{asset}`).
   - Authenticated MP4 upload (`POST /api/recordings/upload`), MediaMTX completion hook (`POST /api/mediamtx/segment`), SHA-256 content verification, MPEG-TS durable finalization, and authenticated HTTP Range playback (`GET /media/{media_id}`).
2. **Persistence & Migrations (`migrations/versions/0001..0010`)**
   - PostgreSQL + `pgvector` schema through `0010_protected_derivatives`: users, sessions (hashed `HttpOnly` `SameSite=Strict` cookies), camera grants, cameras, recordings, durable jobs with heartbeat leases, visual embeddings (frame and versioned crops), segment events, and protected WebP derivatives.
3. **Detection, Tracking & Movement (`src/phase3_tracking.py`, `src/phase5_movement.py`, `src/continuous_segments.py`, `src/workspace_crops.py`)**
   - Closed-vocabulary `YOLO11n` (`yolo11n.pt`, SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`) limited to COCO portable-object classes.
   - Recording-local ByteTrack / BoT-SORT tracking; recording-local appearance history (`GET /api/recording-history/{media_id}`) and heuristic movement diagnostics.
   - Single-worker continuous processing with file-based GPU workstation slot locking and PostgreSQL commit-time lease fencing.
4. **Search & Retrieval (`src/clip_encoder.py`, `src/visual_index.py`, `src/hybrid_search.py`, `src/stage11.py`, `src/stage12.py`)**
   - Single-encoder `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`, 512-d) for full-frame and YOLO11n crop embeddings.
   - 4-second window RRF fusion combining visual channel and optional reviewed text channel (`all-MiniLM-L6-v2`).
   - Hardcoded regex class routing (`src/workspace_crops.py`) only for `suitcase` (28) and `laptop` (63); single uncalibrated cosine cutoff (`0.232011`).
5. **Frontend (`frontend/src/`)**
   - React 19 + Vite 8 + TypeScript 6 production bundle following the approved JarvisTrace design system (`references/jarvistrace-approved/`), with Manrope and IBM Plex Mono bundled fonts, camera directory, live HLS view, historical playback, timeline scrubber, appearance history, search workspace, and administration settings.

## 4. Confirmed Gaps & Known Failures (Motivating This Directive)

1. **No open-vocabulary detection:** Portable objects outside COCO subset (notebooks, textbooks, chargers, power banks, earbud cases, wallets, umbrellas, fans, helmets, stickers) are missed by YOLO11n crops.
2. **Severe negative-query false acceptance:** Baseline OpenCLIP + RRF returns 5/5 (100%) absent queries with false candidates (50/50 false windows across 5 verified negative queries in prior `open-object-search` audits; uncalibrated thresholds either admit false matches or destroy recall).
3. **No fine-grained attribute recognition:** Cannot reliably distinguish color + part + sticker + pattern + material (e.g., black laptop with red circular sticker, blue spiral notebook, bottle with yellow cap).
4. **No OCR channel:** Zero text extraction for book titles, course labels (`SEN 403`), logos, or sticker text.
5. **No reference-image retrieval or local geometric matching:** No DINOv2/DINOv3 appearance index or LightGlue/ALIKED/SIFT local-feature verification to distinguish identical-category objects differing only by a small visual feature.
6. **No spatial relationship grounding:** Spatial queries ("bottle beside laptop", "backpack on chair") rely purely on weak global CLIP similarity rather than grounded box/mask geometry.
7. **No explicit calibrated uncertainty / abstention states:** Search returns raw ranked windows without calibrated `strong_match` / `possible_match` / `partial_match` / `insufficient_visual_detail` / `no_reliable_match` outcomes.
8. **Single-model static GPU lifecycle:** Models remain resident without an explicit VRAM-budgeted lazy load/unload scheduler for 8 GB RTX 4060 multi-model pipelines; dual 1080p24 continuous indexing exceeded single-worker throughput (`Stage 8.4.4`).
9. **Deployment packaging gaps:** Native Windows demo exists (`src/demo_windows.py`), but complete reproducible Docker Compose multi-service stack and Ubuntu Linux on-premises GPU server deployment packages are not yet built.

## 5. Pre-Cached Local Models & Datasets Audited

### Cached HuggingFace Models (`C:\Users\hp\.cache\huggingface\hub`)
- `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (577.1 MB, rev `1a25a446712ba5ee05982a381eed697ef9b435cf`)
- `IDEA-Research/grounding-dino-tiny` (1,185.8 MB, rev `a2bb814dd30d776dcf7e30523b00659f4f141c71`)
- `Qwen/Qwen3-VL-2B-Instruct` (4,069.0 MB, rev `89644892e4d85e24eaac8bacfd4f463576704203`)
- `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (8,574.4 MB, rev `be92141c8d0ceb98596a923c308ac2bbb4a7c466`)
- `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (1,939.4 MB, rev `4cde9d208e19519c36917aa170fffc7e381aa0ad`)
- `sentence-transformers/all-MiniLM-L6-v2` (87.3 MB, rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`)
- *Note:* `laion/CLIP-ViT-L-14` and `timm/vit_large_patch14_clip_224.openai` cache directories contain 0.0 MB (no weight blobs).

### Audited Existing Footage (`C:\Users\hp\Documents\group8-visual-asset-retrieval\datasets` & `outputs`)
- **MEVID G507 CCTV footage:** 11 five-minute `.avi` clips + human-verified evaluation collections:
  - `validation_round2` (6 clips `g507_v2_01..06`, 5 human-confirmed queries: 2 positive, 3 negative).
  - `provisional_abc_01` (3 source-disjoint clips A/B/C, 4 human-verified queries: 2 positive, 2 negative).
- **JT Reserved Validation (`outputs/stage-6-5-3-2/untouched-validation`):** 3 clips (`JT-V01` Charades GOPZI, `JT-V02` Charades W019T, `JT-V03` MEVID G507 13:20) with 4 human-verified queries (1 positive Backpack, 3 verified negatives: Red wheeled suitcase, Yellow laptop, Acoustic guitar) plus supplemental human observation intervals (bottle, laptop, handbag, mobile phone, tabletop fan, round wall clock, white motorcycle helmet).
- **Visym CAP (CC-BY-4.0):** `CAP-01.mp4`, `CAP-02.mp4`, `CAP-03.mp4` (laptop, phone, backpack staged high-angle footage; unverified for fine-grained stickers/OCR).
- **CAVIAR:** `LeftBag.mpg`, `LeftBag_PickedUp.mpg`, `LeftBag_AtChair.mpg`, `LeftBag_BehindChair.mpg`, `LeftBox.mpg` (stationary/abandoned/picked-up bag CCTV scenarios).
- **R1.1 Acquisition:** 7 Charades `.mp4` clips + 1 MEVA KF1 `G331` `.avi` clip (unreviewed).
- **Critical Dataset Gap Identified:** Existing CCTV datasets do **not** contain high-resolution stickers, distinct book titles/covers, course labels (`SEN 403`), earbud cases, chargers, power banks, or paired identical-category distractors differing by a small marking. We will create a dedicated controlled fine-grained portable-object benchmark (explicitly separated as controlled synthetic/rendered engineering fixtures) **and** a physical CCTV recording protocol for real human-recorded footage.
