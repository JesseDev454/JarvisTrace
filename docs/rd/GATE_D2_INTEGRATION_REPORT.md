# JARVIS Trace — Gate D.2 Application Integration Report

- **Worktree / Branch:** `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd` on `rd/jarvistrace-fine-grained-retrieval`
- **Immutable Baselines Preserved:** Gate D (`50256fe`), Gate D.1 (`b1eab20`), Gate B archive (`outputs/B6/Gate-B-Review-4.zip`), Gate D archive (`outputs/GateD/JarvisTrace-Gate-D-Review.zip`), Gate D.1 archive (`outputs/GateD1/JarvisTrace-Gate-D1-Review.zip`), and frozen production repository (`C:\Users\hp\Documents\group8-visual-asset-retrieval` at `HEAD = 1e3c821`, untouched by Gate D.2; pre-existing Dec 2–8 Phase 5/6 working-tree items remain unmodified).
- **Approved Frontend Status:** Strictly preserved (`0` changed lines under `frontend/` vs `b1eab20`).
- **Current Readiness Classification:** **Level 4 — Deployable Application Candidate Verified on Native Windows & Docker Compose (Physical CCTV Validation Frozen; Level 5 Explicitly Deferred Pending Physical Capture `B1`)**.

---

## 1. Executive Summary

Gate D.2 transitioned the validated Gate D.1 evidence-association research stack into reusable, persistent, retry-safe application services wired into the full JARVIS Trace runtime — **without wrapping benchmark scripts** and without touching the frozen production branch or approved UI design.

Key delivered outcomes:
1. **Reusable Application Services (`gate-d2-v1`):** Implemented [`d2_models.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/d2_models.py), [`d2_indexing_service.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/d2_indexing_service.py), and [`d2_search_service.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/d2_search_service.py) with pinned offline revisions (`local_files_only=True`), SHA-256 auxiliary weight checks (PP-OCRv6 Small ONNX & RAFT Small), cooperative `GPUResourceManager` (`≤ 5,800 MiB`), and full 100% permissive commercial licensing (**Apache-2.0 / BSD-3-Clause** — removing AGPL-3.0 YOLO11s from the active Gate D.2 runtime).
2. **PostgreSQL 17 + `pgvector` 768-dim Schema (`0013_d2_siglip768_assoc`):** Added [`0013_d2_siglip768_and_association.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/migrations/versions/0013_d2_siglip768_and_association.py) atop `0012_fg_runtime`, adding `embedding_768 vector(768)` with HNSW cosine indexes (`ix_fg_observations_cosine_768`, `ix_fg_frames_cosine_768`) and `evidence_json` on `fg_observations`, while keeping legacy 512-dim columns intact for safe rollback.
3. **Zero Incomplete / Zero Wrong-Box Retrieval Across All 43 Evaluation Queries:**
   - Controlled `dev` (19 positive + 6 negative): **`17/19` Joint@1 (`89.5%`), `8/9` Attribute, `3/3` Spatial, `2/2` Action, `6/6` Negative Rejection (`0.0%` FAR), `0` Wrong Box, `0` Incomplete (`19/19` returned hits 100% joint)** — completely eliminating both Gate D.1 secondary defects (`cq04` backpack-as-power-bank and `cq10` underexposed secondary laptop) while keeping `cq05` (earbud case) and `cq11` (transparent phone case) honestly separated in Review Mode.
   - Disjoint unseen `gen` (12 positive + 6 negative, zero tuning): **`11/12` Joint@1 (`91.7%`), `6/7` Attribute, `2/2` Spatial, `3/3` Action, `6/6` Negative Rejection (`0.0%` FAR), `0` Wrong Box, `0` Incomplete (`11/11` returned hits 100% joint)** — keeping `gq02` (green sticker) honestly separated in Review Mode.
4. **Full Real-Service End-to-End Verification (Native Windows & Docker Compose):** Both environments passed live FFmpeg RTSP → MediaMTX recording (with vision-worker offline) → durable PostgreSQL `0013` job queueing → GPU Gate D.2 indexing (`embedding_768`) → authenticated OCR, spatial, temporal, and negative searches → exact SHA-256 original playback + `0.000 s` FFprobe sequential frame parity → vision-worker outage playback independence (`200`) → mid-session permission revocation (`403` search & playback).
5. **Full Regression Suite (Zero Skips):** `140 passed, 0 skipped, 23 subtests passed` in `80.54 s` against disposable PostgreSQL 17 (`pgvector 0.8.7`) and live MediaMTX (`GROUP8_TEST_POSTGRES=1`, `GROUP8_TEST_MEDIAMTX` enabled).
6. **Physical Validation Governance Lock:** Sealed [`PHYSICAL_EVALUATION_FREEZE.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/PHYSICAL_EVALUATION_FREEZE.json) (`SHA-256: da305db70dd9a4ed427ee11d4d50e3cda96872e13122aeee2c64e1fe245de723`, verified `14/14` pin checks via [`tools/gate_d2_physical_freeze.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/tools/gate_d2_physical_freeze.py)) locking all model versions, thresholds, and scoring rules prior to any physical CCTV capture or evaluation.

---

## 2. Architecture & Component Integration

| Component | File(s) | Responsibility |
| --- | --- | --- |
| **Pinned Offline Model Pool** | [`src/fine_grained/d2_models.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/d2_models.py) | Resolves exact pinned HF snapshots across Windows host & Linux Docker containers (`local_files_only=True`), verifies SHA-256 receipts for PP-OCRv6 Small ONNX and RAFT Small, manages GPU VRAM budgets (`≤ 5,800 MiB`) via `GPUResourceManager`. |
| **Persistent Indexing Service** | [`src/fine_grained/d2_indexing_service.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/d2_indexing_service.py) | Verifies recording SHA-256, runs priority-ordered 3-pass open-vocab localization (`OmDet-Turbo` primary + unfamiliar + `Grounding DINO Tiny` primary), SAM 2.1 Tiny segmentation + hierarchical parent-child association, writes auditable PNG views (`tight`, `comp_mask`, `soft_mask`) with SHA-256 digests, generates versioned 768-dim `SigLIP 2` embeddings (objects + full-frame & 2×2 tile recall safeguard), builds tracks with selective single-frame `RAFT Small` flow, runs **representative-observation PP-OCRv6** with `ContentAddressedOCRCache`, and persists idempotently to PostgreSQL/SQLite. |
| **Persistent Search & Verification Engine** | [`src/fine_grained/d2_search_service.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/d2_search_service.py) | `GateD2SearchService` + `GateD2RuntimeEngine`: fail-closed C-01 RBAC scoping, 768-dim `SigLIP 2` dual-view (`0.5*soft + 0.5*tight`) ranking, grounded spatial/temporal/attribute/OCR verification, `fixed4_diverse` / `adaptive_d1` / `hybrid_staged` verification with `BoundedVLMCache` (`bypass_cache` support), reference-image search with SIFT RANSAC geometric verification, mandatory frame-level recall safeguard, and strictly separated `confirmed_results` vs `review_mode_candidates`. |
| **Structural Evidence Association & Guards** | [`src/fine_grained/evidence_association.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/evidence_association.py) | Added `is_observation_eligible()` (`can_resolve_color` enforcement), `evaluate_dual_view_confirmation()` (boundary-halo contradiction guard), and brief 1-sample carry/occlusion gap track re-association with explicit `displacement_across_occlusion_gap` warnings. |
| **PostgreSQL 0013 Migration & Store** | [`migrations/versions/0013_d2_siglip768_and_association.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/migrations/versions/0013_d2_siglip768_and_association.py), [`src/fine_grained/pg_store.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/pg_store.py), [`src/fine_grained/observation_store.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/observation_store.py) | Adds `embedding_768 Vector(768)` + HNSW cosine indexes (`vector_cosine_ops`) on `fg_observations` and `fg_frames`, `evidence_json` persistence, `d2_stats()`, and scoped `search_observations_vector_768()`. Preserves `stats()` 4-key contract and backward compatibility. |
| **Worker, RPC, API & Deployment Wiring** | [`src/fine_grained/worker_integration.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/worker_integration.py), [`src/fine_grained/vision_rpc.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/vision_rpc.py), [`src/fine_grained/vision_worker_app.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/vision_worker_app.py), [`src/fine_grained/api_router.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/api_router.py), [`deploy/docker-compose.yml`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/deploy/docker-compose.yml), [`deploy/windows/start_jarvistrace.ps1`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/deploy/windows/start_jarvistrace.ps1) | `JARVISTRACE_RETRIEVAL_STACK=d2` default (cleanly toggleable back to `legacy`), `verification_strategy` and `bypass_cache` forwarded through authenticated API → internal bearer RPC (`180 s` configurable timeout for cold bind-mount loads) → single-GPU `vision-worker`, read-only `/app/aux_models:ro` mounted strictly on `vision-worker`, and full `_public_result()` path sanitization. |

---

## 3. Resolution of Known Defects & Integration Bugs Found During Live Testing

Every fix below is a general structural rule grounded in physics, geometry, or systems engineering — zero per-clip hardcoding or synthetic threshold chasing:

1. **Defect #1 — `cq04` Secondary Backpack Returned as Power Bank (RESOLVED):**
   - *Root Cause:* In Gate D.1, a tightly cropped plain black backpack (`comp_mask = 0.706, tight = 0.531`) had its curved handle/straps exposed in the narrow non-neighbor soft halo (`soft_mask = 0.047`), yet passed the old `comp > 0.50 and tight > 0.50` fallback. Furthermore, an experimental Grounding DINO `"phone charger"` prompt initially caused chair-seat bars to mask out the lower half of backpacks.
   - *General Fix:* Implemented `evaluate_dual_view_confirmation()` requiring strong interior agreement (`comp_mask >= 0.85` and `tight >= 0.70`) whenever the soft boundary halo contradicts the interior (`soft_mask <= 0.50`), and restored the validated 3-pass open-vocab prompt cascade (`D2_PRIMARY_PROMPTS` + `D2_UNFAMILIAR_PROMPTS`).
   - *Result:* `cq04` now confirms **only** the true `power_bank` (`0` incomplete hits across all `dev` & `gen` queries).
2. **Defect #2 — `cq10` Underexposed Low-Light Secondary Laptop (RESOLVED):**
   - *Root Cause:* `obs#73` (`ctrl_03_lowlight_distant_blur`, `can_resolve_color=False`, `low_illumination`) bypassed pre-VLM filtering on `"Find a black laptop with a red circular sticker"` because `is_observation_eligible()` checked `can_resolve_small_marking` but did not enforce `can_resolve_color` when queries specify primary colors.
   - *General Fix:* `is_observation_eligible()` now enforces `quality.can_resolve_color == True` whenever `parsed.primary_colors` is non-empty, routing underexposed candidates to Review Mode with `insufficient_color_visibility`.
   - *Result:* `cq10` confirms **only** rank-1 `ctrl_01_desk_laptops_clean` `laptop_red_sticker` (`0` secondary leaks).
3. **Production Bug Caught on `gen_01` — Broken-SAM Composite Box Swallowing Standalone Objects:**
   - *Root Cause:* A multi-object composite detection spanning an entire desk received a failed SAM mask (`sam_score = 0.112`) yet claimed 4 validly segmented standalone objects (`sam >= 0.95`) as `child_component_ids`, hiding `gq08` (`bottle beside laptop`).
   - *General Fix:* Only validly segmented parent observations (`not is_scene_background`, `sam >= 0.50`, `component_fraction >= 0.50`) may bind child components, and failed-SAM boxes are excluded from spatial intervening-object geometry checks. Covered by `test_broken_sam_composite_parent_cannot_swallow_standalone_objects`.
4. **Production Bugs Caught During Live RTSP/MediaMTX End-to-End Runs:**
   - **Alembic revision length:** PostgreSQL `alembic_version.version_num` is `VARCHAR(32)`; shortened `0013` revision ID to `0013_d2_siglip768_assoc` (`22` chars).
   - **H.264/fMP4 keyframe seek drift during RAFT probing:** OpenCV `CAP_PROP_POS_FRAMES` on MediaMTX H.264 segments snapped back to GOP keyframes (`-g 16`), returning `0.0` optical flow. Replaced with exact sequential `cap.grab()` decoding in `_decode_single_frame_pair()`.
   - **Brief carry-frame track fragmentation at 2-second sampling:** When an object is occluded/missed for 1 sample frame mid-carry (`f=16 -> [missed f=24] -> f=32`), Pass 2 of `build_multi_observation_tracks()` now re-associates departed tracks across `1 <= fi - last_fi <= 2` only when the prior spot is unoccupied, size & appearance (`cos >= 0.88`) match, and an explicit `displacement_across_occlusion_gap(16->32)` warning is logged.
   - **WSL2 Docker 9P bind-mount cold-load timeout:** Cold-loading `Qwen3-VL-2B-Instruct` (`4.27 GB`) across Windows-to-WSL2 9P takes `~53 s`, tripping the old `60 s` client timeout. Raised `RemoteVisionEngineClient` default timeout to `180 s` (`JARVISTRACE_VISION_RPC_TIMEOUT_S`).
5. **Honest Review-Mode Separation Preserved:** `cq05` (earbud case), `cq11` (transparent phone case), and `gq02` (green sticker) remain strictly in separated `review_mode_candidates` (`confirmed_count=0`). No threshold tuning was attempted to force 100% synthetic recall.

---

## 4. End-to-End Real-Service Verification Summary

Both Native Windows ([`outputs/GateD2/native_windows_e2e/evidence.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2/native_windows_e2e/evidence.json)) and Docker Compose ([`outputs/GateD2/docker_compose_e2e/evidence.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2/docker_compose_e2e/evidence.json)) verified the full live pipeline against `ctrl_01_desk_laptops_clean.mp4` (`4.0 fps`, `11.75 s` recorded segment, `2.0 s` live sampling):

| Verification Check | Native Windows E2E | Docker Compose GPU E2E |
| --- | --- | --- |
| **PostgreSQL 17 + `0013` Migration** | `0013_d2_siglip768_assoc` (`PASS`) | `0013_d2_siglip768_assoc`, `pgvector 0.8.7` (`PASS`) |
| **RTSP → MediaMTX Recording (Vision Offline)** | Native `mediamtx.exe` + PS1 hook + duplicate hook `202 duplicate=True` (`PASS`) | Linux MediaMTX container + replay hook + job queued offline (`PASS`) |
| **Worker Crash Recovery & Bounded Concurrency** | Lease crash (`attempt=1`) recovered (`attempt=2`); concurrent search safely returned `503` (`3,125.7 ms`) (`PASS`) | Worker stop (`exit_code=0`) → playback `200` → restart → search `200` (`PASS`) |
| **Gate D.2 Indexing (`embedding_768` Parity)** | `47/47` obs + `30/30` frames (`100%` 768-dim), `8` tracks, `6` RAFT calls, `9` rep-OCR calls in `27.51 s` (`40.20 s` wall) | `47/47` obs + `30/30` frames (`100%` 768-dim) on RTX 4060 in `54.35 s` wall |
| **Internal RPC Auth (`/internal/health`)** | Unauth `401` / Bearer `200` (`retrieval_stack=d2`) (`PASS`) | Unauth `401` / Admin health `execution_mode=remote_vision_worker, stack=d2` (`PASS`) |
| **OCR Search (`NASA sticker`)** | `confirmed=1`, `bbox=[467,337,743,528]`, `NASA`, `11.20 s` cold (`3` VLM calls) | `confirmed=1`, `bbox=[467,337,743,528]`, `NASA`, `53.15 s` cold 9P (`3` VLM calls); cached `0` VLM calls (`3` hits) |
| **Spatial Search (`bottle beside laptop`)** | `confirmed=1`, `geom=0.9731`, `pair_vlm=0.9991`, `8.60 s` (`11` VLM calls) | `confirmed=1`, `geom=0.9731`, `pair_vlm=0.9985`, **`1.24 s`** warm (`11` VLM calls) |
| **Temporal Search (`bottle was moved`)** | `confirmed=1`, `disp=745.0 px`, `RAFT=73.44 px`, `gap_warning` logged, **`0.63 s`** (`2` VLM calls) | `confirmed=1`, `disp=745.0 px`, `RAFT=73.44 px`, `gap_warning` logged, **`0.33 s`** warm (`2` VLM calls) |
| **Negative Query (`Find an umbrella`)** | `confirmed=0`, `possible_match_review_only`, `4.33 s` (`16` VLM calls) | `confirmed=0`, `possible_match_review_only`, **`1.69 s`** warm (`16` VLM calls) |
| **Original Playback SHA-256 & Frame Parity** | Exact SHA-256 match, `target_s=6.0`, **`pts_err_s=0.0`**, pixel-identical PNG (`PASS`) | Exact SHA-256 match, `hit_t=6.0`, **`pts_err_s=0.0`**, pixel-identical PNG (`PASS`) |
| **Playback Independence During Vision Outage** | Worker stopped → playback `200`, search `503` (`PASS`) | Worker stopped → playback `200` (`PASS`) |
| **RBAC Denial + Mid-Session Revocation** | Unauth cam `403`; post-revocation search `403` + playback `403` + `2` PG audit rows (`PASS`) | Unauth cam `403`; post-revocation search `403` + playback `403` (`PASS`) |

---

## 5. Regression Test Verification

Executed full 14-module regression suite with disposable PostgreSQL 17 (`pgvector 0.8.7`) and native MediaMTX (`outputs/GateD2/postgres_regression.log`):
- **Result:** **`140 passed, 0 skipped, 23 subtests passed in 80.54 s`** (`PYTEST_EXIT=0`).
- **Includes:** Gate D.2 unit & PostgreSQL `0013` pgvector(768) HNSW tests (`test_gate_d2.py`), Gate D.1 association/spatial/temporal tests (`test_gate_d1.py`), Gate D & Gate C scorer/integrity tests (`test_gate_d.py`, `test_gate_c.py`), Gate B acquisition/admission/wheel tests, fine-grained retrieval & RBAC tests (`test_fine_grained_retrieval.py`), visual index + live MediaMTX tests (`test_visual_index.py`), Stage 12 workspace security/API/worker tests, hybrid RRF fusion tests, and protected derivative timestamp parity tests.

---

## 6. Physical CCTV Validation Freeze

[`docs/rd/PHYSICAL_EVALUATION_FREEZE.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/PHYSICAL_EVALUATION_FREEZE.json) freezes all model revisions, auxiliary SHA-256 hashes, thresholds, acceptance criteria, and annotation rules before opening the sealed 21-recording / 6-session physical CCTV dataset:
- Verification receipt: [`outputs/GateD2/freeze_check.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2/freeze_check.json) → `status = "FROZEN_VERIFIED"`, `checks_passed = 14`, `recordings_required = 21`, `sessions_required = 6`, `freeze_sha256 = "da305db70dd9a4ed427ee11d4d50e3cda96872e13122aeee2c64e1fe245de723"`.
- Zero synthetic or fabricated physical recordings or annotations exist. Level 5 remains explicitly withheld until authorized human-recorded footage passes `python -m tools.gate_d_intake` and `tools.gate_d_physical.evaluate`.
