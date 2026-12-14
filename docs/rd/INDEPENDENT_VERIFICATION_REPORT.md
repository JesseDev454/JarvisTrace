# JARVIS Trace — Independent Verification & Adversarial QA Audit Report (Section 19)

> **12 December 2026 · follow-up** [Review checkpoint and reproduction](GATE_B_REVIEW.md) supersedes earlier status below. Native search with Compose PostgreSQL and Linux recorder transport verified separately. Full GPU Compose, controlled reranking and physical validation remain open. No Level 5 or production promotion.

> **12 December 2026 · current status** A separate read-only reviewer audited 384b82d. Follow-up tests verified fail-closed scopes, disabled worker write route, secret rejection, camera revocation, lease fencing and transactional rollback. No external signoff. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

> **13 December 2026 · Gate D.1 Retrieval Recovery QA** A fresh read-only QA subagent audited Gate D.1 (parent `50256fe`) with verdict `PASS_WITH_FINDINGS` (0 critical, 5 major, 7 minor). All 5 major and 7 minor findings were remediated, re-verified via upgraded stdlib audits (`dev`: `PASS`, `119` obs, `208` cands; `gen`: `PASS`, `91` obs, `100` cands; both `24/24` bit-exact reverse-order VLM replay with `0.0` max diff), and confirmed with `114 passed, 10 subtests passed, 0 skipped` against disposable PostgreSQL 17 `pgvector 0.8.7`. See Section 7 below and [Gate D.1 Report](GATE_D1_REPORT.md). Production untouched; readiness remains strictly Level 4 pending physical CCTV (`B1`).

- **Audit Date (UTC):** 2026-12-11
- **Auditor Role:** Independent Adversarial QA & Verification Engineer (Read-Only Direct Disk Inspection — Zero Files Modified)
- **Candidate Target:** `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd` (branch `rd/jarvistrace-fine-grained-retrieval`)
- **Frozen Baseline Target:** `C:\Users\hp\Documents\group8-visual-asset-retrieval` (`main` at `d426083`, `codex/phase-4-2-relevance-retention` at `1e3c821`)

> [!NOTE]
> Sections 1–5 below preserve the Independent QA Verification Engineer's adversarial audit report **verbatim** as recorded prior to remediation. Section 6 records the verified post-audit remediation status of every Gate A defect (`C-01`, `M-01`, `M-03`–`M-07`, `m-01`–`m-10`) and explicitly lists the remaining open Gate B & Gate C items (`M-02`, `B1–B8`).

---

## 1. Executive Verdict (Initial Adversarial Audit)

### **Initial Audit Verdict: CONDITIONAL FAIL (HOLD MERGE / REMEDIATE 1 CRITICAL & 7 MAJOR FINDINGS BEFORE SIGN-OFF)**

The R&D candidate demonstrates **genuine, non-mocked, offline model execution** with authentic baseline isolation, zero biometric/facial-recognition code, zero RTSP credential leaks, verified original-footage SHA-256 provenance across all 16 indexed benchmark clips, and a large real-CCTV retrieval improvement in the standalone benchmark harness (`R@1: 0.40 -> 1.00`, `NegFAR: 1.000 -> 0.125` on 12 authorized clips).

However, direct adversarial inspection of source code, raw benchmark JSONs, SQLite databases, model checkpoints, Docker definitions, and visual audit images uncovered **1 Critical security defect**, **7 Major defects/discrepancies**, and **10 Minor discrepancies** that invalidated an unconditional **LEVEL 5** sign-off:

- **Critical Security Defect (`C-01`):** `ObservationStore.load_observations()` and `load_frames()` treated an empty authorized camera list (`camera_ids=[]`) as unconstrained (`if camera_ids:`), causing investigators with **zero** assigned cameras to bypass RBAC and retrieve observations/frames from **all** cameras.
- **Production Integration Disconnects (`M-01`, `M-02`):** `GPUResourceManager` was not wired into live search or indexing; `stage12_worker.py` does not index into `ObservationStore`; `api_router.py` runs YOLO + OpenCLIP + Qwen3-VL in-process inside the `backend` container while `deploy/docker-compose.yml` isolates the GPU and `../models` mount exclusively to `vision-worker` (and `Dockerfile.backend` lacks PyTorch/Transformers/Ultralytics); Alembic migration `0011` PostgreSQL tables are unused by runtime code.
- **Metric & Reporting Discrepancies (`M-05`, `M-06`):** `HARDWARE_CAPACITY_REPORT.md` conflated aggregate single-camera-equivalent speed (`1.915x`) with 2-stream sustainability even though raw `r13_capacity_planning.json` marks `2 streams @ 0.5 FPS` as **`sustainable_for_requested_streams: false`** (`33.41 s` wall > `32.0 s` per-camera window = `0.958x` realtime); R4 and R9 reported warm maxima (`893 ms`, `1,763 ms`) alongside all-query medians (`835 ms`, `1,418 ms`) while omitting raw JSON all-query P95s (`5,756 ms` in R4, `14,163 ms` in R9).
- **Broken Visual Audit Artifact (`M-07`) & Missing 4.25 GB Weight Digest (`M-04`):** `r6_distractor_instance_matching.png` showed `SIFT RANSAC inliers=0 | verified=False` with degenerate `(0,0)` corner lines on **both** the true pair and distractor pair (plus clipped headers); `MODEL_REGISTRY.json` omitted the SHA-256 digest of `Qwen3-VL-2B-Instruct/model.safetensors` (`4.255 GB`) due to a `2 GiB` cutoff in `scripts/download_models.py`.

### **Independent Readiness Classification Assessment**
- **Initially Claimed:** `LEVEL 5 (with Explicit Fine-Grained Real-Footage Scope Boundary)`
- **Independent Audit Classification:** **LEVEL 3 PASSED / LEVEL 4 CONDITIONAL (Research Harness Only; Integrated Application Blocked by C-01, M-01, M-02; Real-CCTV Level 5 Overstated)**
  - **Why Level 5 was overstated:** (1) Active RBAC camera-scope bypass (`C-01`); (2) fine-grained worker/GPU-manager/Docker wiring not end-to-end connected in the live app (`M-01`, `M-02`); (3) real-CCTV positive sample size is `N=5` and `G507_ABC_q09` was fixed *on* that same 5-query set without an independent post-fix held-out test split; (4) real-CCTV `NegFAR = 12.5%` (`1/8`, 95% CI `[0.0%, 37.5%]`) misses the Section 10 `<= 5%` gate; and (5) real CCTV contains `0` OCR observations, `0` sticker/marking tests, `0` reference-image tests, and `0` open-vocab detector evaluations (controlled synthetic E2E used oracle GT boxes `controlled_fixture_gt_boxes`).
  - **Levels 6 & 7:** Correctly assessed as **NOT ACHIEVED** (honestly gated on `B1–B8`).

---

## 2. Check-by-Check Audit Table (Initial Audit Ground Truth)

| # | Audit Scope | Initial Verdict | Exact Ground-Truth Evidence Observed on Disk |
| :---: | --- | :---: | --- |
| **1** | **Frozen Checkpoint & Baseline Isolation** | **PASS** | `main` = `d4260835a28626eff17cbcd678cb62cf5d1ff634` (`d426083`); `codex/phase-4-2-relevance-retention` = `1e3c8216a3c28d9cc255abd551cbbf295c4304fd` (`1e3c821`). Baseline working tree had **0** files modified on/after 2026-12-10. Candidate `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd` is an isolated git worktree on `rd/jarvistrace-fine-grained-retrieval`. |
| **2** | **Code Integrity, Anti-Mocking & Security** | **FAIL** *(1 Critical, 3 Major, 1 Minor)* | **Anti-mocking / Ethics / Credentials: PASS** — Zero mocked production search responses, zero hardcoded query/result lookups, zero facial recognition/biometrics, zero RTSP credential leaks, explicit non-probability disclaimers. **Security & Integration: FAIL** — `C-01` empty `camera_ids=[]` RBAC bypass; `M-01` `GPUResourceManager` not wired; `M-02` Docker/worker/PG gaps; `M-03` missing 403 audit log on `reference_image_search` & unauthenticated `/api/system/health`; `m-01` time filters ignored in `fine-grained` mode. |
| **3** | **Model Files & Checkpoint SHA-256 Integrity** | **PASS WITH FINDINGS** *(1 Major, 2 Minor)* | Exact file existence, size, and SHA-256 verified for `yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`, `rapidocr-ppocrv4-onnx` (3 ONNX), `lightglue-aliked` (2 `.pth`), `openclip-vit-b-32-laion2b`. Gated `dinov3-vits16` and `sam3` NOT bypassed. `openclip-vit-l-14` accurately marked `incomplete_no_weights`. **Findings:** `M-04` `Qwen3-VL-2B-Instruct/model.safetensors` (`4.255 GB`) omitted from `checkpoint_hashes`; `m-02` stale `.yoloe-11s-seg.pt.*.part`; `m-03` `grounding-dino-tiny/model.safetensors` exact-matches official LFS SHA-256 `1a2412ef...`. |
| **4** | **Benchmark Claims vs Raw JSON Cross-Check** | **FAIL** *(2 Major, 4 Minor)* | Core accuracy, VRAM, CER, IoU, and fault-injection (`9/9`) match raw JSONs. **Discrepancies:** `M-05` 2-stream `0.5 FPS` sustainability overstated; `M-06` warm maxima reported as P95 while omitting all-query P95s (`5,756 ms` / `14,163 ms`); `m-04` R3 controlled recall was class-agnostic; `m-05` R7 merged rows reported P50/P50 under P50/P95; `m-06` R4 `floor_0255` VRAM inherited. |
| **5** | **SQLite Provenance & Visual Audit Inspection** | **FAIL** *(1 Major, 2 Minor)* | **SQLite: PASS** — `real_cctv_hybrid.sqlite3` (`2,563` obs, `1,010` tiles, `249` tracks, `12/12` SHA-256 video matches, `2,563/2,563` valid crops, `0` invalid boxes); `controlled_hybrid.sqlite3` (`273` obs, `240` tiles, `22` tracks, `4/4` SHA-256 matches, `273/273` valid crops, `108` OCR rows). **`M-07` FAIL:** `r6_distractor_instance_matching.png` showed `0` inliers on both panels with `(0,0)` lines & clipped titles; `m-08` `r3` banner mentioned `handbag` outside top-8; `m-09` demo MP4 showed synthetic GT boxes without explicit synthetic banner. |
| **6** | **Deliverables Completeness (Section 21)** | **PASS** | **28 / 28** pre-audit Section 21 docs present (now **29 / 29** with this report), plus `requirements-rd-lock.txt`, `scripts/download_models.py`, `deploy/` packages, and `migrations/versions/0011_fine_grained_retrieval.py`. |
| **7** | **Honesty of Readiness Classification** | **OVERSTATED** | Blockers `B1–B8` & Level 6/7 refusals honest, but Level 5 was premature before closing `C-01`, `M-01`, `M-02`, real `NegFAR = 12.5%`, and untouched real fine-grained test set. |

---

## 3. Defects & Discrepancies Register (From Initial Audit)

- **`C-01` (Critical):** Empty `camera_ids=[]` RBAC bypass in `observation_store.py:263,310` & `AuditLogger` logging `["all_authorized"]` on `[]`.
- **`M-01` (Major):** `GPUResourceManager` not wired into `HybridCCTVRetrievalEngine`.
- **`M-02` (Major):** Live `stage12_worker.py` does not index into `ObservationStore`; Docker Compose `backend` vs `vision-worker` runtime split and unused Alembic `0011` PostgreSQL tables.
- **`M-03` (Major):** Missing `denied_camera_scope` audit log in `/api/search/reference-image`; unauthenticated `/api/system/health` exposed internal GPU/disk/index telemetry.
- **`M-04` (Major):** `Qwen3-VL-2B-Instruct/model.safetensors` (`4.255 GB`) omitted from `MODEL_REGISTRY.json` `checkpoint_hashes` due to `2 GiB` cutoff.
- **`M-05` (Major):** `HARDWARE_CAPACITY_REPORT.md` misrepresented `2 streams @ 0.5 FPS` (`0.958x` per-workload realtime, `sustainable_for_requested_streams: false`).
- **`M-06` (Major):** R4 & R9 reports presented warm maxima as P95 and omitted raw JSON all-query P95 latencies (`5,756 ms` / `14,163 ms`).
- **`M-07` (Major):** `r6_distractor_instance_matching.png` rendered `0` SIFT inliers with degenerate `(0,0)` lines & clipped banners.
- **`m-01`–`m-10` (Minor):** Time filters missing in `FineGrainedSearchRequest`; stale `.part` file in `models/`; `grounding-dino-tiny` exact SHA-256 note; R3 class-agnostic label; R7 P50/P95 merged-row fix; R4 VRAM footnote; capacity docstring; `r3` visual banner; demo MP4 synthetic disclosure; uncommitted worktree & `MASTER_EXECUTION_PLAN.md` script filename.

---

## 4. Raw JSON vs Report Cross-Check Summary

Every numeric claim across `r3_detectors.json`, `r4_retrieval.json`, `r5_attributes_ocr.json`, `r6_instance_matching.json`, `r7_tracking_seg.json`, `r8_r9_hybrid_e2e.json`, `r9_real_cctv_postfix.json`, `r10_optimization.json`, `r13_fault_injection.json`, and `r13_capacity_planning.json` was checked directly against raw JSON values. Core retrieval, attribute, OCR, instance-matching, tracking, FP16/LRU optimization, and `9/9` fault-injection counts matched raw disk evidence; the three reporting discrepancies (`M-05`, `M-06`, `m-04`/`m-05`/`m-06`) were flagged and corrected in Section 6.

---

## 5. Mandatory Sign-Off Gates

- **Gate A (Required for Clean Level 4 Integrated Candidate):** Close `C-01`, `M-01`, `M-03`, `M-04`, `M-05`, `M-06`, `M-07`, and `m-01`–`m-10` with automated regression verification.
- **Gate B (Required for Unconditional Level 5):** Close `M-02` (live worker ingestion + Docker/PG runtime alignment), implement temporal co-motion action gating for `NegFAR <= 5%` on an untouched held-out real test split, and execute physical fine-grained CCTV recording (`B1`).
- **Gate C (Required for Level 6 & Level 7):** Complete `B2`, `B4` (7-day live soak), `B5` (live Docker + PG migration drill), `B6` (Ultralytics AGPL-3.0 commercial license decision), `B7` (org/IP/NDPA sign-off), and `B8` (UI visual approval).

---

## 6. Post-Audit Gate A Remediation & Re-Verification Log

Following receipt of the Independent QA Audit above, every **Gate A** defect was remediated and re-verified directly on disk prior to committing the final R&D milestone checkpoint:

| Finding ID | Status | Exact Remediation Applied & Direct Verification Evidence |
| :---: | :---: | --- |
| **`C-01` (Critical)** | **FIXED & VERIFIED** | Updated `ObservationStore.load_observations()`, `load_frames()`, and `load_track_histories()` to return `[]`/`{}` immediately when `camera_ids == []` or `video_ids == []` (and converted `_connect()` to a closing context manager fixing Windows SQLite handle leaks). Updated `api_router.py:_resolve_scope()` to raise `403` when `allowed == []` and fixed `AuditLogger.record()` to log `camera_scope: []` verbatim. Verified by 2 new regression tests (`test_observation_store_empty_camera_scope_blocks_all_rows` and `test_zero_camera_investigator_denied_and_reference_denial_audited`). |
| **`M-01` (Major)** | **FIXED & VERIFIED** | Wired `GPUResourceManager` (`get_gpu_manager()`) into `HybridCCTVRetrievalEngine` via `_acquire_adapter(...)` for `detector`, `embedder`, `appearance_encoder`, and `reranker` with explicit `unload_fn` callbacks. |
| **`M-03` (Major)** | **FIXED & VERIFIED** | Added `denied_camera_scope` audit logging on `403` in `/api/search/reference-image`; restricted `/api/system/health` detailed GPU/disk/index telemetry exclusively to authenticated `administrator` sessions (unauthenticated callers receive minimal `{"status": "ok", "timestamp_utc": ...}`). Verified via automated API tests. |
| **`M-04` (Major)** | **FIXED & VERIFIED** | Removed the `2 GiB` SHA-256 skip cutoff in `scripts/download_models.py` and regenerated `docs/rd/MODEL_REGISTRY.json`; `qwen3-vl-2b-instruct` now contains the verified SHA-256 digest for the full `4,255,140,312`-byte `model.safetensors` checkpoint. |
| **`M-05` (Major)** | **FIXED & VERIFIED** | Updated `docs/rd/HARDWARE_CAPACITY_REPORT.md` to display per-workload realtime ratios (`1.997x` for 1 cam, `0.958x` for 2 cams, `0.490x` for 4 cams at `0.5 FPS`) and explicitly mark `2 streams @ 0.5 FPS` as **`NO (backlog grows)`** matching `r13_capacity_planning.json`. |
| **`M-06` (Major)** | **FIXED & VERIFIED** | Updated `docs/rd/MODEL_BENCHMARK_RESULTS.md` and `FINAL_READINESS_ASSESSMENT.md` to report **both** all-query P50/P95 (`835 / 5,756 ms` in R4; `1,418 / 14,163 ms` in R9 post-fix) and true warm-only P50/P95 (`833 / 873 ms` in R4; `1,413 / 1,725 ms` in R9 post-fix). |
| **`M-07` (Major)** | **FIXED & VERIFIED** | Regenerated `r6_distractor_instance_matching.png` on paired red textbooks (`Intro to Algorithms` vs `Operating Systems`) drawing only verified RANSAC homography inliers on a 960 px unclipped canvas — visually verified `55` green inliers (`verified=True`) vs `8` sparse red lines (`verified=False`) with zero `(0,0)` artifacts. |
| **`m-01`–`m-10` (Minor)** | **FIXED & VERIFIED** | Added `start_seconds`/`end_seconds` filtering to `ObservationStore` & `FineGrainedSearchRequest`; deleted stale `models/.yoloe-11s-seg.pt.*.part`; replaced `Dockerfile.ocr-worker` sleep stub with `rq worker jarvistrace-ocr`; corrected `grounding-dino-tiny` cache diagnosis, R3 class-agnostic label, R7 merged-row P95s, R4 VRAM footnote, capacity docstring, `r3` visual banner, synthetic demo MP4 banner, `MASTER_EXECUTION_PLAN.md` script name, and aligned `FINAL_READINESS_ASSESSMENT.md` honestly to **LEVEL 4 Achieved / LEVEL 5 Partial**. |
| **`M-02` (Major — Gate B)** | **OPEN (DOCUMENTED HONESTLY)** | Live `stage12_worker.py` fine-grained ingestion hook, Docker `backend -> vision-worker` Redis/RQ RPC bridge, and runtime PostgreSQL `0011` persistence remain explicitly tracked as **Gate B** prerequisites before unconditional Level 5 / Level 6 sign-off. |

---

## 7. Gate D.1 Independent QA Verification & Remediation Closure (2026-12-13)

- **Audit Target:** Gate D.1 Retrieval Recovery & Evidence Association inside `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd` (`rd/jarvistrace-fine-grained-retrieval`, parent `50256fe`).
- **Auditor:** Independent Read-Only QA Verification Subagent (direct inspection of source code, raw benchmark JSONs, stdlib audits, visual panels, Gate D immutability, and frozen production repo `1e3c821` — zero files edited by auditor).
- **Initial Gate D.1 Audit Verdict:** **`PASS_WITH_FINDINGS`** *(0 Critical · 5 Major · 7 Minor)*.
  - **Passed Outright on First Inspection:** Zero ground-truth leakage into retrieval/ranking/verification; genuine offline execution of `OmDet-Turbo`, `Grounding DINO Tiny`, `SAM 2.1 Tiny`, `PP-OCRv6 Small`, `OpenCLIP ViT-B/32`, `SigLIP 2 Base 384`, `RAFT Small`, and `Qwen3-VL-2B-Instruct`; intact Gate D immutability (`outputs/GateD/audit.json` exact match, newest Gate D mtime 30 min prior to Gate D.1); intact `outputs/GateD/JarvisTrace-Gate-D-Review.zip` and `outputs/B6/Gate-B-Review-4.zip`; zero production diffs (`frontend/`, `src/stage12.py`, `deploy/`, `migrations/`); untouched frozen baseline `1e3c821`; strict Level 4 classification (no Level 5 claim, no fabricated physical footage).

### Gate D.1 Findings & Verified Closure Register

| Finding ID | Initial Audit Finding | Verified Remediation & Post-Fix Re-Verification Evidence |
| :---: | --- | --- |
| **`M-01` (Major)** | `tools/gate_d1_audit.py` trusted saved `attribute`/`relation`/`action` flags because `benchmark_d1.json` omitted `spatial_provenance`, `temporal_provenance`, `verified_ocr`, and `vlm_tight`. | **CLOSED & VERIFIED:** Persisted full provenance (`spatial_provenance`, `temporal_provenance`, `verified_ocr`, `visual_confirmation`, `vlm_tight`, `vlm_illus`) in `assess_candidate()`, and upgraded `tools/gate_d1_audit.py` (stdlib-only) to independently recompute OCR against `features_d1.json`, dual-view VLM confirmation, GT spatial anchor localization via `CATEGORY_ALIASES`, persisted temporal events in `tracks_and_events.json`, duplicate-observation absence, and reverse-order replay. Re-ran `python -I tools/gate_d1_audit.py`: **`dev` `PASS` (`119` obs, `208` cands, `8` arms, `0` violations)**; **`gen` `PASS` (`91` obs, `100` cands, `8` arms, `0` violations)**. |
| **`M-02` (Major)** | `q_vlm_calls` undercounted ~33% (fixed `+2` while `score_obs_views()` ran 3 calls and illustration check added `0`); spatial/temporal branches wasted a 3rd `tight` call. | **CLOSED & VERIFIED:** Replaced manual increments with exact per-query logical call counting inside `score_vlm()`, switched spatial/temporal branches to `score_mask_pair()` (`comp_mask` + `soft_mask` only), and made Branch 3 `tight` evaluation lazy (only when `comp_mask > 0.50` and `soft_mask <= 0.50`). Re-synced exact VLM call totals (`301` on `dev` / `182` on `gen` for `d1/384/adaptive_d1`) and derived uncached latencies in `GATE_D1_RESULTS.md`. |
| **`M-03` (Major)** | Spatial `gq09` returned duplicate `[obs#47, obs#47]` from two overlapping chair boxes; asymmetric early break on `adaptive_d1` vs `adaptive_d1_single_obs` created a false `3 -> 2` multi-obs attribution. | **CLOSED & VERIFIED:** Deduplicated confirmed spatial hits by `subject_track` and `obs_id` (enforced by `gate_d1_audit.py`), eliminating all duplicate returns (`gen` `RetJ/Inc = 11 / 0` across both adaptive arms). Aligned early-break condition identically across `adaptive_d1` and `adaptive_d1_single_obs` (`Incomplete = 2` on both on `dev`, `0` on both on `gen`), and updated multi-obs commentary accurately in `GATE_D1_RESULTS.md`. |
| **`M-04` (Major)** | Color-specific `yellow_top_ratio >= 0.05` bypass at L1023; undocumented spatial/temporal/color thresholds; orphan reverse-replay comment with no implementation. | **CLOSED & VERIFIED:** Replaced yellow-only rule with general color-resolvable non-marking eligibility (`can_resolve_color` + `primary_colors` + no tiny markings/OCR) — after removal, `SigLIP 2 Base 384` strictly beats `OpenCLIP` on `dev` (`17/19` via high-res `obs#1+#5` vs `16/19`). Documented all verification thresholds explicitly in `EVIDENCE_ASSOCIATION_ARCHITECTURE.md`. Implemented real deterministic reverse-order VLM replay on 24 real pairs per split: **`24/24` exact matches (`max_abs_diff = 0.0`) on both `dev` and `gen`**. |
| **`M-05` (Major)** | Overstated `cq07` IoU (`0.70 -> 0.94` vs actual `0.6967 -> 0.8864`), misstated `cq09 obs#38` `lower_white_ratio` (`0.000` vs `0.0225`), broken `--split`/`--stage` CLI example, and unpersisted score citations. | **CLOSED & VERIFIED:** Corrected `cq07` IoU (`0.70 -> 0.89`), `obs#38` `lower_white_ratio` (`0.0225`, rejected by `illus_vlm = 0.0000`), CLI flags (`--split dev --stage all`), removed unpersisted reranker citation in `GATE_D1_FAILURE_MATRIX.md`, and cited persisted `obs#18` scores (`vlm_comp_mask = 0.88080`, `vlm_tight = 0.98409`) directly from `benchmark_d1.json`. |
| **`m-01`–`m-07` (Minor)** | Missing temporal detachment downgrade & no-SAM-mask rejection (`m-01`); hardcoded green `"PASS"` visual footers (`m-02`); stale architecture doc line links (`m-03`); `cq07`/`cq15` table row alignment (`m-04`); QA report link & ZIP pending (`m-05`); dynamic frame dims & comment nits (`m-06`); note that 15 G507 probes cover stationary/discontinuity controls only (`m-07`). | **CLOSED & VERIFIED:** Implemented detachment downgrade (`detached_coincidental_overlap`) and no-SAM-mask rejection (`rejected_no_sam_mask`) in `evidence_association.py` with 2 new unit tests (`9/9` passed in `test_gate_d1.py`); fixed visual footer logic and re-rendered PNGs; updated all line links, `cq07`/`cq15` matrix rows, dynamic frame sizes, `# 12 positive` comment, and G507 scope note; appended this Section 7 QA record and packaged verified `outputs/GateD1/JarvisTrace-Gate-D1-Review.zip`. |

- **Final Post-Remediation Regression Verification:** Disposable PostgreSQL 17 (`pgvector 0.8.7`) + RBAC security + retrieval + Gate B/C/D/D.1 test suite executed cleanly with **`114 passed, 10 subtests passed, 0 skipped, 0 failed in 31.44 s`** (`outputs/GateD1/postgres.log`, container removed afterward).
- **Post-Remediation Gate D.1 Verdict:** **`PASS (Level 4 Research Recovery Verified; Level 5 Explicitly Deferred Pending Physical CCTV Capture `B1`)`**.

---

## 8. Gate D.2 Independent QA Verification & Remediation Closure (2026-12-13)

- **Audit Target:** Gate D.2 Application Integration & Physical Validation Readiness inside `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd` (`rd/jarvistrace-fine-grained-retrieval`, parent `b1eab20`).
- **Auditor:** Independent Read-Only QA Verification Subagent (`Gate D.2 Independent QA Auditor`, zero repository or output edits performed by auditor).
- **Initial Gate D.2 Audit Verdict:** **`FAIL`** *(0 Blocking · 4 Major · 5 Minor)*.
  - **Passed Outright on First Inspection:** Reusable application services (`0` `tools.*` imports in `src/fine_grained/`); `local_files_only=True` on all 5 HF adapters; RAFT SHA-256 pinned; fail-closed C-01 RBAC across store/service/API/worker; `_public_result()` path sanitization; `0` lines diff on `frontend/`; intact immutable Gate B, Gate D, and Gate D.1 ZIP archives (`zipfile.testzip() == None`); zero lingering Docker containers; `docker compose config --quiet` exit `0`; live `python -m tools.gate_d2_physical_freeze` verified (`14/14` checks, exact SHA-256 match); pixel-identical `1280x720` Native & Docker hit PNGs (`pts_err_s=0.0`); exact `dev` (`17/19` Joint@1, `6/6` NegRej, `0` WB, `0` Inc) & `gen` (`11/12` Joint@1, `6/6` NegRej, `0` WB, `0` Inc) accuracy parity; strict Level 4 honesty.

### Gate D.2 Findings & Verified Closure Register

| Finding ID | Initial Audit Finding | Verified Remediation & Post-Fix Re-Verification Evidence |
| :---: | --- | --- |
| **`QA-01` (Major)** | `d2_search_service.py` spatial search read `ev_s.get("association")` (nonexistent sub-dict), while `d2_indexing_service.py` persisted components at top level and omitted `duplicate_fragments`. | **CLOSED & VERIFIED:** Persisted `"duplicate_fragments": rec["duplicate_fragments"]` in `d2_indexing_service.py` `evidence_payload`; fixed `d2_search_service.py` to read `interior_components`, `attached_top_components`, and `duplicate_fragments` directly at top level. Covered by new regression test `test_qa01_spatial_search_excludes_duplicate_fragments_at_top_level`. |
| **`QA-02` (Major)** | Startup prewarm registered `d2:embedder:...` (`700 MiB`) while runtime registered `d2:siglip2:...` (`850 MiB`), double-counting SigLIP 2 (`5,850 > 5,800 MiB`) and causing SigLIP eviction on Qwen3-VL load. | **CLOSED & VERIFIED:** Routed `GateD2RuntimeEngine._acquire_adapter("embedder", ...)` to canonical `self.models.embedder()` (`850 MiB` single slot; `850 + 4,300 = 5,150 <= 5,800 MiB`, zero eviction). Covered by `test_qa02_prewarm_and_runtime_embedder_share_single_gpu_slot_no_eviction` (`eviction_count == 0`). |
| **`QA-03` (Major)** | `GATE_D2_RUNTIME_BENCHMARKS.md` misstated `gen` OCR time (`48.953 s` vs raw `50.774 s`) and `dev` stride (`1.0 s` vs `4.0 s`). | **CLOSED & VERIFIED:** Corrected to exact raw `50.774 s` and `4.0 s stride` (`3` frames per `12.0 s` clip) matching `outputs/GateD2/runtime_benchmarks.json` and `tools/gate_d2_runtime_benchmark.py`. |
| **`QA-04` (Major)** | `OfflinePPOCRv6Adapter.load()` trusted mutable receipt JSON hashes without pinning the 4 expected SHA-256 digests or verifying receipt revisions, and silently fell back to PP-OCRv4 if missing. | **CLOSED & VERIFIED:** Pinned `PPOCRV6_EXPECTED_SHA256` (all 4 files) and receipt revision checks (`PPOCRV6_DET_REV` / `PPOCRV6_REC_REV`) in `d2_models.py`, and changed missing assets to fail closed (`FileNotFoundError`) unless `allow_fallback=True`. Covered by `test_qa04_ppocrv6_fails_closed_when_pinned_assets_missing`. |
| **`QA-05`–`QA-09` (Minor)** | Pre-existing Dec 2–8 working-tree entries in frozen prod repo `1e3c821` (`QA-05`); `adaptive_d1` equivalent alias note (`QA-06`); `gen` warm-only P50/P95 & Docker post-restart provenance footnote (`QA-07`); `worker_integration.py:208` SQLite fallback & pgvector HNSW scaling note (`QA-08`); commit before packaging `JarvisTrace-Gate-D2-Review.zip` (`QA-09`). | **CLOSED & VERIFIED:** Clarified `1e3c821` status in integration/handover reports (`QA-05`); documented `adaptive_d1` alias repeatability and exact warm-only `gen` P50 (`1,453.73 ms`) / P95 (`7,204.01 ms`) & Docker post-restart footnote in `GATE_D2_RUNTIME_BENCHMARKS.md` (`QA-06`, `QA-07`); switched `worker_integration.py:208` to `build_active_engine()` and noted HNSW ANN scaling in `FINE_GRAINED_RETRIEVAL_ARCHITECTURE.md` (`QA-08`); Gate D.2 committed prior to `tools.gate_d2_package` (`QA-09`). |

- **Final Post-Remediation Regression Verification:** Disposable PostgreSQL 17 (`pgvector 0.8.7`) + live MediaMTX 14-module suite executed cleanly with **`140 passed, 0 skipped, 0 failed, 23 subtests passed in 80.54 s`** (`outputs/GateD2/postgres_regression.log`, container cleanly removed).
- **Post-Remediation Gate D.2 Verdict:** **`PASS (Level 4 Verified Deployable Application Candidate on Native Windows & Docker Compose; Physical Evaluation Policy Frozen; Level 5 Explicitly Deferred Pending Physical CCTV Capture `B1`)`**.
