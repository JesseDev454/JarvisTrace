# Gate B recovery — 12 December 2026

> [Latest Gate B handover](GATE_B_B9.md) supersedes earlier transfer and deployment status. Eight pinned offline CPU inference checks and the bounded Docker replay passed. Candidate quality and physical validation remain open.

> **12 December 2026 · follow-up** [Review checkpoint and reproduction](GATE_B_REVIEW.md) supersedes earlier status below. Native search with Compose PostgreSQL and Linux recorder transport verified separately. Full GPU Compose, controlled reranking and physical validation remain open. No Level 5 or production promotion.

> **12 December 2026 · current status** Continue from engineering checkpoint 8a109f0. Recovery 384b82d is intentionally unverified. The final isolated run 418e578a11 includes lease recovery, 25 frame vectors, 41 observation vectors and revocation. See the handover for outstanding gates. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Recovery commit 384b82d preserves Gemini's 23 files at d84c020. Reverse-checked patch in outputs/gateB/recovery.patch. No downloader belonging to Task 863 survived in the process inventory. No changes in other worktrees. Do not use the stub demo for acceptance. Native run 2ef11795d5 used the actual MediaMTX hook, isolated pgvector, stage12, vision worker and protected playback. Legacy optional YOLO11n path missing during this run. See outputs/gateB/live2.log. Level 5 remains open. Original ledger follows.

# JARVIS Trace R&D — Agent Handover & Interruption Recovery Ledger (Section 22)

**Last Updated:** 2026-12-11 UTC
**Current Status:** Milestones **R0 through R14 Completed**, **Independent QA Verification (`Section 19`) Completed**, and **Gate A Remediation Verified** inside isolated worktree (`rd/jarvistrace-fine-grained-retrieval`).
**Readiness Classification:** **LEVEL 4 ACHIEVED (Controlled Integrated Candidate, Gate A Remediated) / LEVEL 5 PARTIAL (Research Harness Validated on Existing Authorized CCTV; Full Level 5 Held Pending M-02 Live Worker Wiring, Temporal Action Gating, and B1 Physical Fine-Grained Recording)** — see [`FINAL_READINESS_ASSESSMENT.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/FINAL_READINESS_ASSESSMENT.md) and [`INDEPENDENT_VERIFICATION_REPORT.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/INDEPENDENT_VERIFICATION_REPORT.md).

## 1. Repository & Isolated Branch State

- **Production / Baseline Repository (UNMODIFIED, FROZEN):** `C:\Users\hp\Documents\group8-visual-asset-retrieval`
  - Frozen `main` (`d426083`), `codex/phase-4-2-relevance-retention` (`1e3c821`), `codex/open-object-search`, `codex/phase-6-5-1-foundation` untouched.
- **Isolated R&D Worktree:** `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd`
- **Active Branch:** `rd/jarvistrace-fine-grained-retrieval` (branched from Stage 8.4.4 `c7de49432bc58e7be47019c0f9f117f21165c63a`).
- **Rollback Procedure:** `git -C C:\Users\hp\Documents\group8-visual-asset-retrieval worktree remove C:\Users\hp\Documents\ChatGPT\jarvistrace-rd` (zero impact on baseline repo or DBs).

## 2. Active Environments & Dependency Lockfile

- **Primary R&D Vision Environment:** `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\.venv-vision\Scripts\python.exe` (Python `3.13.17`, inherits baseline CUDA `PyTorch 2.14.0+cu130` read-only via `_baseline_shared.pth`).
- **Pinned Lockfile:** [`requirements-rd-lock.txt`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/requirements-rd-lock.txt) (reproducible via [`scripts/freeze_rd_env.ps1`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/scripts/freeze_rd_env.ps1)).
- **Key Installed R&D Packages:** `sahi==0.14.2`, `qwen-vl-utils==0.0.14`, `rapidfuzz==3.14.7`, `rapidocr-onnxruntime==1.4.4`, `lightglue==0.0` (`5a650c44`), `kornia==0.9.2`, `redis==8.2.0`, `rq==3.1.0`, `einops==0.8.2`, `shapely==2.2.0`.
- **Offline Invocation Pattern (PowerShell 5.1):**
  ```powershell
  Set-Location 'C:\Users\hp\Documents\ChatGPT\jarvistrace-rd'
  $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:YOLO_AUTOINSTALL='false'
  & '.\.venv-vision\Scripts\python.exe' -m pytest tests --import-mode=importlib -q -rs
  ```

## 3. Completed Milestones (R0–R14)

- **R0 — Recovery & Baseline Audit:** Verified RTX 4060 8 GB, CUDA 13.0, frozen checkpoints, baseline tests, created isolated worktree & R0 docs (`commit 2e33f3f`).
- **R1 — Model Acquisition & Integrity:** Built [`scripts/download_models.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/scripts/download_models.py) with pinned revisions, `>1 MB` weight validation, SHA-256 hashing (`24` models in `MODEL_REGISTRY.json`); rejected corrupt prior `grounding-dino-tiny` cache via SHA-256 mismatch; documented AGPL-3.0 vs Apache-2.0/MIT licenses.
- **R2 — Unified Evaluation Lab:** Implemented `src/eval_lab/` (`interfaces.py`, `metrics.py`, `quality.py`, 4 adapter modules) + 4-clip/25-query/7-reference controlled fine-grained fixture (`datasets_rd/controlled_fine_grained/`).
- **R3–R7 — Component Benchmarks:** Completed and persisted `r3_detectors.json`, `r4_retrieval.json`, `r5_attributes_ocr.json`, `r6_instance_matching.json`, and high-res real-CCTV `r7_tracking_seg.json`.
- **R8–R9 — Hybrid Engine & Real CCTV Evaluation + Iteration:** Built `src/fine_grained/` (`gpu_manager.py`, `query_parser.py`, `spatial_temporal.py`, `observation_store.py`, `hybrid_engine.py`, `ocr_worker.py`, `api_router.py`); ran E2E `r8_r9_hybrid_e2e.json`, diagnosed carrier-clothing color leak (`G507_ABC_q09`), fixed `query_parser.py`, and verified `r9_real_cctv_postfix.json` (`R@1=1.00, R@5=1.00, MRR=1.00, NegFAR=0.125`).
- **R10 — Optimization:** Validated `YOLO11s` FP16 (`1.141x` faster, `-42.8%` VRAM, `0.9928` IoU parity), rejected `OpenCLIP` FP16 autocast (`0.352x` regression), verified `GPUResourceManager` 4-eviction lifecycle under `4,672 MiB` reserved (`r10_optimization.json`).
- **R11 — Application Integration:** Mounted fine-grained RBAC/rate-limited/audit-logged API in `src/stage12.py` (with zero-camera fail-closed guard `C-01`, admin-gated `/api/system/health` `M-03`, `GPUResourceManager` wiring `M-01`, and time-window filters `m-01`), added Alembic head `0011_fine_grained_retrieval`, updated React UI (`frontend/src/App.tsx`, `types.ts`), passed **`250/250`** backend `pytest tests/` (`31` Postgres/live opt-ins skipped, `81` subtests passed) + **`64/64`** Playwright Chromium/Firefox + axe-core E2E tests.
- **R12 — Commercial Deployment Packages:** Created Deployment A (`deploy/windows/`), Deployment B (`deploy/docker-compose.yml`, Dockerfiles incl. RQ `Dockerfile.ocr-worker`, `Caddyfile`, `.env.example`), Deployment C (`deploy/linux/`), and `tools/camera_compatibility_probe.py`; validated PowerShell, Bash, YAML, and Alembic DAG syntax.
- **R13 — Fault Injection, Capacity, Visual Audit & Independent QA:** Passed **`9/9`** fault-injection suite (`r13_fault_injection.json`), completed 9-profile multi-stream capacity planning (`r13_capacity_planning.json`), generated & visually verified annotated comparisons + labeled synthetic demo MP4 (`outputs/rd_benchmarks/visual_audit/`), and completed independent adversarial QA audit (`INDEPENDENT_VERIFICATION_REPORT.md`) + Gate A remediation.
- **R14 — Complete Documentation & Readiness Package:** All **29/29** Section 21 documents under `docs/rd/` maintained and cross-checked against machine-readable JSON outputs (including full 4.255 GB `Qwen3-VL-2B-Instruct/model.safetensors` SHA-256 `7de1838c87a5349b...`).

## 4. Machine-Readable Benchmark Artifacts (`outputs/rd_benchmarks/`)

- `r3_detectors.json` | `r4_retrieval.json` | `r5_attributes_ocr.json` | `r6_instance_matching.json` | `r7_tracking_seg.json`
- `r8_r9_hybrid_e2e.json` | `r9_real_cctv_postfix.json` | `r10_optimization.json` | `r13_fault_injection.json` | `r13_capacity_planning.json`
- Visual Audit: `visual_audit/r3_detector_comparison_jt_v03.png`, `visual_audit/r6_distractor_instance_matching.png`, `visual_audit/jarvistrace_fine_grained_demo.mp4`

## 5. Known Blockers & Outstanding Approvals

See [`REMAINING_BLOCKERS.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/REMAINING_BLOCKERS.md) (`B1`–`B8`):
- **B1:** Physical human-recorded fine-grained CCTV footage (stickers, textbook titles, `SEN 403`).
- **B2:** Broadband download of multi-GB pinned candidates (`SigLIP2`, `Grounding DINO`, `OmDet-Turbo`, `DINOv2`, `SAM 2.1`, `onnx` exporter).
- **B3:** Gated HF checkpoints (`DINOv3`, `SAM 3`) requiring human license acceptance.
- **B4:** 7-day (168 h) continuous live soak test.
- **B5:** Start Docker Desktop / Ubuntu host to execute live `docker compose up` + PostgreSQL `alembic upgrade head`.
- **B6:** Ultralytics AGPL-3.0 commercial license decision before closed-source sale.
- **B7–B8:** Organizational/IP/NDPA DPO sign-off & frontend UI visual approval gate before production merge.

## 6. Next Recommended Action for Resuming Agent / Team

1. Review [`INDEPENDENT_VERIFICATION_REPORT.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/INDEPENDENT_VERIFICATION_REPORT.md) and [`FINAL_READINESS_ASSESSMENT.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/FINAL_READINESS_ASSESSMENT.md).
2. Run `python scripts/download_models.py` on a broadband connection to pull the remaining pinned open-vocab & SigLIP2 checkpoints and re-benchmark via `tools/rd_bench_*.py`.
3. Execute [`CCTV_RECORDING_PROTOCOL.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/CCTV_RECORDING_PROTOCOL.md) with the project team to unlock Level 5->7 real fine-grained validation.
