# JARVIS Trace — Physical-Validation Preflight Report (Post-Gate D.2)

- **Preserved Gate D.2 Checkpoint:** `360d5d4` (`360d5d4c9adbc400c9706f4a632dda6d025c31ad`) on `rd/jarvistrace-fine-grained-retrieval`
- **Runtime Code / Model / Threshold Drift vs `360d5d4`:** **`0` lines changed** across `src/`, `migrations/`, `deploy/`, and `frontend/` (`git diff 360d5d4 -- src/ migrations/ deploy/ frontend/` = empty). Zero new models downloaded; zero accuracy or threshold tuning performed.
- **Readiness Classification:** **LEVEL 4 — Physical-Validation Preflight Complete & Frozen (`gate-d2-physical-freeze-v2`); Stopped Cleanly at the Physical Recording Checkpoint (`B1`). Level 5 is NOT claimed.**

---

## 1. Sealed Physical Evaluation Scorer Wired to `GateD2RuntimeEngine`

Audited [`tools/gate_d_physical.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/tools/gate_d_physical.py): prior to preflight, it contained only the 44-line pure scoring function `evaluate(clip, annotations, predictions, spec)` with no bridge invoking the Gate D.2 application engine.

Added (without altering `evaluate()` semantics or breaking Gate D tests):
- `map_d2_hit_to_physical_prediction()`: converts **strictly confirmed** Gate D.2 results (`res["confirmed_results"]` — never `review_mode_candidates`) into the exact `evaluate()` prediction schema without fabricating unconfirmed attributes or actions.
- `evaluate_sealed_bundle_with_gate_d2()` & CLI (`python -m tools.gate_d_physical <bundle_root> --out <report.json>`):
  1. Enforces `verify_freeze()` before opening any sealed clip or query.
  2. Verifies `object-seal.json`, every annotation sheet SHA-256, and every original MP4 SHA-256 on disk.
  3. Instantiates and runs the actual **`GateD2RuntimeEngine`** (`build_gate_d2_engine`), indexing every clip at the frozen `2.0 s` stride (`max_frames=120`, `enable_tiles=True`, `enable_ocr=True`, `enable_raft=True`) and running every query uncached (`bypass_cache=True`, `use_reranker=True`, `verification_strategy="hybrid_staged"`).
  4. Scores confirmed hits through `evaluate()`, stratifies results by lighting (`standard`, `dim`, `backlit`) and query tier (`category` vs `fine_grained`), reports `unresolved` (`uncertain`/`unreadable`/`obscured`) separately, and evaluates all frozen Level 5 acceptance criteria.
- Verified end-to-end via [`test_sealed_physical_scorer_invokes_actual_gate_d2_runtime_engine`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/tests/test_gate_d2_preflight.py) (`engine_class == "GateD2RuntimeEngine"`, `freeze_verification.status == "FROZEN_VERIFIED"`).

---

## 2. Strengthened Physical Freeze Lock (`gate-d2-physical-freeze-v2`)

Upgraded [`docs/rd/PHYSICAL_EVALUATION_FREEZE.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/PHYSICAL_EVALUATION_FREEZE.json) and [`tools/gate_d2_physical_freeze.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/tools/gate_d2_physical_freeze.py) from `14` shallow pin checks to **`76` live fail-closed checks** ([`outputs/GateD2_Preflight/freeze_check_v2.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2_Preflight/freeze_check_v2.json)):
- **Model Revisions & Auxiliary Disk Digests:** `OmDet-Turbo`, `Grounding DINO Tiny`, `SAM 2.1 Tiny`, `SigLIP 2 Base 384`, `Qwen3-VL-2B-Instruct`, exact `D2_PRIMARY_PROMPTS` (16) and `D2_UNFAMILIAR_PROMPTS` (7), all 4 `PP-OCRv6 Small ONNX` SHA-256 digests + revisions + fail-closed default, and `RAFT Small` (`raft.pth`) SHA-256 verified both in code and on disk.
- **Live Runtime Threshold Boundary Probes:** Directly probes `is_observation_eligible()`, `evaluate_dual_view_confirmation()`, `evaluate_grounded_spatial_relation()`, `select_adaptive_diverse_shortlist()`, `GateD2SearchService.__init__()`, and `localize()` at exact boundary values (`±0.01`) to verify zero drift.
- **Sampling & Runtime Defaults:** Live signature verification of `sample_every_seconds=2.0`, `max_frames=120`, `detector_mode="dual"`, `enable_representative_ocr=True`, `enable_raft=True`, `vram_budget_mb=5800.0`, and `alembic_schema_head="0013_d2_siglip768_assoc"`.
- **Acceptance Criteria & Tapo C200 Protocol Rules:** All Level 5 targets (`0.95` category R@5, `0.85` fine-grained R@5, `<= 0.05` NegFAR, `<= 0.02` wrong-box, `<= 5.0 s` P95, `<= 0.50 s` PTS error), `21` takes / `6` sessions, Tapo `ALLOWED_FRAME_RATES = (15, 20, 24, 25, 30)`, `19` annotation fields, and `scorer_entrypoint`.
- **Exact Code SHA-256 Hashes:** Verifies exact SHA-256 digests of **all `16` frozen runtime & scorer source files** (`src/fine_grained/d2_*.py`, `evidence_association.py`, `query_parser.py`, `gpu_manager.py`, `pg_store.py`, `observation_store.py`, `worker_integration.py`, `vision_rpc.py`, `quality.py`, `0013` migration, and `tools/gate_d_physical.py`, `gate_d_intake.py`, `gate_d_joint.py`, `gate_b_seal.py`).
- **Tamper Resistance Verified:** `test_freeze_v2_passes_live_and_fails_closed_on_tamper` confirmed mutations in any threshold, model revision, sampling stride, acceptance target, or code hash immediately raise `ValueError`.
- **Live Verification Receipt:** `status = "FROZEN_VERIFIED"`, `checks_passed = 76`, `code_files_verified = 16`, `freeze_sha256 = "500e2e96e2827f05d1292d272e75f855b5d97ce36c674d20098b2b23f60955d1"`.

---

## 3. TP-Link Tapo C200 Hardware Audit & Protocol Alignment

Verified official TP-Link Tapo C200 (`v1`–`v5`) specifications and resolved **5 concrete pre-collection incompatibilities**:
1. **Frame Rate:** Tapo C200 `stream1` defaults to **`15 fps`** (`v1` locked at `15 fps`; `v2–v5` `15–30 fps`). Updated `tools/gate_b_seal.py`, `tools/gate_d_intake.py`, and `PHYSICAL_EVALUATION_FREEZE.json` to accept constant `15, 20, 24, 25, or 30 fps` (still rejecting `< 15`, `> 30`, or VFR).
2. **Bitrate:** Tapo C200 outputs native VBR `~0.8–2.5 Mbps` with no manual bitrate control. Replaced the impossible `>= 4 Mbps` rule with untouched native `stream1` VBR capture (`min_bitrate_warn_mbps: 0.5`; zero artificial transcoding) and added `bitrate_kbps` recording in `gate_b_seal.inspect()`.
3. **Audio Track:** Tapo `stream1` always transmits `G.711 PCMU` audio. Documented lossless video-copy capture (`ffmpeg -rtsp_transport tcp -i rtsp://.../stream1 -map 0:v:0 -c:v copy -an`) preserving 100% original H.264 NAL units while keeping recordings silent.
4. **Wi-Fi RTSP Timestamp Jitter:** Tapo C200 is 2.4 GHz Wi-Fi only; relaxed `gate_b_seal.py` uniform-PTS check from `1` RTP tick (`11 µs` at 90 kHz) to `<= 20 ms` (`0.02 s`), catching dropped frames/VFR without rejecting legitimate Wi-Fi RTSP captures.
5. **Optics, IR Night Vision & Pan/Tilt Controls:** Documented exact `4.0 mm` / `75.2° HFOV` px/cm scales (`4.99` / `2.49` / `1.56 px/cm` at `2.5 / 5.0 / 8.0 m`), mandatory **Day Mode (Color ON, IR OFF)** for `dim` (`30–80 lux`) takes, disabling Auto-Tracking/Patrol/OSD overlays, and **exact `2.0 s` annotation frame grid alignment** in [`docs/rd/TAPO_C200_PHYSICAL_VALIDATION_GUIDE.md`](TAPO_C200_PHYSICAL_VALIDATION_GUIDE.md) (and synced [`CCTV_SHOOT_SHEET.md`](CCTV_SHOOT_SHEET.md) & [`CCTV_RECORDING_PROTOCOL.md`](CCTV_RECORDING_PROTOCOL.md)).

---

## 4. Post-QA Native Windows & Docker Compose E2E Re-Verification

Re-executed both full live service pipelines cleanly against the final post-QA checkpoint `360d5d4` (preserving `outputs/GateD2/` untouched):

| Verification Metric | Post-QA Native Windows E2E | Post-QA Docker Compose GPU E2E | Pre-QA -> Post-QA Improvement (`QA-02`) |
| --- | ---: | ---: | --- |
| **Evidence Receipt** | [`native_windows_e2e_post_qa/evidence.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2_Preflight/native_windows_e2e_post_qa/evidence.json) | [`docker_compose_e2e_post_qa/evidence.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2_Preflight/docker_compose_e2e_post_qa/evidence.json) | Preserves `outputs/GateD2/` |
| **Alembic Head / `embedding_768` Parity** | `0013_d2_siglip768_assoc` (`47/47` obs, `30/30` frames) | `0013_d2_siglip768_assoc` (`47/47` obs, `30/30` frames) | `100%` parity |
| **Indexing Wall / Active Time** | `73.36 s` wall (`46.21 s` active, `attempt_count=2`) | `79.54 s` wall on RTX 4060 | Pass |
| **OCR Cold 1st Query (`NASA sticker`)** | `12,965.44 ms` (`confirmed=1`, `vlm=3`) | `51,608.76 ms` (9P bind mount, `confirmed=1`, `vlm=3`) | Pass |
| **OCR Warm Cached Repeat** | — | **`107.52 ms`** (`vlm=0`, `hits=3`) | **59.5× faster** (`6,396.8 ms -> 107.5 ms`!) |
| **Warm Spatial (`bottle beside laptop`)** | **`3,032.43 ms`** (`confirmed=1`, `vlm=11`) | **`1,210.49 ms`** (`confirmed=1`, `vlm=11`) | **2.84× faster on Windows** (`8,598.8 -> 3,032.4 ms`!) |
| **Warm Temporal (`bottle was moved`)** | **`822.18 ms`** (`confirmed=1`, `vlm=2`) | **`418.80 ms`** (`confirmed=1`, `vlm=2`) | Pass |
| **Warm Negative (`Find an umbrella`)** | **`4,204.72 ms`** (`confirmed=0`, `vlm=16`) | **`1,830.26 ms`** (`confirmed=0`, `vlm=16`) | Pass |
| **Post-Search GPU Co-Residence** | `['d2:siglip2:...', 'd2:qwen_vl:...']` (`0` search evictions) | `['d2:siglip2:...', 'd2:qwen_vl:...']` (`0` search evictions) | **`QA-02` verified live!** |
| **Post-Restart Recovery** | Worker crash lease recovery (`attempt=2`) | `50,121.57 ms` (`confirmed=1`, `vlm_calls=3`) | Pass |
| **Original Playback SHA-256 & Frame Parity** | Exact SHA-256, `pts_err_s=0.0`, pixel-identical PNG | Exact SHA-256, `pts_err_s=0.0`, pixel-identical PNG | Pass |
| **Outage Independence & RBAC Revocation** | Worker stop -> playback `200`, search `503`; revoke -> `403`/`403` + `2` audit rows | Worker stop -> playback `200`; revoke -> `403`/`403` | Pass |

---

## 5. Sustained Indexing Throughput (1 vs 2 Simulated Tapo C200 RTSP Cameras)

Streamed authorized real 1080p MEVID G507 footage (`g507_01_arrival_ceec5d52ec15.mp4` and `g507_02_bench_a1f595ab998a.mp4`) at exact Tapo C200 parameters (`1920×1080`, `15 fps`, H.264 `~1.8 Mbps`, TCP RTSP, silent) through live MediaMTX (`20 s` segments) → PostgreSQL 17 (`0013`) → single-GPU RTX 4060 Gate D.2 `vision-worker` (`sample_every_seconds=2.0`, `60 s` streaming + up to `600 s` drain; full raw telemetry in [`outputs/GateD2_Preflight/sustained_rtsp/sustained_rtsp_report.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2_Preflight/sustained_rtsp/sustained_rtsp_report.json)):

| Measured Operational Metric | 1 Simulated Tapo C200 Camera | 2 Simultaneous Simulated Tapo C200 Cameras |
| --- | ---: | ---: |
| **Footage Streamed (`20 s` segments)** | `60 s` (`3` segments) | `120 s` (`6` segments) |
| **Segments Recorded / Ready / Failed** | `3` / `3` / `0` (drained in `360.54 s`) | `6` / `5` / `0` (6th still indexing at `600 s` drain cap) |
| **Observations / Frames Indexed (`768`-dim)** | `720 / 720` obs, `150 / 150` frames (`100%`) | `1,200 / 1,200` obs, `250 / 250` frames (`100%`) |
| **Queue Backlog Growth (Max / At Stream End)** | `3` / `3` *(grows monotonically)* | `6` / `6` *(grows monotonically at 2× rate)* |
| **Queue Wait Delay (P50 / Max)** | `13.56 s` / `82.21 s` | `146.06 s` / `337.43 s` |
| **Active Indexing Time per 20 s Segment (P50 / Max)** | `138.49 s` / `140.42 s` | `134.01 s` / `142.25 s` |
| **Total Recording-to-Searchable Delay (P50 / Max)** | `121.49 s` / `220.70 s` | `259.07 s` / `471.44 s` |
| **Measured Realtime Throughput Ratio** | **`0.155×` realtime** | **`0.156×` realtime** |
| **Sustainable 24/7 Continuous at `2.0 s` Stride?** | **NO (`0.155× < 1.0×`)** | **NO (`0.156× < 2.0×`)** |
| **GPU Utilization (Mean / Peak)** | `29.7%` / `99.0%` | `31.5%` / `99.0%` |
| **Host GPU VRAM (Baseline / Peak)**\* | `2,691.8` / `7,081.8 MiB` (`0` OOM) | `2,691.8` / `6,501.8 MiB` (`0` OOM) |
| **Host CPU (Mean / Peak) & RAM (Base / Peak)**\* | CPU `35.4%` / `52.9%` · RAM `26.57` / `31.18 GiB` | CPU `36.2%` / `48.9%` · RAM `26.62` / `31.09 GiB` |
| **Search Probes During Load (`200` / Bounded `503` / Err)** | `2` / `19` / **`0` errors** (`503` P50 `3,134.6 ms`) | `1` / `33` / **`0` errors** (`503` P50 `3,147.9 ms`) |
| **Post-Drain Search Status & Latency** | **`HTTP 200`** (`12,346.7 ms` cold across `720` obs) | **`HTTP 200`** (`14,712.8 ms` cold across `1,200` obs) |

*\*Host GPU VRAM & RAM include pre-existing workstation desktop baseline (`2,691.8 MiB` GPU / `26.6 GiB` RAM) reported separately alongside peaks.*

### Root-Cause Bottleneck Breakdown (Per Crowded 20 s / 10-Frame / 240-Proposal Segment)
- **`segment_assoc_s` (`54.7–62.2 s`, ~45%):** `SAM 2.1 Tiny` currently invokes its image encoder separately per proposal (`240` calls per 20 s segment) rather than caching the per-frame image embedding across boxes.
- **`ocr_s` (`16.2–29.8 s`, ~20%):** Representative-observation CPU PP-OCRv6 across `16–28` tracks (already reduced `-90%` vs `240` raw observations).
- **`detect_s` (`11.3–19.2 s`, ~12%):** Dual open-vocabulary 3-pass cascade (`OmDet-Turbo` × 2 + `Grounding DINO Tiny`).
- **`track_raft_s` (`1.4–24.0 s`, ~10%)**, **`embed_s` (`6.1–12.0 s`, ~6%)**, **`decode_s + persist_s` (`3.6–5.0 s`, ~3%)**.

### Operational Implications (Honest Capacity Assessment)
1. **Recording & Integrity:** 100% reliable (`9/9` segments cleanly recorded across both runs, `0` failed jobs, `0` CUDA OOM, `100%` 768-dim pgvector parity).
2. **Continuous Live Multi-Camera Limit on Single RTX 4060 Laptop:** At `2.0 s` stride with full uncached per-box SAM 2.1, a single RTX 4060 Laptop sustains `~0.155×` realtime on crowded 1080p CCTV and **cannot run continuous 24/7 indexing at `2.0 s` stride on 1 or 2 busy cameras without queue backlog growth**; interactive search safely returns bounded `503 Retry-After: 2` while the single GPU admission lock is held by indexing, and immediately returns `200 OK` when idle/post-drain.
3. **Feasibility for Sealed Physical Validation:** Indexing the `21` sealed 75-second Tapo C200 recordings (`26.25 min` total) offline at `2.0 s` stride takes an estimated **~`2.5–3.0` hours** unattended on the RTX 4060 Laptop — completely feasible without altering any frozen runtime code!
4. **Deferred Post-Physical-Validation Optimizations (Do NOT Apply Before Sealed Eval):** Caching `SAM 2.1`'s image encoder embedding once per frame (zero accuracy change, expected `~3–5×` segment speedup), motion-gated/adaptive indexing stride for static scenes, and separating interactive-search and background-indexing GPUs for commercial multi-camera servers.

---

## 6. Full Regression Suite & Stop Gate

Executed the complete 15-module regression suite against disposable PostgreSQL 17 (`pgvector 0.8.7`) and live native MediaMTX (`outputs/GateD2_Preflight/postgres_regression_preflight.log`): **`143 passed, 0 skipped, 23 subtests passed`**.

**Next Step (Human Physical Recording Checkpoint `B1`):** Follow [`docs/rd/TAPO_C200_PHYSICAL_VALIDATION_GUIDE.md`](TAPO_C200_PHYSICAL_VALIDATION_GUIDE.md) to commission the TP-Link Tapo C200 camera(s), record the 21 original silent 1080p clips, collect reference photos, perform independent dual-reviewer annotation on the exact `2.0 s` grid, seal with `python -m tools.gate_d_intake seal`, confirm `python -m tools.gate_d2_physical_freeze` still prints `FROZEN_VERIFIED` (`76` checks), and then execute the one-shot evaluation with `python -m tools.gate_d_physical <bundle_dir>`.
