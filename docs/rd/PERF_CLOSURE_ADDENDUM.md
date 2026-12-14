# JARVIS Trace — Performance Research Closure Addendum (Pre-Physical-Camera Checkpoint)

**Preserved Completed Research Checkpoint:** `fd771ac` (`perf/jarvistrace-realtime-optimization`, untouched ancestor in git history)
**Preserved Frozen Physical Evaluation Checkpoint:** `c47e5da` (`C:\Users\hp\Documents\ChatGPT\jarvistrace-rd`, `PHYSICAL_EVALUATION_FREEZE.json` `76/76` strictly untouched)
**Preserved Production Repository:** `1e3c821` (`C:\Users\hp\Documents\group8-visual-asset-retrieval`, `0` files modified)
**Constraints Preserved:** Zero new model downloads (`HF_HUB_OFFLINE=1`), zero repeated 30-minute simulated benchmarks, zero branch merges, zero sealed evaluation edits, Level 5 **not** claimed.

---

## 1. Live `pgvector` HNSW Scale & Camera-Scoped RBAC Validation (`15,000` Observations >= `14,227`)

Executed [`tools/perf_hnsw_scale_validation.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/tools/perf_hnsw_scale_validation.py) against a live PostgreSQL 17 + `pgvector 0.8.7` database populated with **`15,000` observations** (`14,904` authentic MEVID waiting-room `chair`/`suitcase` clutter rows + `96` buried target rows across 8 categories & 3 isolated cameras, `0.08%` selectivity per target category, strictly `>= 14,227`), indexed via migration `0013` (`ix_fg_observations_cosine_768 USING hnsw (embedding_768 vector_cosine_ops)`).

Raw artifact: [`outputs/PerfOpt/hnsw_scale_validation.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/outputs/PerfOpt/hnsw_scale_validation.json) — **`overall_passed = true`**.

### A. Retrieval Recall & Latency Comparison (`15,000` Rows)

| Camera | Query (`12` Buried Targets Each) | Legacy HNSW (`ef_search=40`, `iterative_scan=off`) | Fixed HNSW Index (`ix_fg_observations_cosine_768`, `iterative_scan=relaxed_order`) | Production Store Union + RBAC Hydration (`search_observations_vector_768` + `load_observations_by_ids`) | Wrong-Camera Leaks |
|---|---|---:|---:|---:|---:|
| `CAM-SCALE-A` | `Find a backpack` | `1 / 12` (`24` hits) | **`12 / 12`** (`153.75 ms`) | **`12 / 12`** (`505.88 ms`) | `0` |
| `CAM-SCALE-A` | `Find a black laptop` | `6 / 12` (`25` hits) | **`12 / 12`** (`142.32 ms`) | **`12 / 12`** (`612.28 ms`) | `0` |
| `CAM-SCALE-A` | `Find a blue spiral notebook` | `0 / 12` (`23` hits) | **`12 / 12`** (`158.70 ms`) | **`12 / 12`** (`501.66 ms`) | `0` |
| `CAM-SCALE-A` | `Find a phone` | `0 / 12` (`24` hits) | **`12 / 12`** (`160.09 ms`) | **`12 / 12`** (`434.38 ms`) | `0` |
| `CAM-SCALE-B` | `Find a water bottle` | `0 / 12` (`9` hits) | **`12 / 12`** (`117.31 ms`) | **`12 / 12`** (`518.34 ms`) | `0` |
| `CAM-SCALE-B` | `Find a red textbook with a white cover illustration` | `0 / 12` (`14` hits) | **`12 / 12`** (`135.95 ms`) | **`12 / 12`** (`447.94 ms`) | `0` |
| `CAM-SCALE-B` | `Find a power bank` | `0 / 12` (`7` hits) | **`12 / 12`** (`123.72 ms`) | **`12 / 12`** (`461.34 ms`) | `0` |
| `CAM-SCALE-C` | `Find a charger` | `5 / 12` (`300` hits) | **`12 / 12`** (`109.17 ms`) | **`12 / 12`** (`384.08 ms`) | `0` |
| **Aggregate (`96` targets)** | **8 queries (`0.08%` selectivity)** | **`12 / 96` (`12.5%`)**, P50 `51.95 ms` | **`96 / 96` (`100.0%`)**, P50 **`139.13 ms`** | **`96 / 96` (`100.0%`)**, P50 **`481.50 ms`** / P95 **`518.34 ms`** | **`0`** |

- **`EXPLAIN` Index Proof:** `Index Scan using ix_fg_observations_cosine_768 on fg_observations` verified directly (`hnsw_index_verified = true`). Note transparently that on `15,000` in-RAM rows where a single camera covers `60%` of the table (`8,990` rows), PostgreSQL 17's cost-based planner may choose a fast Seq Scan for `ef_search = 240+`, while `ix_fg_observations_cosine_768` itself (verified with `enable_seqscan = off`) achieves `100.0%` (`96/96`) recall at `139.13 ms` P50.

### B. Camera-Scoped Authorization (RBAC) & End-to-End CUDA VLM Matrix (`15,000` Rows)

- **Store-Level RBAC (`5 / 5 PASS`):** Cross-camera vector lookups (`CAM-SCALE-A` querying `CAM-SCALE-B` bottles; `CAM-SCALE-B` querying `CAM-SCALE-A` laptops), unauthorized camera (`CAM-UNAUTH`), fail-closed empty list (`[]`), and direct ID-injection via `load_observations_by_ids(camA_ids, camera_ids=["CAM-SCALE-B"] / [])` all returned **`0` rows** (`10 / 10` returned only for authorized `CAM-SCALE-A`).
- **End-to-End `GateD2SearchService.search_text()` (`9 / 9 PASS`, `qwen_verified_device = "cuda:0"`):**
  - Authorized positives confirmed on exact camera: `Find a backpack` (`CAM-SCALE-A`, `conf=2`), `Find a black laptop` (`CAM-SCALE-A`, `conf=1`), `Find a water bottle` (`CAM-SCALE-B`, `conf=4`), `Find a red textbook with a white cover illustration` (`CAM-SCALE-B`, `conf=4`).
  - Cross-camera RBAC denials: `Find a water bottle` on `CAM-SCALE-A` (`conf=0`), `Find a backpack` on `CAM-SCALE-B` (`conf=0`).
  - Absent negatives at `15,000` rows: `Find a red umbrella` (`conf=0`), `Find a green bicycle helmet` (`conf=0`).
  - Fail-closed empty camera scope: `Find a backpack` with `camera_ids=[]` (`conf=0`, `0.72 ms`).

---

## 2. Root-Cause Documentation of the Incomplete Secondary Result (`Inc=1`) in Motion-Aware Pipeline

In `outputs/PerfOpt/ablation_and_accuracy.json` (`dev_2s_multiframe_wave3_recovered`), Wave-3 motion-aware sampling (`heartbeat_seconds=4.0`, `block_motion_threshold=9.0`, `20×12` grid) preserved **`17/19` Joint@1, `Act=2/2`, `Spat=3/3`, `NegRej=6/6`, and `WB=0`**, while recording **`all_returned_incomplete = 1`** (vs `0` on `dev_4s_canonical`).

**Exact Affected Query & Observation:**
- **Query:** `cq15` — `"Find a bottle beside a laptop"` (`capability = "spatial"`).
- **Rank #1 (Confirmed & Complete):** `observation_id = df8919026322acde18b9f58ccae088ba`, `ctrl_01_desk_laptops_clean`, `t = 4.0 s`, `bottle_yellow_cap`, `bbox = [392, 344, 467, 522]`, `IoU = 0.8914`, `joint = True`.
- **Rank #2 (Flagged `Inc=1` by Gate D Scorer):** `observation_id = 2e27aaa1a7523f80c7bd8ea8bdd5df05`, `ctrl_03_lowlight_distant_blur`, `t = 0.0 s`, `distant_bottle_yellow_cap`, `bbox = [339, 394, 371, 470]`, `IoU = 0.8289`, `video = False`, `relation = False`, `joint = False` (`vlm_calls: 11 -> 14`).

**Verified Root Cause (Exact Trace Across `acc_dev_4s_canonical` vs `acc_dev_2s_wave3`):**
1. **Physically Genuine Pair (Not a Hallucination or Wrong-Box Attribution):** In `outputs/GateD/review/raw/fixture.json`, `ctrl_03_lowlight_distant_blur` genuinely contains `distant_bottle_yellow_cap` (`[340, 395, 368, 467]`) physically positioned `18.0 px` horizontally beside `distant_laptop_red_sticker` (`[220, 410, 316, 476]`), with grounded spatial score `0.8123` (`vert_overlap_ratio = 0.8649`, `baseline_diff_px = 10.0 px`, `status = "verified"`).
2. **Why `fixture.json` Scorer Marked It Incomplete:** `fixture.json` scoped `cq15.target_videos` solely to `["ctrl_01_desk_laptops_clean"]` and `target_object_ids` solely to `["bottle_yellow_cap"]`, excluding the low-light distant `ctrl_03_lowlight_distant_blur` pair from `cq15`'s ground-truth targets.
3. **Why Wave-3 Selected `t = 0.0 s` Whereas `dev_4s_canonical` Selected `t = 4.0 s` at Stage-1 Rank #4:**
   - Tracing `d2_search_service.py` spatial pair ranking (`p_rank`) directly on both SQLite indices showed identical top-3 tracks and a `0.00002` float32 batch-accumulation tie-break at Rank #4 (`ctrl_03_lowlight_distant_blur::tr001` beside `tr002`):
     - `acc_dev_4s_canonical` (3 frames of `ctrl_03`): Rank #4 picked P-frame `f=16 (t=4.0 s)` (`obs=79fdf66f83`, `p_rank = 0.14465`), which fell marginally below Qwen3-VL's `0.50` anchor/pair confirmation threshold (`vlm_calls = 11`, rejected).
     - `acc_dev_2s_wave3` (4 frames of `ctrl_03`: `t=0, 4, 8, 10 s`): Rank #4 picked IDR I-frame `f=0 (t=0.0 s)` (`obs=2e27aaa1a7`, `p_rank = 0.14467`), where slightly crisper I-frame detail pushed the tiny `32×76 px` bottle + `104×74 px` laptop pair across `0.50` (`vlm_calls = 14`, confirmed).
4. **Impact & Non-Invasive Future Engineering Option:** Zero degradation to Joint@1 (`17/19`), zero wrong-box attribution (`0`), and zero negative false accepts (`0/6`). In future post-validation hardening (without altering frozen thresholds now), requiring `>= 2` corroborating confirmed frames for low-area/low-light spatial tracks (`pixel_area < 3,000 px`) would eliminate I-frame/P-frame boundary jitter deterministically.

---

## 3. Physical-Camera Benchmark & Low-Footprint Startup Deliverables

- **Zero-FFmpeg-Encoding Physical Camera Benchmark:** [`tools/perf_physical_camera_bench.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/tools/perf_physical_camera_bench.py) and [`docs/rd/PHYSICAL_CAMERA_BENCHMARK_GUIDE.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/docs/rd/PHYSICAL_CAMERA_BENCHMARK_GUIDE.md). Pulls directly from physical IP cameras via MediaMTX (`source: rtsp://...`, `sourceProtocol: tcp`, `recordFormat: fmp4`, `local_ffmpeg_encoders_spawned == 0`), executes read-only `ffprobe` codec/CFR preflight, strictly redacts RTSP credentials in all outputs, scrubs temporary YAML on exit, and passed both dry-run validation (`outputs/PerfOpt/physical_camera_dryrun.json`) and unit testing (`test_physical_camera_benchmark_zero_ffmpeg_and_credential_redaction`).
- **Low-Footprint Startup Procedure:** [`scripts/start_low_footprint.ps1`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/scripts/start_low_footprint.ps1) and [`docs/rd/LOW_FOOTPRINT_STARTUP_GUIDE.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/docs/rd/LOW_FOOTPRINT_STARTUP_GUIDE.md). Verified live (`-PreflightOnly`: `13.52 GiB` used / `26.18 GiB` free RAM; `149 MiB` used / `7,808 MiB` free VRAM `[OK]`), enforces fail-fast CUDA, `JARVISTRACE_AUX_MODELS_DIR` auto-resolution, `512 MiB` WDDM headroom, bounded CPU thread pools (`4`), `.wslconfig` memory-cap audit, and graceful `-Stop` teardown without touching unrelated user processes.

---

## 4. Final Post-QA Accuracy, Runtime Smoke & Regression Verification

1. **Post-QA CUDA Accuracy & Runtime Smoke Suite ([`tools/perf_post_qa_smoke.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/tools/perf_post_qa_smoke.py) -> [`outputs/PerfOpt/post_qa_smoke.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/outputs/PerfOpt/post_qa_smoke.json)):**
   - **`overall_passed = true`**, `allow_cpu_fallback = false`, `qwen_verified_device = "cuda:0"`, `peak_torch_vram_mib = 5,132.46 MiB`.
   - **Runtime Smokes:** `motion_selector_grid_guard_ok = true`, `cooperative_gpu_burst_yield_ok = true`, `sam2_batched_parity` (`min_mask_iou = 0.999959`, `max_score_diff = 0.0`, `1,745.09 ms -> 161.90 ms`), `engine_prepare_persist_and_unload` (`passed = true`, `15/15` exact `5×` tiles, `24` obs persisted, lock-safe unload left `non_siglip_loaded_after_unload = []`).
   - **CUDA Accuracy Smoke (`fixed4_diverse`, `bypass_cache=True`):** **`8 / 8` positive** across all 6 capabilities (`cq01` category `IoU=0.9525`, `cq06` attribute `IoU=0.7819`, `cq09` cover illustration `IoU=0.9581`, `cq10` red sticker `IoU=0.9525`, `cq13` OCR SEN 403 `IoU=0.9225`, `cq14` OCR NASA sticker `IoU=0.9525`, `cq15` spatial `IoU=0.8914`, `cq18` temporal `IoU=0.8914`) and **`3 / 3` negative rejected** (`cn01` absent category, `cn03` wrong color, `cn04` wrong OCR); warm uncached **`P50 = 2,506.51 ms`**, **`P95 = 4,617.45 ms < 5.0 s`**.
2. **Full 23-Module Live PostgreSQL 17 + `pgvector` + MediaMTX Regression Suite ([`outputs/PerfOpt/postgres_regression_perf.log`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/outputs/PerfOpt/postgres_regression_perf.log)):**
   - **`175 passed, 26 subtests passed in 82.73s` (`0` failed, `0` skipped)** — covering all 7 tests in `tests/test_perf_optimization.py` plus workspace API, worker, MediaMTX catalog ingestion, RBAC security, and Gate B/C/D/D.1/D.2 suites.

**Status:** Ready for physical camera testing checkpoint (`tools/perf_physical_camera_bench.py` + `scripts/start_low_footprint.ps1`).
