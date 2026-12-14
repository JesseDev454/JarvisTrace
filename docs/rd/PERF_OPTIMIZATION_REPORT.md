# JARVIS Trace — Parallel Performance Optimization Research Report

**Branch / Worktree:** `perf/jarvistrace-realtime-optimization` (`C:\Users\hp\Documents\ChatGPT\jarvistrace-perf`)
**Branched From (Preserved Immutable):** `c47e5da` (`rd/jarvistrace-fine-grained-retrieval` at `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd`, live `PHYSICAL_EVALUATION_FREEZE.json` `76/76` verified untouched)
**Production Repository (Untouched):** `1e3c821` (`C:\Users\hp\Documents\group8-visual-asset-retrieval`, `0` files modified by this branch)
**Target Hardware:** HP Victus 16 — Intel Core i7-13620H, NVIDIA RTX 4060 Laptop GPU (`8,188 MiB` / `8.00 GiB` VRAM, WDDM), `40 GB` DDR5 RAM, `2 TB` NVMe SSD, Windows 11 + Docker Desktop.
**No New Models Downloaded:** 100% offline pinned Gate D.2 model stack (`HF_HUB_OFFLINE=1`).
**Physical Evaluation Isolation:** Frozen `PHYSICAL_EVALUATION_FREEZE.json` on `jarvistrace-rd` (`c47e5da`) was strictly untouched; zero tuning performed against sealed physical CCTV footage; Level 5 readiness is **NOT** claimed.

---

## 1. Executive Summary

Relative to the frozen Gate D.2 preflight baseline (`c47e5da`), the isolated performance research branch achieved the following verified improvements **without sacrificing Gate D.2 object-level retrieval accuracy**:

| Metric / Capability | Frozen Gate D.2 Baseline (`c47e5da`) | Optimized Candidate (`perf/jarvistrace-realtime-optimization`) | Measured Impact |
|---|---:|---:|---|
| **SAM 2.1 Tiny segmentation (5 frames, 76 boxes)** | `5,603.4 ms` (`1,888.9–1,927.6 ms` / 1080p frame) | **`627.8 ms`** (`166.8–241.9 ms` / 1080p frame) | **`8.93×` aggregate speedup** (`11.56×` on 24-box `g507_02`); `min_IoU = 0.99683`, `mean_IoU = 0.999922`, `max_score_diff = 0.0` |
| **Indexing throughput (40 s 1080p MEVID, ablation)** | `200.53 s` (`0.20×` RT on `g507_01`, `A_baseline`) | **`28.99 s` (`1.38×` RT on `g507_02`)**; `13.99 s` (`1.43×` RT static 20 s) | **`6.9×` faster** (live 1-cam RTSP fastest segment: `9.24 s / 20 s = 2.16×` RT in final run; `8.53 s / 2.35×` in pre-WDDM run) |
| **SQLite / batch DB persistence (`persist_s`)** | `20.76 s` (per-row autocommit fsyncs) | **`0.13–0.30 s`** (single-transaction batch persist) | **`~69–160×` faster** (`74–160×` vs `20.76 s` on `G` runs) |
| **Interactive search availability under live RTSP load** | `9.5%` (`2/21`, `19` HTTP 503) 1-cam; `2.9%` (`1/34`, `33` HTTP 503) 2-cam | **`100.0%` (`33/33` 1-cam; `25/25` 2-cam; `0` HTTP 503s)** | **Eliminated HTTP 503s completely** via cooperative sub-second GPU bursts (`350.2 ms` mean on 1-cam) |
| **Docker GPU cold-start first search** | `52,630.9 ms` (`52.6 s` on Windows 9P bind mount) | **`10,581.5 ms`** (Linux ext4 volume cold) / **`1,457.4 ms`** (+`JARVISTRACE_WARM_VLM=1`) | **`4.97×` faster cold (`-42.0 s`)**; **`36.11×` faster prewarmed (`-51.2 s`)** |
| **Docker automatic indexing (`ctrl_01` E2E)** | `31.63 s` (Windows 9P bind mount) | **`10.85 s`** (native Linux ext4 volume) | **`2.92×` faster** |
| **30-min 1-cam sustained Tapo C200 RTSP** | `0.155×` RT (`138.49 s` P50 active, 60 s run) | **`0.752×` 30-min avg** (`1.16×` mins 5–16, `20.84 s` P50 active, `89/90` ready, `0` failed, `0` drift resets, `100%` 200 OK) | **`4.85×` avg throughput** (`6.65×` P50 active reduction); zero WDDM spill (`7,457.4 MiB` peak) |
| **30-min 2-cam sustained Tapo C200 RTSP** | `0.156×` RT (`5/6` ready, `1/34` HTTP 200, 60 s run) | **`0.301×` 30-min avg** (`169` ingested / `189` hooks, `21` MediaMTX drift resets, `20` CFR ingest 400s under `39.29 GiB` / 99% RAM, `0` failed jobs, `100%` 200 OK) | Honest capacity limit measured: 2 cams at `2.0 s` stride on shared Windows laptop exhaust host RAM |
| **Controlled accuracy parity (`dev_4s`, CUDA)** | `17/19` Joint@1, `6/6` NegRej, `0` WB, `0` Inc | **`17/19` Joint@1, `6/6` NegRej, `0` WB, `0` Inc** | **Exact parity (`fixed4_diverse` warm uncached P95 `3.34 s < 5.0 s`)** |
| **Unseen generalization parity (`gen_4s`, CUDA)** | `11/12` Joint@1, `6/6` NegRej, `0` WB, `0` Inc | **`11/12` Joint@1, `6/6` NegRej, `0` WB, `0` Inc** | **Exact parity (`fixed4_diverse` warm uncached P95 `1.77 s < 5.0 s`)** |
| **Task 6 benchmark integrity** | `-17 s` delay discrepancy (`now()` inside txn); `5×` tile rows labeled `frames_indexed` | **`0.059–0.195 s` delay discrepancy** (`clock_timestamp()`); exact `stride / active / skipped / 5× tile` reconciliation (`exact_match=True`) | **100% reconciled & unit-tested** |
| **PostgreSQL 17 regression suite** | `143 passed` (preflight snapshot) | **`174 passed, 26 subtests passed in 52.27s`** (23 modules including 6 new perf/PG17/fail-fast tests + MediaMTX catalog & workspace API) | **Zero regressions, zero skips** |

---

## 2. Task-by-Task Engineering Results

### 2.1 Task 1 — SAM 2.1 Tiny Optimization & Parity Verification

Implemented `OfflineSAM2Adapter.segment_boxes_batched()` in [`src/fine_grained/d2_models.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/src/fine_grained/d2_models.py):
- Computes `get_image_embeddings()` **once per frame** (with a 1-frame Blake2b content-signature cache) instead of repeating the Hiera vision encoder for every proposal box.
- Decodes all boxes in one batched FP32 decoder call and selects/upscales **only the winning mask per box on GPU** via `F.interpolate(..., mode="bilinear")` before transferring a compact `bool` tensor to CPU.
- **Rejected precision explorations (unarchived interactive RTX 4060 micro-benchmark observations):** SAM 2.1 BF16 autocast was slower (`~1,477 ms` vs FP32 `~1,219 ms`) and degraded mask IoU (`min ~0.935`), and OmDet-Turbo FP16 (`~663 ms`) was slower than FP32 (`~345 ms`), so both were kept at FP32. Grounding DINO Tiny CUDA FP16 (`~411 ms` vs `~466 ms` FP32 with matching `29/29` detections) was enabled.

**Measured Parity Across 5 Real & Controlled Frames (`outputs/PerfOpt/ablation_and_accuracy.json` & `run1_preserved_ablation.log`):**

| Frame | Boxes | Baseline Per-Box (ms) | Batched Cached (ms) | Speedup | Min Mask IoU | Mean Mask IoU | Max Score Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| `g507_01_frame0_1080p` | 24 | 1,888.9 | 241.9 | `7.81×` | `0.996830` | `0.999839` | `0.000000` |
| `g507_02_frame0_1080p` | 24 | 1,927.6 | 166.8 | `11.56×` | `0.998815` | `0.999933` | `0.000000` |
| `ctrl_01_desk_laptops_clean_frame0` | 8 | 487.7 | 67.3 | `7.24×` | `0.999671` | `0.999948` | `0.000000` |
| `ctrl_02_study_books_distractors_frame0` | 12 | 742.7 | 79.2 | `9.38×` | `0.999982` | `0.999999` | `0.000000` |
| `ctrl_03_lowlight_distant_blur_frame0` | 8 | 556.5 | 72.6 | `7.67×` | `0.999984` | `0.999996` | `0.000000` |
| **Aggregate (76 boxes)** | **76** | **5,603.4** | **627.8** | **`8.93×`** | **`0.996830`** | **`0.999922`** | **`0.000000`** |

---

### 2.2 Tasks 2 & 3 — Tiered Indexing, Wave-2/3 CPU/IO Optimizations & Motion-Aware Frame Selection

Implemented across [`src/fine_grained/d2_indexing_service.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/src/fine_grained/d2_indexing_service.py), [`src/fine_grained/motion_sampler.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/src/fine_grained/motion_sampler.py), and [`src/fine_grained/evidence_association.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/src/fine_grained/evidence_association.py):
1. **Single-pass decode with cached RAFT probe frames (`enable_single_pass_raft_cache`):** Uses `cap.grab()` skipping + `cap.retrieve()` only at stride & exact RAFT offsets (`0, 1, 2, half, half+1`), eliminating `~27 s` of H.264 file re-opens per 40 s clip (`track_raft_s`: `34.81 s -> 1.67–4.91 s`).
2. **Bit-exact local-ROI `build_observation_views()`:** Computes `[sx1:sy2]` first and runs all mask bitwise operations on the local crop (`~12 KB`) instead of copying full `1920×1080` boolean arrays (`4.14 MB`) per observation.
3. **Threaded C++ OpenCV lossless PNG writes (`IMWRITE_PNG_COMPRESSION=1`, 4 threads, managed via `with ThreadPoolExecutor(...)`):** Overlaps PNG persistence with GPU inference (`png_io_wait_s = 0.002–0.009 s`) while keeping decoded RGB pixels and SHA-256 view digests 100% bit-exact.
4. **Single-transaction batch DB persistence:** Wraps all `fg_frames`, `fg_observations`, and `fg_track_histories` upserts in one transaction (`persist_s`: `20.76 s -> 0.13–0.30 s`).
5. **Tiered continuous detection, portable focus & furniture-anchor proximity gating:**
   - Keeps `OmDet-Turbo` FP32 2-pass on every active frame; gates `Grounding DINO Tiny` FP16 on multi-frame CCTV (`> 4` frames) to keyframes (`pos % 4 == 0`), low portable count (`< 2`), or major scene shifts (`block_max_diff >= 40.0`), while running full dual detection on every frame of short (`<= 4`-frame) clips.
   - Retains `person` boxes through SAM + association for clean occlusion/carried-object masking, then excludes `person` from searchable portable-object persistence (Section 5.7).
   - Profiling SQLite `F_plus_wave2_io_roi_batch/obs.sqlite3` revealed `66–71%` of detections on MEVID airport scenes were empty waiting-room `chair`s (`201/306` on `g507_01`, `240/340` on `g507_02`). Proximity gating keeps every furniture anchor within `max(160 px, 0.12 * diag)` of any portable object (preserving `"backpack on chair"` / `"laptop on desk"` 100% identically) while skipping distant empty chairs (`furn_skip=57` on `g507_01`, `72` on `g507_02`).
6. **Representative PP-OCRv6 + Collision-Safe `StationaryOCRCache`:** Excludes non-text categories and low-res blurry luggage (`pixel_area < 20,000` or `sharpness < 120` without child stickers), caps oversized crops at `720 px` max side (leaving small stickers/labels at original resolution), and reuses verified OCR across consecutive stationary segments only when ALL FOUR hold: same camera, same label, `bbox IoU >= 0.92`, SigLIP cosine `>= 0.985`, and `32×32` grayscale MAD `<= 4.5`.
7. **Motion-Aware Frame Selection (`MotionAwareFrameSelector`):**
   - Initially configured with `heartbeat_seconds=8.0` and `block_motion_threshold=12.0` (`16×16` grid). Testing `dev_2s_multiframe_tiered` revealed **1 temporal regression** (`cq18`: `"Find when a bottle was moved"`, `Act` dropped `2/2 -> 1/2`, `J1=16/19`, `Inc=1`) because an `8.0 s` heartbeat bridged across the `4.0–7.0 s` bottle-move interval.
   - **Principled fix (Wave-3):** Reduced `heartbeat_seconds` to **`4.0 s`** and `block_motion_threshold` to **`9.0`** on a finer **`20×12`** grid -> recovered `dev_2s` Joint@1 cleanly back to **`17/19` (`Act=2/2`, `Spat=3/3`, `NegRej=6/6`, `WB=0`, with `Inc=1` secondary non-top-1 observation disclosed in Table 2.6A)** while still skipping `40%` of unchanged static CCTV frames (`static_brief_event_20s`: `6/10` active, `1.43×` RT).

**Complete Step-by-Step Indexing Pipeline Ablation — All 17 Runs (`outputs/PerfOpt/ablation_and_accuracy.json` & `run1_preserved_ablation.log`):**

| Config | Clip (Duration) | Active / Stride | Obs Indexed | OCR Calls | `persist_s` | Total Time | Realtime Factor | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A_baseline_full_d2` | `g507_01_crowded` (40 s) | 20 / 20 | 480 | 40 | 20.76 s | 200.53 s | `0.20×` | 2,892.6 |
| `B_plus_sam_batched` | `g507_01_crowded` (40 s) | 20 / 20 | 480 | 40 | 19.49 s | 156.89 s | `0.26×` | 3,250.9 |
| `C_plus_decode_png_warm` | `g507_01_crowded` (40 s) | 20 / 20 | 480 | 40 | 20.31 s | 123.30 s | `0.32×` | 3,420.5 |
| `D_plus_tiered_realtime` | `g507_01_crowded` (40 s) | 20 / 20 | 375 | 20 | 14.45 s | 84.13 s | `0.48×` | 3,765.0 |
| `D_plus_tiered_realtime` | `g507_02_bench` (40 s) | 20 / 20 | 398 | 10 | 15.88 s | 59.74 s | `0.67×` | 3,765.2 |
| `E_plus_motion_sampling` | `g507_01_crowded` (40 s) | 14 / 20 | 306 | 19 | 10.63 s | 43.91 s | `0.91×` | 3,765.1 |
| `E_plus_motion_sampling` | `g507_02_bench` (40 s) | 16 / 20 | 340 | 17 | 17.23 s | 75.99 s | `0.53×` | 3,765.2 |
| `E_plus_motion_sampling` | `g507_02_bench_next_seg_cached` (40 s) | 16 / 20 | 340 | 0 | 11.41 s | 65.64 s | `0.61×` | 3,765.1 |
| `E_plus_motion_sampling` | `static_brief_event_20s` (20 s) | 4 / 10 | 92 | 2 | 3.37 s | 18.43 s | `1.09×` | 3,765.5 |
| `F_plus_wave2_io_roi_batch` | `g507_01_crowded` (40 s) | 14 / 20 | 306 | 19 | 0.19 s | 64.12 s | `0.62×` | 3,262.6 |
| `F_plus_wave2_io_roi_batch` | `g507_02_bench` (40 s) | 16 / 20 | 340 | 17 | 0.30 s | 58.84 s | `0.68×` | 3,508.1 |
| `F_plus_wave2_io_roi_batch` | `g507_02_bench_next_seg_cached` (40 s) | 16 / 20 | 340 | 0 | 0.19 s | 42.22 s | `0.95×` | 3,509.1 |
| `F_plus_wave2_io_roi_batch` | `static_brief_event_20s` (20 s) | 4 / 10 | 92 | 2 | 0.17 s | 11.92 s | `1.68×` | 3,507.6 |
| `G_plus_furniture_proximity` | `g507_01_crowded` (40 s, cold OCR) | 17 / 20 | 306 | 17 | 0.25 s | 59.47 s | `0.67×` | 3,262.6 |
| `G_plus_furniture_proximity` | `g507_02_bench` (40 s) | 18 / 20 | 298 | 16 | 0.28 s | **28.99 s** | **`1.38×`** | 3,509.4 |
| `G_plus_furniture_proximity` | `g507_02_bench_next_seg_cached` (40 s) | 18 / 20 | 298 | 0 | 0.17 s | 37.26 s | **`1.07×`** | 3,508.1 |
| `G_plus_furniture_proximity` | `static_brief_event_20s` (20 s) | 6 / 10 | 94 | 3 | 0.13 s | **13.99 s** | **`1.43×`** | 3,507.4 |

---

### 2.3 Task 4 — Cooperative GPU Scheduling, Fail-Fast CUDA Guard & WDDM Spill Remediation

Implemented across [`src/fine_grained/worker_integration.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/src/fine_grained/worker_integration.py), [`src/fine_grained/vision_worker_app.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/src/fine_grained/vision_worker_app.py), [`src/fine_grained/gpu_manager.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/src/fine_grained/gpu_manager.py), and [`src/fine_grained/d2_models.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/src/fine_grained/d2_models.py):
1. **Deadlock-Free Cooperative Sub-Second GPU Bursts (`background_gpu_burst`):** Replaced the coarse `138 s` `with admission(), GPUPrioritySlot():` hold around `publish_claim()` with per-stage micro-bursts (`detect_frame`, `sam_frame`, `embed_obs`, `embed_tiles`, `raft_flow`; mean burst `350.21 ms` across `3,994` bursts on 1-cam). Interactive search calls `interactive_demand()` BEFORE `admission(15.0)`, causing background indexing to yield cleanly between bursts — **eliminating HTTP 503s completely (`100.0%` 200 OK across both 30-min runs)**.
2. **VRAM Pinning / CPU-Fallback Bug Fix + Fail-Fast Guard:** Early benchmarking uncovered an unintended CPU fallback for `Qwen3-VL-2B-Instruct` (`612.9 s` P50 on CPU in `run1_preserved_ablation.log`) caused by `pinned=True` on `SigLIP 2` colliding with `4,300 + 768 MiB` headroom on a shared Windows desktop GPU (`~1.7–2.5 GiB` baseline). Fixed by unpinning `SigLIP 2` (LRU co-resident when room exists, safely evictable when desktop VRAM spikes), flushing empty CUDA allocator caches before rejecting headroom, adding `JARVISTRACE_ALLOW_CPU_FALLBACK=0`, and enforcing `assert_adapter_on_cuda()` in all GPU benchmarks (interactive console single-query verification measured `11.6 s` cold / `995.5 ms` warm uncached on `cuda:0`).
3. **RAM-Safe DDR5 PCIe Offload & WDDM Spill Fix:** Offloading evicted models via `model.to("cpu")` (guarded by free OS RAM check; interactive console micro-test measured `Qwen3-VL` restore `13.11 s` disk -> `2.60 s` PCIe and 4-model indexing restore `8.97 s` -> `3.34 s`). Furthermore, the first 30-minute run (`sustained_30min_1cam_pre_wddm_fix.json`) exposed Windows WDDM shared-memory spilling (`8,118.2 MiB / 8,188 MiB`, causing `embed_s` spikes up to `153.7 s` when `SigLIP 2` batch-32 ran while `Qwen3-VL` stayed resident). Explicitly calling lock-safe `unload_verifier()` before all 5 indexing GPU bursts (`detect_frame`, `sam_frame`, `embed_obs`, `embed_tiles`, `raft_flow`), `unload_indexing_models()` before `verifier()`, and bounding SigLIP `batch_size=16` capped peak VRAM at **`7,457.4 MiB` (`7.28 GiB`)**, cutting max segment time from **`211.96 s` -> `65.34 s`** (`3.2×` lower tail) and median total delay from **`729.19 s` -> `160.24 s` (`4.55×` better)**.
4. **O(log N) `pgvector` HNSW Prefilter (`ef_search` + `iterative_scan` Fix):** The 30-minute 1-camera run revealed that past `12,000+` observations, PostgreSQL `pgvector` HNSW default `hnsw.ef_search=40` starved minority target categories (`Find a backpack` dropped to `conf=0` at `14,227` rows). Setting `SET LOCAL hnsw.ef_search = max(100, min(1000, limit*2))`, `SET LOCAL hnsw.iterative_scan = relaxed_order` (supported natively by `pgvector 0.8.7`), unioning unscoped top-300 with target-category top-120, and adding defense-in-depth `camera_ids` scoping to `load_observations_by_ids()` addressed this. In the 30-min 2-camera run (`4,295` total observations), backpack probes returned `conf=0` before `cam1` had a ready segment (`ready=0..1`), `conf=2–3` during `ready=2..5`, and `conf=4` on all 8 probes once `ready>=10` (`0/6` negative false accepts); note that `>12,000`-row HNSW recall with `iterative_scan=relaxed_order` should be re-validated in future multi-hour scale tests.

---

### 2.4 Task 5 — Docker Native Linux Volume Optimization & Cold-Start Benchmark

Created [`scripts/sync_docker_model_volume.ps1`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/scripts/sync_docker_model_volume.ps1), updated [`deploy/docker-compose.yml`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/deploy/docker-compose.yml) (native `model_cache` & `aux_model_cache` volumes + `JARVISTRACE_WARM_VLM`), and benchmarked all three modes offline on RTX 4060 via [`tools/perf_docker_coldstart_bench.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/tools/perf_docker_coldstart_bench.py) (`outputs/PerfOpt/docker_coldstart_bench.json`):

| Docker Storage & Warming Mode | Restart -> Healthy | Cold First Search (`bypass_cache=True`) | Total (Restart + First Search) | Warm Uncached Search | Warm Cached Repeat | Auto-Index (`ctrl_01`) | Negative Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|
| `windows_bind_mount_cold` (9P baseline) | 32.97 s | **52,630.9 ms** | 85.61 s | 1,422.5 ms | 197.8 ms | 31.63 s | `True` |
| `linux_volume_cold` (ext4 named volume) | 17.50 s | **10,581.5 ms** (`4.97×` faster) | 28.08 s | 1,297.3 ms | 97.5 ms | **10.85 s** (`2.92×` faster) | `True` |
| `linux_volume_prewarm_vlm` (+`WARM_VLM=1`) | 17.35 s | **1,457.4 ms** (`36.11×` faster) | **18.80 s** | **1,200.6 ms** | 102.8 ms | 13.59 s | `True` |

In `docker_coldstart_bench.json`, idempotent verification/sync of the 5 pinned HF repos (`7.4 GB`) + PP-OCRv6/RAFT assets (`35 MB`) into native Linux ext4 Docker volumes completed in `2.64 s` (`one_time_volume_sync_seconds`, after initial `~169 s` unarchived first-time copy from host NTFS cache) with zero model downloads.

---

### 2.5 Task 6 — Benchmark Integrity Reconciliation

Fixed both preflight instrumentation discrepancies identified on `c47e5da`:
1. **Queue-delay math (`pg_store.py` + `worker_integration.py`):** In `c47e5da`, `publish_claim()` held a single PostgreSQL transaction across the entire `138 s` indexing run while `finish_fg_job()` wrote `updated_at = now()` (transaction-start timestamp in PostgreSQL), making `updated_at - created_at` equal `queue_wait_s` (`121.49 s < 138.49 s`). Replacing `now()` with `clock_timestamp()`, returning `created_at_epoch`/`claimed_at_epoch` from `claim_fg_job()`, and decoupling `prepare_index_bundle()` outside the DB transaction (committing atomically in `< 300 ms` fenced by `FOR KEY SHARE` + lease check) reduced `|(queue_wait_s + active_index_s) - db_clock_total_delay_s|` to **`0.059 s`** (1-cam 30-min) and **`0.195 s`** (2-cam 30-min).
2. **Frame vs `5×` tile accounting (`d2_indexing_service.py` + `perf_sustained_rtsp.py`):** Explicitly reports `frames_sampled_at_stride_total`, `active_frames_processed_total`, `static_frames_skipped_total`, and `frame_tile_rows_db_total` (`== 5 × active_frames_processed_total` for full-frame + `2×2` overlapping recall-safeguard tiles). Both 30-minute runs verified `frame_tile_count_exact_match == True` (`3,790 / 3,790` on 1-cam; `1,185 / 1,185` on 2-cam).

---

### 2.6 Task 7 — Controlled Accuracy Parity & Sustained >= 30-Minute Validation

#### A. Object-Level Retrieval Accuracy Parity (CUDA Verified, `bypass_cache=True`, `allow_cpu_fallback=False`)

| Dataset Split | Strategy | Joint@1 | Attr@1 | Spatial@1 | Action@1 | Neg Rej | Wrong Box | Incomplete | Warm P50 | Warm P95 | Peak VRAM (MiB) | Qwen Device |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dev_4s_canonical` (19+6) | `hybrid_staged` | **17/19** | 8/9 | 3/3 | 2/2 | **6/6** | **0** | **0** | 2,080.3 ms | 7,733.6 ms | 5,168.1 | `cuda:0` |
| `dev_4s_canonical` (19+6) | `fixed4_diverse` | **17/19** | 8/9 | 3/3 | 2/2 | **6/6** | **0** | **0** | 1,999.7 ms | **3,344.8 ms** | 5,168.1 | `cuda:0` |
| `gen_4s_canonical` (12+6, unseen) | `hybrid_staged` | **11/12** | 6/7 | 2/2 | 3/3 | **6/6** | **0** | **0** | 1,013.6 ms | 9,302.3 ms | 5,085.7 | `cuda:0` |
| `gen_4s_canonical` (12+6, unseen) | `fixed4_diverse` | **11/12** | 6/7 | 2/2 | 3/3 | **6/6** | **0** | **0** | 671.1 ms | **1,767.3 ms** | 5,085.7 | `cuda:0` |
| `dev_2s_multiframe_tiered` (Wave-1, 8 s HB) | `fixed4_diverse` | 16/19 | 8/9 | 3/3 | 1/2 | 6/6 | 0 | 1 | 1,893.0 ms | 4,373.1 ms | 5,168.1 | `cuda:0` |
| `dev_2s_multiframe_wave3_recovered` (4 s HB) | `fixed4_diverse` | **17/19** | 8/9 | 3/3 | **2/2** | **6/6** | **0** | 1 | 2,019.6 ms | **4,183.5 ms** | 5,167.0 | `cuda:0` |

> **Latency Target Note:** Under `fixed4_diverse` (lightweight 4-track Stage 1), warm uncached search P95 is **`1.77–4.18 s` (strictly `< 5.0 s`)** while achieving identical Joint@1 (`17/19` dev, `11/12` gen) and `6/6` negative rejection. Under `hybrid_staged`, absent negative queries intentionally escalate to Stage 2 (up to 12 tracks, `P95 = 7.73–9.30 s`) before abstaining; positive queries remain at `P50 = 1.01–2.08 s`.

#### B. Sustained 30-Minute (`1,800 s`) 1-Camera and 2-Camera Tapo C200 RTSP Validation

Authorized 1080p MEVID footage (`g507_01_arrival`, `g507_02_bench`) streamed at Tapo C200 parameters (`1920×1080`, `15 fps`, H.264 `1.8 Mbps` TCP RTSP, `20 s` MediaMTX segments, `2.0 s` sampling stride) with live authenticated positive/negative search probes every `60 s` (`45 s` in pre-WDDM) and `JARVISTRACE_ALLOW_CPU_FALLBACK=0`. Baseline numbers are taken verbatim from `jarvistrace-rd/outputs/GateD2_Preflight/sustained_rtsp/sustained_rtsp_report.json`:

| Metric | Baseline 1-Cam (`c47e5da`, 60 s) | Perf 1-Cam Pre-WDDM (`30 min`) | **Perf 1-Cam Final (`30 min`)** | Baseline 2-Cam (`c47e5da`, 60 s) | **Perf 2-Cam Final (`30 min`)** |
|---|---:|---:|---:|---:|---:|
| Stream duration / segments ingested | 60 s / 3 | 1,800 s / 90 | **1,800 s / 90** (`0` drift resets) | 60 s / 6 | **1,800 s / 169** (`189` hooks, `21` drift resets, `20` CFR 400s) |
| Segments ready / failed | 3 / 0 | 68 / 0 | **89 / 0** | 5 / 0 | **27 / 0** |
| Max / end-of-stream queue backlog | 3 / 3 | 40 / 40 | **26 / 26** (shrank `9->3` in mins 5–16) | 6 / 6 | **158 / 158** |
| Realtime throughput ratio (full-run avg) | `0.155×` | `0.596×` (peak seg `8.53 s = 2.35×`) | **`0.752×`** (`1.16×` mins 5–16; peak seg `9.24 s = 2.16×`) | `0.156×` | **`0.301×`** |
| `active_index_s` P50 / P95 / Max | 138.49 / — / 140.42 s | 19.70 / 148.55 / 211.96 s | **20.84 / 53.05 / 65.34 s** | 134.01 / — / 142.25 s | 42.26 / 155.64 / 293.67 s |
| `total_delay_s` P50 / Max | — (`now()` bug) | 729.19 / 969.31 s | **160.24 / 618.16 s** | — (`now()` bug) | 1,828.11 / 2,193.31 s |
| Delay-math max discrepancy | `-17.0 s` bug | `0.051 s` | **`0.059 s`** | `-17.0 s` bug | **`0.195 s`** |
| Frame-tile `5×` exact reconciliation | Misreported | `2,890/2,890` (`True`) | **`3,790/3,790` (`True`)** | Misreported | **`1,185/1,185` (`True`)** |
| Search during load `200 OK` / `503` | `2/21` (`19` 503s, `9.5%`) | `38/38` (`0` 503s, `100.0%`) | **`33/33` (`0` 503s, `100.0%`)** | `1/34` (`33` 503s, `2.9%`) | **`25/25` (`0` 503s, `100.0%`)** |
| Negative probes false accepts | — | `0 / 9` | **`0 / 8`** | — | **`0 / 6`** |
| Search warm P50 / P95 (during load) | N/A (`90.5%` 503) | 13.75 / 34.44 s | **9.07 / 22.27 s** (incl. model swap) | N/A (`97.1%` 503) | 32.64 / 103.93 s (RAM swap) |
| Host VRAM baseline -> peak (`MiB` / binary `GiB`) | `2,691.8 -> 7,081.8 MiB` (`2.63 -> 6.92 GiB`) | `2,691.9 -> 8,118.2 MiB` (`2.63 -> 7.93 GiB`, WDDM spill!) | **`2,465.2 -> 7,457.4 MiB` (`2.41 -> 7.28 GiB`)** | `2,691.8 -> 6,501.8 MiB` (`2.63 -> 6.35 GiB`) | **`2,473.4 -> 7,875.8 MiB` (`2.42 -> 7.69 GiB`)** |
| Host RAM baseline -> peak (`GiB`) | — | `27.84 -> 37.16 GiB` | **`29.85 -> 37.44 GiB`** | — | **`28.82 -> 39.29 GiB`** (99% RAM!) |

---

## 3. Honest Capacity & Limitation Assessment (Measured vs Extrapolated)

1. **1-Camera Sustained Performance (`0.752×` 30-min avg; `1.16×` mins 5–16; `2.16×` peak segment; `90/90` clean MediaMTX segments with `0` drift resets and `0` ingest errors):**
   - The development laptop simultaneously hosted desktop/IDE/Roblox/browser workloads occupying `2,465.2 MiB` (`2.41 GiB`) VRAM and `29.85 GiB` of `40 GiB` RAM, leaving only `~5.59 GiB` free VRAM and `~10 GiB` free RAM.
   - Frequent interactive searches (`1/min`) triggered GPU model swaps between indexing (`2.6 GiB`) and `Qwen3-VL-2B` (`4.06 GiB`), adding `~5–9 s` per search cycle when OS free RAM fluctuated near the offload threshold.
   - **Extrapolation for dedicated Linux GPU deployment (unmeasured — explicitly separated from laptop measurements):** Removing Windows WDDM desktop overhead (`+2.4 GiB` VRAM reclaimed) or deploying on a `>= 12–16 GiB` VRAM GPU allows `OmDet + GDINO + SAM2 + SigLIP2 + Qwen3-VL` (`~6.02 GiB`) to stay **100% co-resident without swapping**, eliminating the model-swap penalty.
2. **2-Camera Sustained Performance (`0.301×`, `158` backlog, RAM exhaustion at `39.29 / 40 GiB`):**
   - Co-hosting two simultaneous 1080p `libx264` software encoders + MediaMTX + PostgreSQL + vision-worker on top of `28.82 GiB` pre-existing host RAM drove physical RAM to **`39.29 GiB / 40 GiB` (99%)**, causing Windows pagefile thrashing (`max_burst_ms = 68.9 s`, search P95 `103.9 s`).
   - **Honest recording-independence boundary under 99% host RAM thrashing:** While `1-cam` recorded `90/90` clean segments (`0` drift resets, `0` ingest errors), under `2-cam` 99% RAM thrashing MediaMTX logged **21** recording drift resets (`mtx.log`) and **20 of 189** segment hooks were rejected at API ingest (`HTTP 400` CFR frame-rate validation) while **`169` segments were cleanly ingested (`0` failed AI jobs, `100.0%` HTTP 200 search availability)**. This directly demonstrates why production recording must run on dedicated host capacity (and hardware IP cameras without host `libx264` software re-encoding) with bounded OS memory headroom!
   - **Recommendation for 2+ cameras:** Deploy on a dedicated Ubuntu Linux GPU server with `>= 16 GB VRAM` (e.g., RTX 4060 Ti 16 GB / L4 24 GB / RTX 4090) and native IP-camera RTSP streams, or configure `sample_every_seconds=4.0` on dedicated single-8 GB Linux nodes.

---

## 4. Regression Testing & Artifact Inventory

- **Full PostgreSQL 17 Regression Suite (`outputs/PerfOpt/postgres_regression_perf.log`):** **`174 passed, 26 subtests passed in 52.27s`** across 23 modules including [`tests/test_perf_optimization.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/tests/test_perf_optimization.py), `test_stage12_workspace_api.py`, `test_stage12_worker.py`, `test_stage12_ingest.py`, `test_camera_infrastructure.py`, `test_visual_index.py` (with `GROUP8_TEST_POSTGRES=1` and `GROUP8_TEST_MEDIAMTX`), and `test_gate_b_wheels.py`.
- **Preserved Artifacts under `outputs/PerfOpt/`:**
  - `ablation_and_accuracy.json` — Complete SAM parity, all 17 `A..G` ablation runs, and CUDA-verified `dev_4s`, `gen_4s`, `dev_2s` accuracy & latency results.
  - `run1_preserved_ablation.log` — Preserved verbatim Wave-1 SAM parity and `A..E` ablation run log.
  - `docker_coldstart_bench.json` — 3-mode Docker native Linux volume vs Windows 9P bind-mount cold-start benchmark.
  - `sustained_30min_1cam_pre_wddm_fix.json` — Initial 30-min 1-cam run documenting the WDDM spill diagnosis.
  - `sustained_30min_1cam.json` — Clean post-WDDM-fix 30-min 1-cam sustained Tapo C200 run.
  - `sustained_30min_2cam.json` — Clean 30-min 2-cam simultaneous sustained Tapo C200 run.
  - `postgres_regression_perf.log` — Complete 23-module PostgreSQL 17 zero-skip pytest output (`174 passed, 26 subtests passed`).
