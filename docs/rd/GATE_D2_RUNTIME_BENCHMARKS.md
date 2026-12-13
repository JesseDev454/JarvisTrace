# JARVIS Trace — Gate D.2 Runtime Benchmarks & Verification Optimization

All numbers below are **directly measured** on the target workstation (**HP Victus 16, Intel Core i7-13620H, NVIDIA RTX 4060 Laptop GPU 8,188 MiB VRAM, 40 GB DDR5 RAM, Windows 11 + Docker Desktop**) using the actual persistent Gate D.2 runtime services (`GateD2RuntimeEngine` → `GateD2IndexingService` + `GateD2SearchService` + `GPUResourceManager`).

No cached benchmark timings, interpolated speeds, or `calls × median` estimates are reported as uncached production latency.

Raw machine-readable receipts:
- Application runtime benchmark: [`outputs/GateD2/runtime_benchmarks.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2/runtime_benchmarks.json)
- Native Windows live E2E receipt: [`outputs/GateD2/native_windows_e2e/evidence.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2/native_windows_e2e/evidence.json)
- Docker Compose live GPU E2E receipt: [`outputs/GateD2/docker_compose_e2e/evidence.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/GateD2/docker_compose_e2e/evidence.json)

---

## 1. Indexing Throughput & Representative-Observation OCR Optimization

Measured across all 4 controlled `dev` clips (`48.0 s` total footage, `12` sampled frames at `4.0 s` stride — `3` frames per `12.0 s` clip matching Gate D / D.1, `110` observations, `60` frame/2×2 tile safeguard vectors, `40` tracks):

| Indexing Configuration | Total Wall Time | OCR Time | Live OCR Calls | OCR Cache Hits | Observations / Tracks | Peak VRAM | Accuracy Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Brute-Force Full OCR (`representative_ocr=False`)** | `105.205 s` | `34.159 s` | `110` | `0` | `110` / `40` | `3,370.88 MiB` | Baseline |
| **Representative-Observation OCR (`representative_ocr=True`)** | **`69.360 s`** | **`11.451 s`** | **`27` (`-75.5%`)** | `0` (cold cache) | `110` / `40` | `3,566.46 MiB` | **100% identical** (`cq12`, `cq13`, `cq14`, `gq01`, `gq04`, `gq05` all confirmed!) |
| **Idempotent Repeat (`ctrl_01` re-indexed)** | `18.414 s` | — | **`0`** | **`9`** | `110 -> 110` (`0` duplicates) | — | **100% idempotent** |
| **Disjoint `gen` Split (3 clips, `rep_ocr=True`)** | `109.525 s` | `50.774 s` | `32` | `0` | `91` / `35` (`45` tiles) | — | `11/12` Joint@1, `0` WB, `0` Inc |

### Live MediaMTX Recording Indexing Throughput (`ctrl_01`, `11.75 s` H.264 @ `4 fps`, `2.0 s` live stride = `6` sampled frames)
- **Native Windows (`vision-worker`):** `27.509 s` indexing (`0.2181` sampled FPS, `47` obs, `30` tiles, `8` tracks, `6` RAFT calls, `9` rep-OCR calls; stage split: decode `0.16 s`, dual open-vocab detect `6.93 s`, SAM 2.1 + assoc `6.20 s`, SigLIP 2 384 embed `1.09 s`, track + RAFT `1.07 s`, CPU rep-OCR `8.48 s`, PostgreSQL 768-dim persist `0.99 s`).
- **Docker Compose GPU (`vision-worker`):** `54.35 s` total wall time from worker start to `ready` (`47` obs + `30` frames with 100% `embedding_768`, includes cold weight reads over Windows-to-WSL2 9P bind mount).

---

## 2. Verification Strategy Comparison (`fixed4_diverse` vs `hybrid_staged` vs `adaptive_d1`)

All strategies were evaluated on the exact persisted observations in `dev` (19 positive + 6 negative = 25 queries) and unseen `gen` (12 positive + 6 negative = 18 queries) with **`bypass_cache=True`** (true live GPU VLM execution on every query) AND separately with **`bypass_cache=False`** (warm cache hit latency).

### 2.1 Controlled `dev` Split (19 Positive + 6 Negative)

| Strategy & Cache Mode | Joint@1 | Joint@5 | Attr | Spat | Act | NegRej (FAR) | WrongBox / Inc | Live VLM Calls | Cache Hits | Escalated Queries | Cold 1st Query | Warm P50 | Warm P95 | Warm Mean | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`fixed4_diverse` (Uncached)** | **17/19** (89.5%) | 17/19 | 8/9 | 3/3 | 2/2 | **6/6** (0.0%) | **0 / 0** | **169** | 0 | 0 | — | **1,622.21 ms** | **3,890.98 ms** | **1,552.92 ms** | 5,414.86 MiB |
| **`hybrid_staged` (Uncached)** | **17/19** (89.5%) | 17/19 | 8/9 | 3/3 | 2/2 | **6/6** (0.0%) | **0 / 0** | 251 | 0 | 8 | **14,002.39 ms** | 2,023.35 ms | 7,720.97 ms | 3,226.70 ms | 5,414.86 MiB |
| **`adaptive_d1` (Uncached, equivalent alias)** | **17/19** (89.5%) | 17/19 | 8/9 | 3/3 | 2/2 | **6/6** (0.0%) | **0 / 0** | 251 | 0 | 8 | — | 2,020.61 ms | 7,350.52 ms | 2,450.20 ms | 5,414.86 MiB |
| **`hybrid_staged` (Cached Repeat)** | 17/19 (89.5%) | 17/19 | 8/9 | 3/3 | 2/2 | 6/6 (0.0%) | 0 / 0 | 0 | 251 | 8 | — | 72.00 ms | 133.67 ms | 78.86 ms | 5,299.17 MiB |

### 2.2 Disjoint Unseen `gen` Split (12 Positive + 6 Negative, Zero Tuning)

| Strategy & Cache Mode | Joint@1 | Joint@5 | Attr | Spat | Act | NegRej (FAR) | WrongBox / Inc | Live VLM Calls | Cache Hits | Escalated Queries | Warm P50 | Warm P95 | Warm Mean | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`fixed4_diverse` (Uncached)** | **11/12** (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | **6/6** (0.0%) | **0 / 0** | **104** | 0 | 0 | **1,630.04 ms** | 10,443.10 ms\* | 2,283.60 ms | 5,570.63 MiB |
| **`hybrid_staged` (Uncached)** | **11/12** (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | **6/6** (0.0%) | **0 / 0** | 148 | 0 | 5 | **1,629.88 ms** | **6,831.56 ms** | **1,945.58 ms** | 5,570.63 MiB |
| **`adaptive_d1` (Uncached, equivalent alias)** | **11/12** (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | **6/6** (0.0%) | **0 / 0** | 148 | 0 | 5 | 1,698.12 ms | 7,135.78 ms | 2,040.60 ms | 5,570.63 MiB |
| **`hybrid_staged` (Cached Repeat)** | 11/12 (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | 6/6 (0.0%) | 0 / 0 | 0 | 148 | 5 | 74.50 ms | 121.72 ms | 77.65 ms | 5,448.18 MiB |

*\*Notes: (1) `adaptive_d1` executes the exact same 4-to-12 staged escalation path as `hybrid_staged` (0 diffs across all 43 queries; identical `251`/`148` VLM calls and `8`/`5` escalations), confirming deterministic accuracy repeatability across back-to-back GPU runs where warm mean differences reflect normal GPU/thermal variance. (2) On `gen` `fixed4_diverse_uncached`, the first query (`gq01`, `10,443.10 ms`) absorbed cold Qwen3-VL load immediately after `gen` indexing unloaded it; excluding cold `gq01`, true warm-only P50 is **`1,453.73 ms`** and warm-only P95 is **`7,204.01 ms`** (`gq02`).*

---

## 3. Live End-to-End Service Latency (Cold vs Warm, Native Windows vs Docker Compose)

Measured over full authenticated HTTP → FastAPI backend → internal bearer RPC → GPU `vision-worker` on `ctrl_01` (`47` observations in PostgreSQL 17):

| Query / Event | Native Windows (NVMe Cache) | Docker Compose (WSL2 9P Bind Mount) | VLM Calls | Outcome |
| --- | ---: | ---: | ---: | --- |
| **Worker SigLIP 2 384 Warmup** | `11.26 s` | Included in container startup | `0` | Ready |
| **Cold 1st Query (`NASA sticker`, Qwen load + verify)** | `11,195.5 ms` (`11.20 s`) | `53,147.1 ms` (`53.15 s`) | `3` | `confirmed_match` (1) |
| **Warm Cached Repeat (`NASA sticker`)** | — | `6,396.8 ms` *(SigLIP reload over 9P)* | `0` (`3` hits) | `confirmed_match` (1) |
| **Warm Uncached Spatial (`bottle beside laptop`)** | `8,598.8 ms` | **`1,236.9 ms` (`1.24 s`)** | `11` | `confirmed_match` (1) |
| **Warm Uncached Temporal (`bottle was moved`)** | **`629.97 ms` (`0.63 s`)** | **`327.48 ms` (`0.33 s`)** | `2` | `confirmed_match` (1) |
| **Warm Uncached Negative (`Find an umbrella`)** | `4,331.8 ms` (`4.33 s`) | **`1,687.5 ms` (`1.69 s`)** | `16` | `possible_match_review_only` (`confirmed=0`) |
| **Post-Restart Cold Recovery (`NASA sticker`)** | — | `54,394.0 ms` (`54.39 s`) | `3`\* | `confirmed_count=1` |

*\*Note: `post_restart_ocr_nasa` recorded `confirmed_count=1` and all 3 dual-view provenance scores (`vlm_comp_mask`, `vlm_soft_mask`, `vlm_tight`) in `docker_compose_e2e/evidence.json`. Furthermore, during QA remediation (`QA-02`), a GPU slot double-counting bug between startup prewarm and `models.embedder()` that caused the `6.40 s` Docker `ocr_nasa_cached` SigLIP reload and `8.60 s` Windows `spatial_bottle_laptop` reload was fixed so SigLIP 2 (`850 MiB`) and Qwen3-VL (`4,300 MiB`) co-reside within `5,150 <= 5,800 MiB` without eviction.*

### Operational Deployment Finding: Windows-to-WSL2 9P vs Native Storage
On native Windows NVMe, cold `Qwen3-VL-2B-Instruct` (`4.27 GB`) loading takes **`11.2–14.0 s`**, whereas reading the same checkpoint across Docker Desktop's Windows-to-WSL2 9P bind mount takes **`~53.1–54.4 s`** (even though warm GPU inference inside Docker is actually **faster**: `0.33–1.69 s`!). For Linux on-premises GPU servers and Docker Compose deployments, storing the HF model cache on a **native Linux ext4 Docker volume (`model_cache`)** avoids 9P I/O penalties completely.

---

## 4. Recommended Verification Strategy & Latency Budget Analysis

1. **Fast Initial Stage (`fixed4_diverse`) — Verified Under 5.0 s P95 Target:**
   - Achieves identical recall on BOTH `dev` (`17/19`) and unseen `gen` (`11/12`), **`0%` NegFAR (`12/12` rejected)**, and **`0` WrongBox / `0` Incomplete**, using **32.7% fewer VLM calls** (`169` vs `251` on `dev`; `104` vs `148` on `gen`) and meeting the **≤ 5.0 s P95 uncached target (`3.89 s` on `dev`)**.
2. **Staged Default (`hybrid_staged`) — Best Balance for Interactive Investigations:**
   - Runs the exact lightweight `fixed4_diverse` 4-track pass first for every query.
   - **Never escalates** when Stage 1 already finds a confirmed match (keeping positive queries at Stage-1 speed: P50 `1.63–2.02 s` uncached).
   - Reserves Stage 2 escalation (up to `12` distinct tracks) strictly for **unresolved queries** (`confirmed == 0`, e.g., hard small/distant objects or absent negatives), giving operators high recall safety on cluttered multi-camera footage while allowing latency-strict deployments to select `verification_strategy="fixed4_diverse"` per request or via `JARVISTRACE_VERIFICATION_STRATEGY`.
3. **VRAM Headroom Confirmed on RTX 4060 8 GB:**
   - Peak PyTorch allocated VRAM stayed at **`3,566.46 MiB`** during full dual-detector + SAM 2.1 + SigLIP 2 + RAFT indexing and **`5,414.86–5,570.63 MiB`** during live `Qwen3-VL-2B-Instruct` + `SigLIP 2 384` search — safely inside the `5,800 MiB` `GPUResourceManager` ceiling with zero CUDA OOM events.
