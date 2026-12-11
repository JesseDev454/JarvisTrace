# JARVIS Trace — Measured Capacity Planning & Commercial Hardware Sizing Report (Section 17)

> **12 December 2026 · current status** 8,188 MiB board shared with other workloads. Full reranking reported zero free CUDA memory during a stalled mixed run. Workload attribution and sustained capacity remain open. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Machine-readable benchmark evidence: [`outputs/rd_benchmarks/r13_capacity_planning.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r13_capacity_planning.json) and [`outputs/rd_benchmarks/r8_r9_hybrid_e2e.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r8_r9_hybrid_e2e.json).

> [!IMPORTANT]
> This report strictly distinguishes **Measured Capacity** (benchmarked directly on the HP Victus 16 / RTX 4060 Laptop GPU) from **Extrapolated Server Sizing** (derived linearly with conservative safety margins for commercial deployments). No camera counts are invented.

## 1. Measured Workload Benchmark (HP Victus 16 — i7-13620H, RTX 4060 Laptop 8 GB, 39.7 GB DDR5)

Workload tested: real 720p (`1280×714`) high-density CCTV footage (`JT-V03.mp4`, averaging **~16.5 detected objects per frame**), running the complete synchronous fine-grained indexing pipeline (`YOLO11s-960` + `OpenCLIP ViT-B-32` across all object crops + `5` frame/2×2 fallback tiles + `OpenCV HSV/Geometry` + JPEG crop persistence + SQLite WAL commits), followed by 15 indexed search queries per profile.

### 1.1 Multi-Stream Throughput & Sustainability Matrix (Measured)

| Streams | Sample Rate | Per-Cam Footage (s) | Wall Time (s) | Effective GPU FPS | Per-Workload Realtime | Aggregate 1-Cam Ratio | Sustainable (`wall <= per_cam`)? | Peak PyTorch VRAM (MiB) | NVML Total VRAM (MiB) | RAM RSS (MiB) | Obs Indexed | Fast Search P50 / P95 (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.5 FPS (2.0 s) | 32.0 | 16.03 | **1.00** | **1.997x** | 1.997x | **YES** | 703.4 | 2,720.4 | 1,550 | 265 | 81.0 / 166.2 |
| 2 | 0.5 FPS (2.0 s) | 32.0 | 33.41 | 0.96 | **0.958x** | 1.915x | **NO** (`backlog grows`) | 703.4 | 2,720.4 | 1,596 | 530 | 163.5 / 201.8 |
| 4 | 0.5 FPS (2.0 s) | 32.0 | 65.36 | 0.98 | **0.490x** | 1.958x | **NO** (`backlog grows`) | 703.4 | 2,720.4 | 1,595 | 1,060 | 281.7 / 633.1 |
| 1 | 1.0 FPS (1.0 s) | 16.0 | 17.94 | 0.89 | **0.892x** | 0.892x | **NO** (`0.89x`) | 703.4 | 2,720.4 | 1,599 | 263 | 68.5 / 134.1 |
| 2 | 1.0 FPS (1.0 s) | 16.0 | 31.04 | 1.03 | **0.515x** | 1.031x | **NO** | 703.4 | 2,720.4 | 1,605 | 526 | 144.7 / 197.3 |
| 4 | 1.0 FPS (1.0 s) | 16.0 | 62.81 | 1.02 | **0.255x** | 1.019x | **NO** | 703.4 | 2,720.4 | 1,582 | 1,052 | 218.1 / 378.6 |
| 1 | 2.0 FPS (0.5 s) | 8.0 | 12.99 | 1.23 | **0.616x** | 0.616x | **NO** | 703.4 | 2,720.4 | 1,606 | 260 | 85.6 / 110.9 |
| 2 | 2.0 FPS (0.5 s) | 8.0 | 29.23 | 1.09 | **0.274x** | 0.547x | **NO** | 703.4 | 2,720.4 | 1,614 | 520 | 154.5 / 183.3 |
| 4 | 2.0 FPS (0.5 s) | 8.0 | 52.22 | 1.23 | **0.153x** | 0.613x | **NO** | 703.4 | 2,720.4 | 1,641 | 1,040 | 249.3 / 506.0 |

### 1.2 Key Measured Findings

1. **Aggregate GPU Indexing Ceiling (RTX 4060 Laptop, Busy Scene, Full Multi-Tile Pipeline):** `~1.00–1.23 full analyzed frames/sec` (each analyzed frame includes `YOLO11s-960` detection + ~16.5 crop embeddings + 5 tile embeddings + HSV analysis + disk persistence).
2. **Maximum Measured Sustainable Live Workload on RTX 4060 Laptop:**
   - **1 busy camera at `0.5 FPS` (2.0 s interval):** Sustainable with **`1.997x` realtime headroom** (`16.03 s` wall for `32.0 s` footage, leaving GPU cycles for interactive `Qwen3-VL-2B` reranked searches).
   - **2 busy cameras at `0.5 FPS`:** **NOT sustainable** in full multi-tile synchronous mode (`33.41 s` wall > `32.0 s` footage = **`0.958x`** realtime, `sustainable_for_requested_streams: false`). To support 2 busy cameras sustainably on an 8 GB laptop GPU, cap sampling at **`0.33 FPS` (3.0 s interval)** or enable motion-change keyframe gating.
   - **4 cameras on 8 GB laptop GPU:** Requires **`0.20–0.25 FPS` (4–5 s interval)** or motion-gated keyframe skipping; attempting `0.5–2.0 FPS` across 4 busy cameras will accumulate unbounded queue backlog unless adaptive workload shedding triggers.
3. **Interactive Search Latency & VRAM Under Load:**
   - Fast indexed retrieval (no VLM): `81–282 ms` P50, `166–633 ms` P95 up to `1,060` observations.
   - Full hybrid retrieval with `Qwen3-VL-2B-Instruct` top-5 reranking (`2,563` observations + `1,010` frame tiles, `r8_r9_hybrid_e2e.json`): **`1,751.8 ms` P50 / `2,279.4 ms` P95 / `2,313.3 ms` P99** (well under the `5.0 s` target), peaking at **`4,881.3 MiB` allocated / `5,132.0 MiB` reserved** (`7,070 MiB / 8,188 MiB` NVML total).
4. **Measured Storage Growth (720p H.264 `JT-V03`):**
   - **Raw CCTV Video:** **`9.26 GB / camera / day`** (~`278 GB / camera` for 30-day retention; 1080p @ 4 Mbps typically reaches ~`43 GB / camera / day`).
   - **Unpruned Fine-Grained Index DB (`0.5 FPS`, 16.5 obs/frame):** **`3.87–4.91 GB / camera / day`** (`7.42–9.14 GB / camera / day` at `1.0 FPS`).
   - **Operational Optimization Note:** Enabling track-level representative-crop deduplication (storing embeddings for best-quality keyframes per stationary track rather than every sampled frame) reduces index DB growth by ~`5x–8x` in typical office/library/hallway scenes.
5. **Network Bandwidth:** ~`0.88 Mbps` average per 720p H.264 stream (`JT-V03`); plan `4–6 Mbps` per 1080p H.264 camera (`16–24 Mbps` for 4 cameras, `64–96 Mbps` for 16 cameras — well within 1 Gbps dedicated camera VLAN).

---

## 2. Extrapolated Commercial Hardware Recommendations (Clearly Distinguished From Measured Laptop Baseline)

> [!NOTE]
> The server tiers below are **engineering extrapolations** derived from the measured `~1.0 FPS` busy-scene throughput on an RTX 4060 Laptop GPU (8 GB, ~45–80 W TGP), factoring in desktop/datacenter GPU compute scaling, VRAM headroom (allowing simultaneous `YOLO + OpenCLIP/SigLIP2 + Qwen3-VL-2B` residency without LRU eviction overhead on >=16 GB GPUs), and 30-day retention. Every deployment must validate actual throughput on site during pilot intake.

| Tier | Target Scope | Recommended Sampling | Recommended GPU | CPU / RAM | Storage (30-Day 1080p + Index) | Network & Architecture |
| --- | --- | --- | --- | --- | --- | --- |
| **Dev / FYP Fallback (Measured)** | **1–2 cameras** | `0.33–0.5 FPS` (2–3 s) | RTX 4060 Laptop 8 GB *(measured)* | i7-13620H / 32–40 GB RAM | 1–2 TB NVMe | Single host native Windows or Docker Compose; LRU eviction required (`5.8 GB` cap) |
| **Small Commercial Pilot (Extrapolated)** | **4–6 cameras** (e.g., library wing, reception + lounge) | `0.33–0.5 FPS` + motion gating | **1× NVIDIA RTX 4060 Ti 16 GB** or **RTX A4000 16 GB** | 8–12 core Xeon/Ryzen / 32 GB ECC/DDR5 | 4 TB NVMe (index/OS) + 8 TB Enterprise HDD RAID-1 (video) | Dedicated Ubuntu 24.04 appliance (`Deployment C`); 16 GB VRAM eliminates VLM eviction latency (`0 s` reload penalty) |
| **Medium Organizational Install (Extrapolated)** | **8–16 cameras** (campus building, retail floor, office hub) | `0.33–0.5 FPS` + track deduplication | **1× NVIDIA L4 (24 GB)** or **RTX 4090 / RTX 5000 Ada (24–32 GB)** | 16 core EPYC/Xeon / 64 GB RAM | 4 TB NVMe RAID-1 (Postgres/pgvector + crops) + 24 TB RAID-5/6 video array | Separate PostgreSQL/pgvector + Redis + `vision-worker` + CPU `ocr-worker` containers; 1 Gbps isolated camera VLAN |
| **Larger Multi-Building Deployment (Extrapolated)** | **24–64 cameras** | `0.25–0.5 FPS` + zone ROI scheduling | **2–4× NVIDIA L4 (24 GB)** or **1–2× L40S (48 GB)** dedicated worker nodes | 32 core / 128 GB RAM + dedicated DB host | Dedicated NVMe vector node + 60–120 TB NAS/SAN | Horizontally sharded `vision-worker` pools pulling from Redis/RQ per camera group; dedicated interactive search GPU so heavy ingestion never adds search jitter |
