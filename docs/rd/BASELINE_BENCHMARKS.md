# JARVIS Trace — Baseline Benchmarks (Milestone R0)

- **Baseline commit:** `c7de49432bc58e7be47019c0f9f117f21165c63a`
- **Hardware:** HP Victus 16, i7-13620H, RTX 4060 Laptop GPU (8,188 MiB VRAM), 39.7 GB DDR5 RAM, Windows

## 1. Automated Regression Verification (Reproduced in Isolated Worktree)

| Suite | Command | Result |
| --- | --- | --- |
| Frontend TypeScript + Vite Build | `cd frontend; npm.cmd run build` | **PASS** (`tsc --noEmit` + Vite 8.3.0 bundle in 459 ms; `index.js` 334.07 kB, `hls.js` 578.56 kB) |
| Backend Unit & API Tests (no external DB) | `python -m pytest --import-mode=importlib -q -rs` (with built `frontend/dist`) | **271 passed, 0 failed, 31 skipped**, 81 subtests passed (31 skips are opt-in PostgreSQL / legacy live ChromaDB fixtures) |

## 2. Baseline GPU Model Telemetry (Measured Directly on RTX 4060)

| Model | Weights / Snapshot | Load Time | Warmup | Inference Latency (1280×720 / 640×480) | Peak PyTorch VRAM Allocated |
| --- | --- | ---: | ---: | ---: | ---: |
| `YOLO11n` (Ultralytics 8.4.202) | `yolo11n.pt` (`0ebbc80d...`) | 0.088 s | 0.985 s | 35.17 ms / frame | 56.1 MiB |
| `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`) | HF rev `1a25a446...` | 2.434 s | included | 6.71 ms / image, 7.22 ms / text | 599.0 MiB |

## 3. Baseline Retrieval Performance (Recovered from Verified `c7de494` / `open-object-search` Runs)

### 3.1 Six-Clip Combined Reviewed Benchmark (G507 A–C + JT-V01..03, 15 queries = 3 verified positives + 7 observation positives + 5 verified absences)

| Policy | Positive Hit@1 | Positive Hit@5 | Known Relevant Windows Kept | Verified Absent Queries Returning Candidates | False Windows in Top-5 (of 25) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Legacy OpenCLIP ViT-B-32 visual ranking | 5/10 (50%) | 8/10 (80%) | 39/39 | **5/5 (100% FAR)** | 25/25 | Baseline workspace without calibrated rejection |
| Frame-only OpenCLIP (G507 historical 8 pos / 7 neg) | 2/8 (25%) | 4/8 (50%) | — | **7/7 (100% FAR)** | — | Severe small-object loss |
| Equal-weight Frame+Crop RRF (G507 historical) | 3/8 (37.5%) | 6/8 (75%) | — | **7/7 (100% FAR)** | — | Fails negative rejection |
| Frame+Crop RRF + `0.232` cutoff (G507 historical) | 6/8 (75%) | 8/8 (100%) | — | **4/7 (57.1% FAR)** | — | Still fails ≤5% FAR and drops small objects on JT (phone, clock, helmet) |
| Prior experimental SmolVLM2-2.2B crop YES-only filter | 7/10 (70%) | 7/10 (70%) | — | 1/5 (20% FAR) | 1/25 | 323 s wall time (1.80 s/window), 4,643 MiB VRAM; drops helmet & bottle |
| Prior experimental Qwen3-VL-2B blind caption + quote zoom | 3/10 (30%) | 3/10 (30%) | 4/39 in Primary | **0/5 (0% FAR)** in Primary | 0/25 in Primary | 401.5 s wall time; far too slow and overly conservative recall |

### 3.2 Baseline Throughput & Operational Metrics (`Stage 8.4.4`, RTX 4060)

| Profile | Mean 60s 1080p24 Segment Service Time | Warm Search P95 | Peak Board VRAM | Status |
| --- | ---: | ---: | ---: | --- |
| Single 1080p24 feed + investigation | 50.42 s | 0.840 s | 1,693 MiB | Bounded lab pass |
| Dual 1080p24 feed + investigation | 48.81 s (>30 s budget) | 1.102 s | 1,729 MiB | **FAIL** (queue grew to 8 waiting jobs) |
| Worker-only control (16 × 60s clips) | 39.08 s | — | 809 MiB | Exceeds dual-feed 30 s budget |

## 4. Gap Against Acceptance Targets (Section 10)

| Metric | Acceptance Target | Baseline (`c7de494`) | Gap |
| --- | --- | --- | --- |
| Clearly visible category Recall@5 | ≥ 95% | 80% (8/10) | -15 pp |
| Fine-grained attribute Recall@5 | ≥ 85% | Unmeasured / ~30–50% | Missing attribute/OCR/local-feature channels |
| Negative-query FAR | ≤ 5% | **100%** (5/5 baseline) | **-95 pp** (critical blocker) |
| Indexed search P95 latency | ≤ 5.0 s | 0.84–1.10 s (OpenCLIP only); 125–401 s (VLM verifier) | VLM verification must drop from >100 s to <5 s via indexed representations + fast selective reranking |
| Dual-camera sustained indexing | Bounded queue | Unbounded growth on 2×1080p24 | Needs adaptive sampling / batched inference / ONNX-TensorRT |
