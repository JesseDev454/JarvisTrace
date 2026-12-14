# JARVIS Trace — Low-Footprint Startup Procedure (RTX 4060 8 GB VRAM / 40 GB RAM)

**Helper Script:** [`scripts/start_low_footprint.ps1`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/scripts/start_low_footprint.ps1)

---

## 1. Why Host Footprint Management Matters

Measured 30-minute benchmarks on the HP Victus 16 (`RTX 4060 Laptop 8,188 MiB VRAM`, `40 GiB DDR5 RAM`) demonstrated two distinct operating regimes:
- **Contested desktop baseline (`2,465 MiB` VRAM + `29.85 GiB` RAM already occupied):** Leaves only `~5.59 GiB` VRAM and `~10 GiB` RAM, forcing frequent GPU/DDR5 swaps between indexing (`~2.6 GiB`) and `Qwen3-VL-2B` (`~4.06 GiB`) and driving 2-camera runs into `39.29 GiB` (99%) RAM thrashing.
- **Clean low-footprint baseline (`<= 400 MiB` desktop VRAM + `<= 14 GiB` host RAM occupied):** Leaves `>= 7.5 GiB` free VRAM and `>= 25 GiB` free RAM, eliminating WDDM VRAM spills, DDR5 offload thrashing, and pagefile stalls.

---

## 2. Pre-Launch Host Checklist (Non-Destructive)

1. Run the non-destructive footprint audit (lists top RAM consumers and GPU compute processes; never terminates unrelated apps automatically):
   ```powershell
   .\scripts\start_low_footprint.ps1 -PreflightOnly
   ```
2. Before physical camera benchmarks, manually close non-essential desktop applications holding VRAM or multi-gigabyte RAM (e.g., extra browser windows/tabs, Roblox Studio, Blender, video editors, unused IDEs).
3. Target pre-launch headroom before physical capture:
   - **Free GPU VRAM:** `>= 5,600 MiB` (`>= 5.47 GiB`; ideally `>= 7,000 MiB` when desktop GPU apps are closed).
   - **Free Host RAM:** `>= 12.0 GiB` (ideally `>= 20.0 GiB` for 2-camera testing).
4. **If using Docker Desktop (`-Mode Docker`), cap WSL2 memory in `%USERPROFILE%\.wslconfig`:**
   ```ini
   [wsl2]
   memory=10GB
   swap=2GB
   autoMemoryReclaim=gradual
   ```
   After editing `.wslconfig`, apply with `wsl --shutdown` (when no containers are running) and restart Docker Desktop.
5. **If running Native Windows (`-Mode Native`),** stop Docker Desktop entirely unless needed for a lightweight PostgreSQL container (`--memory=2g --cpus=2`), reclaiming `4–8 GiB` of WSL2 VM memory immediately.

---

## 3. Minimal-Footprint Runtime Environment Applied by `start_low_footprint.ps1`

| Variable | Value | Purpose |
|---|---|---|
| `HF_HUB_OFFLINE` / `YOLO_AUTOINSTALL` | `1` / `false` | 100% offline pinned model loading, zero background downloads |
| `JARVISTRACE_ALLOW_CPU_FALLBACK` | `0` | Fail-fast CUDA guard; prevents silent multi-minute CPU VLM stalls |
| `JARVISTRACE_VRAM_HEADROOM_MB` | `512` | Enforces safe WDDM headroom below `8,188 MiB` ceiling |
| `JARVISTRACE_INDEXING_TIER` / `JARVISTRACE_MOTION_SAMPLING` | `tiered_realtime` / `1` | Enables batched SAM 2.1, keyframe GDINO, `4.0 s` motion heartbeat, and furniture proximity gating |
| `JARVISTRACE_WARM_VLM` | `0` (`IndexingFirst`) or `1` (`SearchFirst`) | Avoids holding `4.06 GiB` Qwen3-VL resident during continuous ingest unless search-first latency (`1.46 s`) is prioritized |
| `JARVISTRACE_WORKER_CONCURRENCY` | `1` | Prevents concurrent CUDA contexts from oversubscribing 8 GB VRAM |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Reduces CUDA allocator fragmentation across burst cycles |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | `4` | Prevents CPU thread pools from starving MediaMTX recording or OS I/O |

---

## 4. Launch & Graceful Shutdown Commands

- **Preflight / dry-run check only:**
  ```powershell
  .\scripts\start_low_footprint.ps1 -Mode Native -Profile IndexingFirst -DryRun
  ```
- **Start Native Windows services (lowest RAM footprint):**
  ```powershell
  .\scripts\start_low_footprint.ps1 -Mode Native -Profile IndexingFirst
  ```
- **Start Docker Compose with native Linux ext4 model volumes (`model_cache`, `aux_model_cache`):**
  ```powershell
  .\scripts\start_low_footprint.ps1 -Mode Docker -Profile SearchFirst
  ```
- **Graceful shutdown & VRAM release:**
  ```powershell
  .\scripts\start_low_footprint.ps1 -Mode Native -Stop
  # or: .\scripts\start_low_footprint.ps1 -Mode Docker -Stop
  ```
