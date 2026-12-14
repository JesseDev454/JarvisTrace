# JARVIS Trace — Physical-Camera Performance Benchmark Guide (Zero Local FFmpeg Encoding)

**Tool:** [`tools/perf_physical_camera_bench.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/tools/perf_physical_camera_bench.py)
**Target Cameras:** 1 or 2 real IP cameras (e.g., TP-Link Tapo C200 `1920×1080`, `15 fps`, H.264 TCP RTSP `/stream1`)

---

## 1. Why This Benchmark Eliminates Local FFmpeg Software Encoding

During the simulated 2-camera 30-minute test (`sustained_30min_2cam.json`), running two local `ffmpeg -c:v libx264` software encoders on the same Windows laptop alongside PostgreSQL, MediaMTX, FastAPI, and the GPU vision worker drove host RAM to `39.29 / 40 GiB` (99%), causing OS pagefile thrashing and 21 MediaMTX drift resets.

With physical IP cameras, the camera SoC performs H.264 hardware encoding natively. `tools/perf_physical_camera_bench.py` configures MediaMTX to pull each hardware RTSP stream directly (`source: rtsp://...`, `sourceProtocol: tcp`, `recordFormat: fmp4`, `recordSegmentDuration: 20s`) with **zero local FFmpeg encoding processes spawned** (`local_ffmpeg_encoders_spawned == 0`).

---

## 2. Credential Safety & Zero-Leak Controls

- Pass credentials via environment variables (`CAM_ID=env:JARVISTRACE_CAM1_RTSP`) or an untracked local JSON file (`--camera-config`) so passwords never appear in PowerShell history or process listings.
- `redact_rtsp_url()` strips `user:pass@` before writing any log, stdout message, or JSON report.
- The temporary MediaMTX pull config file (`mediamtx_physical.yml`) is deleted automatically in the `finally:` block immediately upon exit or interruption.

---

## 3. Step-by-Step Execution Procedure

### Step 1 — Minimize Host RAM & VRAM Footprint First
Follow [`LOW_FOOTPRINT_STARTUP_GUIDE.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-perf/docs/rd/LOW_FOOTPRINT_STARTUP_GUIDE.md) and run:
```powershell
.\scripts\start_low_footprint.ps1 -PreflightOnly
```
Confirm free host RAM `>= 12.0 GiB` and free GPU VRAM `>= 5,600 MiB` (`>= 5.47 GiB`).

### Step 2 — Dry-Run Validation (No Physical Cameras Required)
```powershell
$py = "C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\.venv-vision\Scripts\python.exe"
$env:PYTHONPATH = "C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\outputs\GateC\deps;C:\Users\hp\Documents\ChatGPT\jarvistrace-perf;C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\scene-search-prototype;C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\outputs\gateB\deps"
& $py -m tools.perf_physical_camera_bench --dry-run `
  --camera CAM-TAPO-1=rtsp://user:pass@192.168.1.50:554/stream1 `
  --out outputs\PerfOpt\physical_camera_dryrun.json
```

### Step 3 — Live 1-Camera or 2-Camera Tapo C200 Benchmark
1. Ensure PostgreSQL 17 (`pgvector`) is running and set `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`.
2. Export physical RTSP stream URLs into session-only environment variables:
   ```powershell
   $env:JARVISTRACE_CAM1_RTSP = "rtsp://<cam_user>:<cam_pass>@<tapo1_ip>:554/stream1"
   # Optional second camera:
   # $env:JARVISTRACE_CAM2_RTSP = "rtsp://<cam_user>:<cam_pass>@<tapo2_ip>:554/stream1"
   ```
3. Run the live benchmark (starts with read-only `ffprobe` codec/resolution/CFR preflight, zero local FFmpeg encoders):
   ```powershell
   & $py -m tools.perf_physical_camera_bench `
     --camera CAM-TAPO-1=env:JARVISTRACE_CAM1_RTSP `
     --duration-s 1800 --segment-duration-s 20 --sample-every-s 2.0 --probe-interval-s 60 `
     --out outputs\PerfOpt\physical_camera_1cam.json
   ```
4. For 2 physical cameras, append `--camera CAM-TAPO-2=env:JARVISTRACE_CAM2_RTSP` and `--out outputs\PerfOpt\physical_camera_2cam.json`.

---

## 4. Acceptance Telemetry Recorded Automatically

Every run records:
- `local_ffmpeg_encoders_spawned` (`0`)
- Read-only `ffprobe` preflight per camera (`codec`, `width`, `height`, `r_frame_rate`, `avg_frame_rate`, `h264_ok`, `cfr_compatible`)
- Host RAM and GPU VRAM before launch and peak during streaming
- `jobs_ready`, `jobs_failed`, `mediamtx_drift_resets`
- `active_index_p50_s`, `active_index_max_s`, `realtime_throughput_ratio`
- Task 6 `max_delay_math_discrepancy_s` (`clock_timestamp()`) and `frame_tile_count_exact_match` (`5×` tiles)
- Live authenticated `search_http_200`, `search_http_503`, and `negative_probes_false_accepts`
