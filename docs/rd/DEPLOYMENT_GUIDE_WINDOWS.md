# JARVIS Trace — Native Windows Deployment Guide (Deployment A)

> **12 December 2026 · current status** Use an isolated migrated database, managed storage and a unique private service token. Pass -StartVisionWorker -EnableFineGrained explicitly and provide the MediaMTX binary and hook token. Run the standard Stage 12 consumer separately for legacy indexing. The live harness exercised native processes directly, not unattended service installation. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Target hardware: HP Victus 16 (Intel Core i7-13620H, NVIDIA RTX 4060 Laptop GPU 8 GB VRAM, 40 GB DDR5 RAM, NVMe SSD, Windows 10/11). Retained as the primary reliable fallback for academic demonstrations and single-workstation pilots.

## 1. Prerequisites
- Python 3.12 / 3.13 with CUDA-enabled PyTorch (`torch.cuda.is_available() == True`).
- Node.js 20+ and npm.
- FFmpeg & FFprobe available on `PATH`.
- MediaMTX v1.21.3+ (`mediamtx.exe`) for live RTSP/HLS camera simulation or authorized IP streams.
- PostgreSQL 17/18 with `pgvector` extension (local service or Docker container).

## 2. Reproducible Installation
From the repository root (`C:\Users\hp\Documents\ChatGPT\jarvistrace-rd`):
```powershell
.\deploy\windows\install_windows.ps1
```
For strictly offline reinstallation using pre-cached models and wheels:
```powershell
.\deploy\windows\install_windows.ps1 -OfflineOnly
```

## 3. Environment Configuration & Model Acquisition
1. Copy `scene-search-prototype/.env.example` (or `deploy/.env.example`) to `scene-search-prototype/.env`.
2. Populate unique random values for `DB_PASSWORD` and `JARVISTRACE_MEDIAMTX_TOKEN` (never commit `.env` to Git).
3. Acquire pinned model checkpoints and verify SHA-256 digests:
   ```powershell
   .\.venv-vision\Scripts\python.exe scripts\download_models.py --only yolo11n yolo11s openclip-vit-b-32-laion2b qwen3-vl-2b-instruct
   ```
4. Apply PostgreSQL migrations (`0001` through `0011_fine_grained_retrieval`):
   ```powershell
   .\.venv-vision\Scripts\python.exe -m src.stage10 migrate
   ```

## 4. Service Startup, Health Check & Offline Operation
```powershell
# Start API (+ optional MediaMTX) in strict offline mode (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)
.\deploy\windows\start_jarvistrace.ps1 -Port 8770 -MediaMTXPath "C:\Users\hp\Downloads\mediamtx_v1.21.3_windows_amd64\mediamtx.exe"

# Verify health, GPU VRAM budget, disk headroom, and index stats
Invoke-RestMethod http://127.0.0.1:8770/api/system/health | ConvertTo-Json -Depth 5
```

## 5. Graceful Shutdown & Restart Recovery
```powershell
.\deploy\windows\stop_jarvistrace.ps1
```
- SQLite fine-grained index uses WAL mode (`PRAGMA journal_mode=WAL`) and idempotent upserts keyed by deterministic observation IDs.
- PostgreSQL indexing worker uses 15-minute leases with 60-second heartbeats and commit-time lease fencing; interrupted jobs reclaim cleanly after restart without duplicate embeddings or lost observations.
- Scratch directories (`src/owned_scratch.py`) are reconciled automatically on API and worker startup.
