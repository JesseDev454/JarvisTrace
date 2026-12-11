# JARVIS Trace — Docker Compose Deployment Guide (Deployment B)

> **12 December 2026 · current status** Hold full deployment. On fresh PostgreSQL only, bootstrap.sql creates pgvector and the prerequisite tables. Then migrate through 0012. Only Compose PostgreSQL and a separate GPU passthrough probe ran. The native hook needs a Linux transport and local-only gateway validation. Do not expose the API or worker directly. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Location of Compose bundle: [`deploy/docker-compose.yml`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/deploy/docker-compose.yml).

## 1. Service Topology & GPU Contention Prevention
| Service | Image / Build | GPU Access | Role |
| --- | --- | --- | --- |
| `postgres` | `pgvector/pgvector:pg17` | None | Relational metadata, users/RBAC, sessions, durable job queue, pgvector embeddings |
| `redis` | `redis:7-alpine` (AOF) | None | Persistent bounded job queue & rate-limit/cache backend (`maxmemory 512mb`, `noeviction`) |
| `mediamtx` | `bluenviron/mediamtx:1.21.3` | None | Authorized RTSP ingest, segment recording, loopback HLS proxy (`cctv_lan` + `internal`) |
| `backend` | `deploy/Dockerfile.backend` | None | FastAPI API, Alembic migration runner, production React bundle |
| `vision-worker` | `deploy/Dockerfile.vision-worker` | **Exclusive 1 GPU** | Single-GPU vision indexing & reranking under `JARVISTRACE_VRAM_BUDGET_MB=5800` |
| `ocr-worker` | `deploy/Dockerfile.ocr-worker` | None (CPU ONNX) | Isolated PP-OCRv4 ONNX worker — prevents PyTorch/Paddle CUDA DLL & VRAM contention |
| `proxy` | `caddy:2-alpine` | None | Reverse proxy, security headers (`X-Frame-Options: DENY`, `nosniff`), TLS termination |

> **Critical GPU Contention Rule:** Only `vision-worker` requests the NVIDIA GPU device reservation. Separating `ocr-worker` onto CPU/ONNX and `backend` onto CPU request handling guarantees zero multi-container GPU OOM races on 8 GB VRAM hosts.

## 2. Startup & Verification
1. Copy `deploy/.env.example` to `deploy/.env` and replace `CHANGE_ME_*` placeholders with 32+ character secrets.
2. Pre-populate model cache volume (or mount host `~/.cache/huggingface`) for fully offline runtime (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
3. Launch:
   ```bash
   cd deploy
   docker compose up -d --build
   docker compose ps
   curl -fsS http://127.0.0.1:8770/api/system/health
   ```
4. Validate Compose config syntax without starting containers: `docker compose -f deploy/docker-compose.yml config`.

## 3. Shutdown, Upgrade & Backup
- **Graceful stop:** `docker compose down` (preserves all named persistent volumes `pg_data`, `recordings_data`, `managed_data`, `fg_index_data`, `model_cache`).
- **Rolling upgrade:** Back up `pg_data` first (see `BACKUP_AND_RECOVERY_GUIDE.md`), then `git pull && docker compose up -d --build backend vision-worker ocr-worker` (Alembic runs idempotently on `backend` startup).
- **Windows Host Note:** Requires Docker Desktop with WSL2 backend enabled and NVIDIA CUDA WSL2 driver support. On this audit workstation, Docker Desktop daemon was stopped during the R0–R13 session; Compose configuration was validated structurally and native Windows execution was verified live.
