# Gate B follow-up | 12 December 2026

R&D branch only. Base 85a688b. No held-out footage opened or production changes promoted.

## Controlled comparison

Run tools/gate_b_pair.py B4Idle and then tools/gate_b_pair.py B4Reverse --reverse in the vision environment. Use new run names for repeats. Run python tools/gate_b_compare.py B4Idle B4Reverse outputs/B4/another.json to reproduce [the results](GATE_B_IDLE_COMPARISON.json). Checked twice with identical summary hashes. All four start gates had ten one-second samples, 0–1% GPU utilization and at least 5868 MiB free. These measurements characterize quiet GPU starts on a shared Windows workstation. Docker builds and network transfers ran concurrently.

| Order | Reserve MiB | First query ms | Median of next 12 ms | Max of next 12 ms |
|---|---:|---:|---:|---:|
| Forward 1 | 768 | 27981.64 | 1281.28 | 1759.43 |
| Forward 2 | 256 | 10914.91 | 537.445 | 683.95 |
| Reverse 1 | 256 | 10346.73 | 554.405 | 710.72 |
| Reverse 2 | 768 | 10468.16 | 529.845 | 705.65 |

Each process loaded OpenCLIP and Qwen3-VL-2B-Instruct, scoring five candidates for each of the same 13 previously used development queries. 260 scores total. Ordered accepted recording IDs and window bounds agreed across all four processes. Each had 5/5 first hits, 0/8 negatives returning results, 4647.56 MiB allocated at final snapshot and zero evictions. These are repeated development results. They do not validate generalization or the separate Qwen reranker checkpoint. The first process spent 25.42 s loading models. Other processes spent 9.35–9.86 s. Process-cold runs do not flush OS file caches. Keep 768 MiB headroom given the reversal and no observed eviction benefit.

## Deployment and acquisition

The first Linux backend build failed at npm ci with EBADPLATFORM. Removed the duplicate mandatory Windows binding. Rolldown still pins both native packages as optional platform dependencies at 1.2.9. Windows npm ci --no-audit --no-fund --prefer-offline and npm run build passed with the existing HLS chunk size warning. A separate npm ci --dry-run --no-audit --no-fund --offline --os=linux --cpu=x64 --libc=musl selected the Linux musl binary. The actual Linux Node 22 Alpine stage installed 32 packages in 301.5 seconds and built the production frontend with Vite 8.3.0. Redis 7 Alpine and Caddy 2 Alpine pulled successfully. Backend and GPU worker dependencies are still downloading. The original build.log and compose-followup.err refer to the first Windows-binding failure. Consult rebuild.stdout, rebuild.log and after-build.log/.err for the replacement build and runtime probe. A successful frontend stage alone cannot pass Docker acceptance.

Build backend, mediamtx and vision-worker under Compose project jtgateb384 using deploy/docker-compose.yml with disposable credentials and the model cache. Run python tools/gate_b_compose.py PATH_TO_TEST01. Each run uses a new jtverify project and destroys only its own volumes. Configuration checked with --config-only. Require the final pass event in outputs/gateB/jtverify*/events.jsonl. This exercises core services including Redis, proxy, migration, real RTSP publication, queued job with vision offline, GPU worker, authorization, indexing, accepted search, restart, matched media SHA and revocation. Optional OCR is outside this smoke test. No runtime pass claimed.

The eight model transfers use the original pinned registry. Several HTTPS transfers ended with RemoteProtocolError. Preserve fragments. If no other transfer is running use python tools/gate_b_acquire.py with the R&D root on PYTHONPATH. The downloader resumes ranges, refreshes redirected links, checks revision, size and LFS SHA-256 or Git blob identity before publishing. A transfer report alone does not establish offline inference. No new model promoted. Inspect outputs/B4 for logs, per-model reports and partial failures. Keep existing verified caches intact.

## Checks

- python -m pytest -q tests/test_gate_b_admission.py tests/test_fine_grained_retrieval.py initially 22 passed and 4 PostgreSQL skips. With GROUP8_TEST_POSTGRES=1 and disposable pgvector 0.8.7 PG17 on a dynamic loopback port, 26 passed in 12.81 s. Container removed.
- python -m pytest -q tests/test_gate_b_acquire.py passed 4 tests. Mock transport covers resume, cached file, ignored range, wrong digest and Git blob verification.
- [Shoot sheet](CCTV_SHOOT_SHEET.md) follows [the physical protocol](CCTV_RECORDING_PROTOCOL.md). Verified archive CRC, 21 unique file entries and empty label sheets. Physical evidence, two independent annotations and approved sealed evaluation are still required. No Level 5.
