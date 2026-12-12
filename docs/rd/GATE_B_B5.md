# Gate B transfer recovery | 12 December 2026

Continuation of [the quiet GPU and deployment review](GATE_B_B4.md), isolated branch only. Gate B remains open.

## Evidence and recovery

- The first eight-file batch exited with status zero despite eight RemoteProtocolError receipts. At 07:42 WAT the eight partial weight files totalled 497,287,168 of 13,216,464,218 bytes. No checkpoint in this batch qualified for promotion. SAM 2.1, Florence-2, OmDet and OWLv2 increased across consecutive observations. Both SigLIP 2 sizes and both Qwen checkpoints remained queued. This status is a snapshot.
- tools/gate_b_acquire.py now serializes writers per repository revision in the local cache, orders smaller candidates first and publishes receipts atomically. Existing revisions and checksums remain mandatory. Do not launch another batch while the existing processes are active.
- From the worktree run .\.venv-vision\Scripts\python.exe -m tools.gate_b_cache_status to read current bytes and compare final files to the pinned transfer receipts offline. Nonzero means incomplete or invalid. This does not verify inference. Current run logs are outputs/B4/models-followup.log and outputs/B5/recover.log. Earlier JSON errors remain until replaced after retries.
- The Linux image build failed with ReadTimeoutError while downloading PyTorch metadata. The retry uses a shared BuildKit pip cache, 120-second socket timeout and retry settings. Both build definitions passed docker compose -p jtgateb384 -f deploy/docker-compose.yml build --check backend vision-worker. The replacement build reached the CUDA dependency download. Check outputs/B4/after-build.log and after-build.err. A build check is insufficient to establish that either image exists.
- The local follow-up process waits for the build and quiet GPU before invoking tools/gate_b_compose.py on test01.mp4. Require a new run under outputs/gateB/jtverify* with a final pass event after cleanup. The config-only runs do not qualify. If the build or runtime fails, preserve the logs and diagnose the first error. Background commands need the computer awake, Docker Desktop running and a working network. They are not registered as startup services.

## Checks in this follow-up

1. Disposable Compose PostgreSQL and Redis passed before and after restart. Verified pgvector 0.8.7, empty baseline video_recordings and Redis persistence. docker run with caddy:2-alpine and the mounted deploy/Caddyfile passed caddy validate. Local outputs/B5/support.py and support.log. Removed only the disposable resources.
2. python tools/gate_b_linux.py with the local authorized test01.mp4 passed. Two separate 342284-byte segments validated before and after restart, two invalid credential probes returned 401. The receiver is a test sink. See outputs/B5/recorder.log.
3. python -m pytest -q tests/test_gate_b_acquire.py passed six tests, including concurrent access and corrupt receipts/files. No production retrieval or model selection changes. Full Compose runtime, all eight candidate models and physical validation remain outstanding.
