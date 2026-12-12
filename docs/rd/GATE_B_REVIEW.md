# Gate B review | 12 December 2026

Branch rd/jarvistrace-fine-grained-retrieval. Base 6c72ca3. This is a partial R&D checkpoint. No promotion, final holdout access, visual approval or unconditional Level 5.

## GPU admission and startup

The original correctedFast summary measured 35,884.19 ms first query, including 35,586 ms loading OpenCLIP (99.2%). This was the fast path with reranking disabled. The older 16,299 ms overlapped recovery and lacked spans separating queue, model construction and inference. A slow first response is consistent with those costs, but exact attribution for that run is unavailable.

6cfda21 introduces PostgreSQL session locks shared by the Stage 12 consumer and the fine-grained service. Set JARVISTRACE_FG_BACKEND=postgres in every participating process against the same database. The first key serializes active work. The second signals waiting search demand to polling workers. Admission precedes claiming so busy polls consume no attempts. Legacy retrieval also participates. The authenticated remote worker accepts up to four concurrent callers including waiters and waits up to three seconds for the shared lock after DB setup. Busy callers receive 503 with Retry-After 2. This is admission control, not preemption, a total response deadline, or automatic browser retry. Connection setup and model execution add time. Process-local model residency, other databases, uncoordinated warmers, direct library calls and unrelated applications remain outside this guarantee. Session loss releases the lock. A disconnected model call can continue locally. Do not run multiple independent GPU replicas.

JARVISTRACE_WARM_CLIP=1 moves the first text encoding into worker startup. The recording API has no dependency on vision readiness. The protected health endpoint reports ready, deferred or disabled for warming. No evidence favors preloading a 4,400 MiB VLM on this workstation under current conditions.

## Native ledger

Use the previous handover environment, isolated gateb with loopback PostgreSQL on port 25487, GROUP8_TEST_MEDIAMTX and the same authorized test01.mp4. Logs are under outputs/B3 and raw run folders under outputs/gateB. Commands from this checkout use .venv-vision, PYTHONPATH including this root, scene-search-prototype and outputs/gateB/deps, offline HF and disabled Ultralytics auto-install.

- 46caf864c4 failed the old overlap 200 assertion. Warmup 16.982 s, overlap HTTP 503 after 3,214.44 ms. Recording and later search continued. Kept demo.log.
- 3dfc54ceb7 with explicit busy handling. Real recorder notification and duplicate, offline vision during capture, legacy ready, departed claimant, second lease ready. Job 15223961c7d4fc36c007e9d7e68aae09, video mtx_a7b1b999b00db23f9ceb8aaab3628690. Warmup 36.514 s, index 6.661 s, 25 frame/tile vectors, 41 observations, 14 recording-local tracks. Overlap 503 in 3,134.36 ms, verified Retry-After and explicit retry after readiness 200. Launch to observed ready upper bound 46.04 s including the retry. Warm calls 376.57, 445.38, 415.14, 371.25 ms. Protected playback bytes matched and revoked search/playback were denied. No reranker used in this smoke test. These timings do not demonstrate improved total startup or a sustained SLA.

Run python tools/gate_b_pair.py FreshRunID only on idle hardware. The script creates new copies, checks a common baseline before each reserve, and refuses to pass CPU fallback as CUDA. Ten B3Pair samples found 2,496-2,582 MiB free and 62-75% GPU utilization. Required 5,868 MiB free for the common starting envelope (700 + 4,400 + 768), at most 10% utilization. A later B3Quiet sample had 6,805-6,859 MiB free but GPU activity of 15-55%. Both early idle tests blocked correctly. Retain 768 MiB.

### Resumed idle preflight

B3Idle met the GPU entry gate at 768 MiB. Ten samples recorded 0% activity and 7,956 MiB free. All 13 queries completed on CUDA with 65 scored candidates and the same accepted windows as the mixed pairs. First query 63,279.86 ms, including 49.353 s CLIP load and 12.478 s scorer load. Warm median 1,347.755 ms, maximum 1,792.27 ms. These results include a cold file cache possibility and parallel Docker and network activity. Do not attribute them solely to GPU utilization. The second preflight recorded 6Ã¢â‚¬â€œ45% load and refused the 256 MiB run. Roblox Studio appeared in nvidia-smi. No unrelated processes were stopped. A completely isolated counterbalanced comparison remains open.

### Paired mixed-workload replay

After other workloads released VRAM, python tools/gate_b_pair.py B3Mixed --mixed and the same command with B3Reverse --mixed --reverse ran two counterbalanced pairs in fresh processes. These explicitly retained the 5,868 MiB preflight and allowed background GPU use. Observed pre-run utilization ranged from 10 to 51%. The R9 scorer was Qwen3-VL-2B-Instruct at the existing revision. All four runs used five actual VLM scores per query (65 per run), 13 queries, no evictions and 4,647.56 MiB Torch allocations reported at completion, not peak board memory. Independently compared accepted recording IDs and exact window order. Identical across all four. Five of five positives hit first and none of eight previously used negatives returned accepted results. This also matches the corrected fast diagnostic on those measures. No demonstrated gain from adding the scorer to ordinary search.

| Order | Reserve MiB | First ms | Warm median ms | Warm max ms |
|---|---:|---:|---:|---:|
| First pair A | 768 | 12301.35 | 655.34 | 809.16 |
| First pair B | 256 | 11088.80 | 608.69 | 796.40 |
| Second pair A | 256 | 12208.66 | 684.90 | 919.74 |
| Second pair B | 768 | 11793.25 | 644.90 | 795.27 |

Each warm distribution uses the remaining twelve development queries, not repeated identical text. The faster policy reversed with order. Neither reserve forced eviction. No reason to reduce headroom. See GATE_B_R9_PAIR.json. No unrelated process stopped.

- Run cc5d48e23e on code 7c8a436 used the newly migrated Compose PostgreSQL service and native Windows API/recorder/workers. Job 87a1245728c5d9573bf3cc2bc04d2f08 on video mtx_b6a246b6c2163790c4ca4cb6a0d4ea1a. Warmup 12.835 s, index routine 37.480 s, launch-through-retry upper bound 52.483 s. Overlap 503 in 3.103 s, retry 200 after readiness. Four subsequent warm requests took 337.62, 310.53, 259.39 and 265.32 ms. Byte-matched video and inspected extracted 8.0 s frame show backpack and bottle on desk. Revocation denied both endpoints. An independent SQL check after restarting the database container found one ready job on attempt two, 25 indexed frame/tile vectors, 41 indexed observations and 14 track histories. This is an authorized simulated clip. The recorded scene contains multiple objects.

- Additional f15f660e48 with python tools/gate_b_live.py $clip --rerank ran Stage 12 in a disposable child that exited before vision startup. Actual MediaMTX, native API and vision worker, Compose DB. Recovery search without reranking returned 200 in 1,481.66 ms. CLIP warmup 7.763 s. First authenticated reranked request 6,371.62 ms including 5.37 s scorer load, subsequent calls 657.99, 679.75, 681.74, 721.76 ms. Worker reported five scorer uses, 4,702.59 MiB allocated, zero evictions, 768 MiB reserve. Playback and revocation passed. Reduced external load and different consumer lifetime preclude attributing the faster recovery to scheduling alone.

## Storage and deployment

- python tools/gate_b_vectors.py ran in a rollback-only transaction. Converted 50 frame and 82 observation blobs with matching model ID and valid dimensions. Two scoped top-five distance lists matched exact results under forced HNSW. Frame exact/planner/forced took 0.245/0.350/0.382 ms and observation 0.429/0.353/0.287 ms. Tiny self-query probes cannot establish recall, tie ordering or scale. The natural plans did not use HNSW. No deployment or persistent backfill.
- Expiry removes fine-grained jobs, track events, histories, observations and frames under the recording lock plus its managed crop directory. Holds and dry runs do nothing. A filesystem error can leave cleanup pending. Retry using the same root. Filesystem and SQL are not atomic. No sweep of unknown directories or failed unpublished artifacts.
- Docker Compose config validated. Disposable jtgateb384 postgres backed up with pg_dump -Fc and migrated twice with python -m src.stage10 migrate over 127.0.0.1:25489. SQL verified 0012_fg_runtime and the three runtime relations. No change to group8-postgres.
- Build with docker compose -p jtgateb384 -f deploy/docker-compose.yml build mediamtx. Run python tools/gate_b_linux.py PATH_TO_TEST01. Real Linux MediaMTX 1.21.3 and a separate HTTP test receiver shared loopback. Two real FFmpeg publishes, restart, graceful recorder shutdown, two 401 rejects, two validated 202 completions and no pending files. Forged tokens were tested against the receiver. Native tests exercised actual application authorization.
- Backend listens only on shared loopback with forwarding headers disabled. Proxy publishes only to host loopback. Recorder RTSP stays inside that namespace in normal Compose. The smoke harness alone publishes a temporary host-loopback RTSP port. A replay service uses the existing completion spool. Set JARVISTRACE_HF_HUB to a vetted model-only hub folder with no secrets. Windows/Linux read-only CLIP file hash matched ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6. Linux GPU enumeration passed in the glibc pgvector image. Alpine recorder lacks nvidia-smi. Neither is a vision-container inference test.
- Full backend and vision build exceeded a 180 s transfer budget. The remaining buildx child was stopped during Debian package fetch. On resumption the isolated Compose build was attempted again and stopped during dependency downloads. The Node image layer reached 10.49 of 56.41 MB after 177.4 s. No full-stack container acceptance, authenticated production container RPC, replay service recovery, camera playback or GPU inference claim. Validate those after images build. Preserve native commissioning and keep this branch isolated.


## Reproduction and release decision

In the isolated checkout set GROUP8_TEST_POSTGRES=1 and GROUP8_TEST_MEDIAMTX to the real executable. Use only the disposable database credentials. Keep production secrets and footage out of the review archive.

```powershell
$py = (Resolve-Path ./.venv-vision/Scripts/python.exe).Path
$env:PYTHONPATH = "$PWD;$PWD/scene-search-prototype;$PWD/outputs/gateB/deps"
$env:HF_HUB_OFFLINE = "1"
$env:YOLO_AUTOINSTALL = "false"
& $py -m pytest tests --import-mode=importlib -q -rs
& $py -c "import tools.rd_fault_injection as f; f.OUT_JSON=f.ROOT/'outputs/B3/fault-repeat.json'; f.run_fault_suite()"
& $py tools/gate_b_vectors.py
$env:JARVISTRACE_WARM_CLIP = "1"
& $py -u tools/gate_b_live.py $clip
& $py tools/gate_b_linux.py $clip
Set-Location frontend
npm run build
npm test
```

Use the authorized test01.mp4 for $clip. Browser run used PLAYWRIGHT_CHROMIUM_EXECUTABLE pointing to the existing chromium_headless_shell-1255 chrome-headless-shell.exe. The production build completed with a chunk-size warning. Chromium and Firefox passed 64 checks, two expected browser-specific skips. No UI changes. Backend after adapter correction passed 293 tests and 93 subtests with three legacy skips (missing sightings.db, laptop_test.mp4 and/or chroma_db). Fault harness passed 9/9 before the final priority and adapter amendments. Separate cross-process contention, hold/expiry, scope revocation and negative-token tests supplement the existing suite. Browser results are not an end-to-end Docker exercise. Independent checks here mean separate probes in this session, not an outside auditor.

## Remaining gates

1. Repeat the completed mixed paired 13-query R9 diagnostic on a quiescent GPU. Preserve the same footage, order and reranking options across fresh processes. Compare cold first query, warm distribution, memory, eviction, device placement, rank and absent returns. No threshold tuning or final evaluation.
2. Finish verified transfers and qualify the actual GPU images. Repeat Compose against isolated credentials with populated read-only cache and an authorized publisher inside the recorder namespace. Verify startup ordering, queue drain, unauthorized RPC, remote search, byte-equivalent playback, lease recovery, offline restart and cleanup. Repeat with a lost database session and a genuinely long inference call. A 7-day soak remains open.
3. Use [the physical collection protocol](CCTV_RECORDING_PROTOCOL.md) and tools/gate_b_seal.py. Empty sheets only. No physical evaluation data received or sealed. Independent human annotation and explicit release remain required. Keep organizational, license and visual signoffs open.
4. No detector or retrieval-policy promotion. The small R3 probes measure detection. They do not establish general search precision or absent-object rejection. Main is unchanged.

## CPU development detector results

Four controlled images with 23 boxes, including a 10-box unfamiliar subset. Five previously used CCTV frames only measure proposals and timing. IoU 0.45 for default label matching, 0.40 with the unfamiliar prompt set. CPU only, four Torch threads, mixed workstation load. Each detector loads once. First prediction includes prompt setup. Warm controlled passes reuse prompts. Real frame passes interleave vocabulary changes and are not pure forward-pass costs. No hardware or tuning conclusion.

| Model | TP | FP | FN | Unfamiliar TP / 10 | Load s | First ms | Controlled warm mean ms | CCTV mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo11s-640 | 0 | 0 | 23 | 0 | 0.309 | 486.97 | 234.901 | 282.989 |
| yolo11s-960 | 0 | 2 | 23 | 0 | 0.108 | 793.96 | 500.689 | 530.493 |
| grounding-dino-tiny | 12 | 36 | 11 | 6 | 7.514 | 20780.31 | 20874.839 | 15099.212 |
| yolov8s-worldv2 | 0 | 0 | 23 | 0 | 0.19 | 3567.38 | 133.193 | 3670.108 |
| yoloe-26s-seg | 1 | 0 | 22 | 0 | 0.294 | 1614.7 | 145.752 | 1173.825 |
| yoloe-11s-seg | 0 | 0 | 23 | 0 | 0.149 | 1497.03 | 100.084 | 1190.844 |

Grounding DINO returned 36 false detections alongside 12 true detections. Its 6/10 unfamiliar matches included the power bank, with no correct charger or wallet. Treat these as controlled diagnostics. No evidence here supports a production switch. Earlier B3reference and B3matched attempts were interrupted due to a model name mismatch and unexpected GPU activity. The CPU-only runner now rejects visible CUDA. The first B3world run failed because YOLOWorld exposes get_text_pe but accepts only a single names argument. The corrected adapter uses that public interface for both wrappers. The regression test changes the prompt and restores it.

Run python tools/gate_b_prompted.py FreshID yolo11s-640 yolo11s-960 grounding-dino-tiny yolov8s-worldv2 yoloe-26s-seg yoloe-11s-seg when all dependencies verify. Use an unused name for each subset. The OpenAI CLIP, MobileCLIP and MobileCLIP2 encoders passed pinned SHA checks. Resume unfinished encoders with python tools/gate_b_mobileclip.py when no transfer is active. SigLIP 2 (384/512), OWLv2, OmDet-Turbo, Qwen3-VL Embedding and Reranker, Florence-2 and SAM 2.1 had interrupted transfers. All eight pinned transfers again hit the per-file time limit on resume. Cache fragments were preserved. The R9 Instruct-based scorer is a different checkpoint. No license gates bypassed.


## Handover and review artifacts

- Base 6c72ca3. Engineering 6cfda21 (admission, expiry and vector probe), 44a9c8c (deployment and collection kit), 86edcaa (priority and intake validation), 7c8a436 (verified prompted evaluation), 841571a (paired CUDA and reranked capture). See changed-files.txt and implementation.patch in the review archive.
- Review outputs under outputs/B3 and run subdirectories under outputs/gateB. Separate B3CPU, B3worldFixed, B3y26 and B3y11 JSON files bind the recorded development metrics. B3world records the earlier dispatch error. B3Idle is intentionally incomplete. The two fully scored mixed pairs are B3Mixed and B3Reverse.
- Read-only with respect to main. The temporary databases were stopped after inspection and the recorder probe removed its own disposable volume. The later build retry started Docker Desktop. No manual stop of other projects. Do not include database backups, bearer secrets, partial downloads, model binaries or raw private recordings in a shared report.
- The remaining critical tests are the isolated two-reserve comparison, full Compose application acceptance, and physical evaluation. A software-only pass is still incomplete. No final model decision can be inferred from synthetic controls.
