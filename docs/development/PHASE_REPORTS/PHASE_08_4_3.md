# Stage 8.4.3 — Sustained workload reverification

Baseline `f362cf9`. The experiment uses two authorized 1920 × 1080 H.264 sources at 24 fps, loopback MediaMTX MPEG-TS capture, trusted completion notices, stream-copy remux, one processing worker and 60-second segmentation. The candidate retains five-FPS YOLO11n batch-1 detection, recording-local ByteTrack, OpenCLIP, protected derivatives, bounded search admission and the existing ingest and publication contracts.

## PostgreSQL preflight

The workstation already had Psycopg, pgvector and PostgreSQL. The connection-pooling package was absent. The lab installed the pinned `psycopg_pool==3.3.3` wheel into a private dependency directory and used the optional API flag `JARVISTRACE_API_READ_POOL=1`. No dependency installation changed the shared project environment. [Psycopg pool contracts](https://www.psycopg.org/psycopg3/docs/api/pool.html)

The API owns one pool per lifespan, with two initial connections and at most four open connections, eight waiting borrowers and a 750 ms checkout deadline. Only public-schema read transactions can use it. Each acquisition checks connection health and sets the transaction-local search path. pgvector registration runs once per physical connection. Check-in resolves the previous transaction and clears session state with `DISCARD ALL`. Prepared statements are disabled for these connections. SQL authorization still runs against the current session and camera configuration on each protected access check. Worker connections, writes, custom schemas, startup and lease fencing use their existing paths.

| Equivalent warm protected request p95 | Direct connections | Read pool |
| --- | ---: | ---: |
| All 36 sampled requests per configuration | 373 ms | 129 ms |
| Timeline | 345 ms | 126 ms |
| Representative crop | 392 ms | 135 ms |
| Poster | 359 ms | 121 ms |

The direct/pool/pool/direct order used the same three concurrent routes, user, recording, timestamps and output bytes. All 72 measured responses returned 200 and corresponding payload SHA-256 values matched. Median client latency fell from 236 ms to 97 ms. This matched warm probe justified retaining the optional pool for the sustained workload. Its p95 figures are preflight measurements.

## Storage budget and staged-file lifecycle

The sustained runner observed 984,447,885,312 bytes free before the run. It budgeted 6,617,705,892 bytes for the expected source, staging, managed and index footprint, above the worker's existing 10 GiB reserve. Separate accounting covers the original MPEG-TS files, staged MP4 files, managed MP4 copies and conversion journal. The workload keeps all originals and staging files for independent verification.

The proposed cleanup policy targets only the derived MP4 staging file. The following checks run under the finalizer's ledger lock before staging becomes eligible.

1. Require the immutable closure and conversion records and a durable accepted receipt for the same key. Check the receipt against the PostgreSQL event, registered managed path, recording ID and expected MP4 digest. Require the managed file to exist and rehash it. Verify the staged MP4 digest and retained TS digest against conversion provenance.
2. Constrain staging and managed paths to their configured distinct private roots. Preserve the original TS, managed copy, committed index, receipts and hold metadata. If a manifest, digest or match is missing, retain the staged file and record the reason.
3. Atomically move only the verified staged MP4 into a private same-volume quarantine and record a cleanup marker. A later policy may remove the quarantined copy after a separate approved grace period. This stage performs no automatic deletion.
4. Before durable acceptance, acknowledgement loss keeps the stage file eligible for idempotent replay. After staging retirement, retained acceptance stops duplicate closure notices at the ledger. If the ledger itself is lost, restore the verified same-digest file from quarantine and reproduce the receipt before treating the staging path as retired.

An eventual original-source retention rule requires its own approval and must respect recording holds. A finalization receipt alone cannot authorize deletion of original or committed footage.

At shutdown the lab retained 1,631,183,504 bytes of TS originals, 1,605,390,428 bytes of staged MP4, 1,605,390,428 bytes of managed MP4, 48,588 bytes of conversion journals and 221,345,965 bytes of persistent index artifacts. The total was 5,063,358,913 bytes (4.72 GiB). The two MP4 totals include separate 12-second seed recordings. Index artifacts can share content-addressed files from repeated input; the measured storage is specific to these sources.

## Sustained capture and service

Both publishers exited normally after reporting 29,040 video frames each. Launch-to-first-exit overlap was 1,209.715 seconds, and each camera recorded 1,210 seconds. All 42 transport segments reached durable ingestion. MediaMTX wrote twenty 60-second segments and a ten-second final segment per camera. There were no stored capture-clock gaps larger than two frame periods. The camera, transport, ingest and processing manifests retain the camera IDs, stream properties, closure and capture times, source/derived digests, job IDs, processing metrics and search availability.

The 483.738-second drain ended with 36 workload recordings Ready and searchable, five queued and one processing. The six unfinished rows were retained in the evidence by camera and ID. The unfinished processing row still held its claim state when the worker stopped. No unavailable item was counted as immediately searchable. The closure-to-search sample measures from the recorder completion hook and includes conversion, managed ingest, queue waiting, publication and observation by the availability probe.

| Camera | Recording IDs unfinished at shutdown |
| --- | --- |
| `stage84-a` | `mtx_823041a1b5403fd0374b9a27fd847939` (processing), `mtx_905c5caa274dd7bca8c36cd2c452342b` and `mtx_081001806db43a5c861983ef9dfa0e20` (queued) |
| `stage84-b` | `mtx_9f1e2c048af8da59c1a2637f0f5f6c52`, `mtx_48baf652f9c857cd1baa7cd7304d9e51` and `mtx_75a97de3dc6de2997dc50202e7de18a9` (queued) |

Mean worker service was 41.90 s across the 36 completed full segments, with 19.24–134.30 s observed. Mean elapsed by claim window was 21.73 s in minutes 0–5, 40.32 s in minutes 5–10, 87.20 s in minutes 10–15, 106.26 s from minute 15 through capture end and 30.84 s during drain. Those windows contained 8, 8, 3, 3 and 14 completed full segments respectively. In the first and fourth windows YOLO averaged 7.34 and 48.12 s, image artifact preparation 5.86 and 24.92 s, and derivative preparation 3.45 and 13.47 s. The data show slowdowns across CPU and inference work. Aggregate CPU and process telemetry cannot establish that any named unrelated project caused them.

Queued-job medians for successive five-minute capture windows were 0, 1, 5 and 13. Peak sampled queue depth was 16. The worker committed 1,260 recording seconds before publisher shutdown and 2,160 by the drain cutoff. Active-window successful search and protected-media tails also rose. A 20-minute matched direct-connection control was outside this stage, so the sustained result cannot establish a causal pool effect.

## Request outcomes

Of 152 scheduled warm searches, 150 returned HTTP 200, one returned a client connection error and one timed out at 20 seconds. Successful-request p95 was 5.408 s. The client failures lacked a response request ID. They are preserved as transport/timeout outcomes. Timeline, crop and poster successful p95s were 2.127 s, 2.256 s and 1.752 s. Range and appearance-history probing each had one timeout. The production browser logged 44 completed historical seeks, 44 visible preview timings, 24 live checks and 11 optical appearance checks, with five cycle failures preserved separately.

In the instrumented API trace, timeline server p95 was 315 ms in the first half and 1,834 ms in the second half. A 2.189-second cached timeline request spent 1.217 seconds in catalogue refresh, with overlapping database spans. Its cache/decode span was about 1.5 ms. This supports investigating the high-load catalogue and database path rather than relaxing authorization or image integrity. Pooling stays optional based on the matched preflight result.

## Ambient resource measurements

| Component | Normalized CPU median / peak | Peak sampled RSS | Attributed GPU dedicated peak |
| --- | ---: | ---: | ---: |
| JarvisTrace worker | 5.10% / 11.19% | 1.87 GiB | 809 MiB |
| JarvisTrace API | 1.02% / 3.20% | 1.28 GiB | 879 MiB |
| Browser workload | 1.13% / 3.87% | 1.58 GiB | No mapped dedicated sample |
| MediaMTX | 0.31% / 0.71% | 223 MiB | No mapped dedicated sample |
| TS finalizer | 0.25% / 1.02% | 82 MiB | No mapped dedicated sample |
| FFmpeg publisher A / B | 0.11% / 0.40% and 0.14% / 0.49% | 30 / 31 MiB | No mapped dedicated sample |
| Blender MCP | 0% / 0% | 230 MiB | No mapped dedicated sample |
| StudioMCP | 0% / 0.01% | 68 MiB | No mapped dedicated sample |
| Other agent hosts | 3.35% / 9.75% | 6.97 GiB | No mapped dedicated sample |

System CPU median and peak were 51.7% and 70.6%. System RAM peaked at 34.59 GiB. NVIDIA board memory peaked at 2,972 MiB, with valid board readings at 61 of 66 capture samples. Board utilization reached 100% at one or more sampled instants. The PostgreSQL container peaked at 13.1% CPU on Docker's separate scale. Shared Docker/WSL and unattributed background runtimes remain in the raw telemetry. Other projects were left running. Strict isolation and deliberate active-render comparisons remain unverified.

## Recovery and authorization

The fault run kept an open TS file outside the journal and recovered a lost completion notice only after verified recorder shutdown. It converted with the API offline, then restarted both processes and recovered the queued row. A second injection removed the local acceptance marker after PostgreSQL committed. Replay returned the original job as a duplicate. After restoring the durable marker and checking all three file digests, the harness moved only the verified 2,734,438-byte staging copy to quarantine. A duplicate closure notice and another finalizer restart still produced one job and retained the original TS and managed MP4.

MediaMTX restart, an abrupt publisher interruption and reconnect delivered three Ready recordings with authorized HTTP 206 playback. The abrupt publisher exposed a progress lower bound of 63 frames and no exact final sent count. A forced worker stop left zero committed partial rows. A replacement worker reclaimed the expired lease and completed the same job on attempt two. All four direct restricted-media requests in the sustained run were 403. Disabling the camera after warming pooled media also returned 403 from Range, timeline, poster and history. Restarting only the labeled benchmark PostgreSQL container produced an HTTP 503 during the outage and HTTP 200 after recovery through the same API process.

Forced shutdown of the sustained stack left 22,017,767 bytes of isolated scratch. The existing owner-aware recovery removed the payloads and left two zero-byte coordination locks. All benchmark originals, managed files and conversion records were retained.

## Independent recording and conversion evidence

The completed audit checked every TS file and MP4 independently with FFprobe packet payload SHA-256, normalized PTS and DTS, stream metadata, packet flags, and on-disk SHA-256 against provenance. It decoded six original transport representatives and six MP4 representatives, one for every distinct complete compressed-track or MP4-file fingerprint. The input fingerprints include the full ordered video packet payload and timing sequence. Every segment mapped to a verified representative. All 58,080 frame hashes matched the expected recorded source sequence and the derived MP4, including the final 240 frames per camera. All 42 segments matched the recorder-relative presentation clock and the conversion ledger. An earlier concurrent direct-decode attempt verified four segments and hit four decoder timeouts before it was stopped. Its raw outcomes are retained.

Stream-copy remux mean was 0.642 s with a 0.764 s p95 and a 9.875 s maximum. Conversion with validation averaged 3.061 s with a 13.408 s p95. Closure to durable ingest acknowledgement was 43.006 s p95, including waiting for the serial finalizer. In a separate fault injection, a forced exit left a 5,726,304-byte unpublished partial. No MP4 was visible until a fresh finalizer completed the same closure marker and produced the benchmark digest.

## Acceptance gates

| Gate | Actual | Decision |
| --- | --- | --- |
| Dual 1080p24 capture for at least 20 minutes | 1,209.715 s overlap, both publishers exited cleanly | PASS |
| Mean full-segment worker service below 30 s | 41.90 s across 36 completed full segments | FAIL |
| Closure to searchable availability at or below 90 s p95 | 598.35 s p95 among the 36 searchable recordings, six unfinished | FAIL |
| Successful warm search p95 at or below 2 s | 5.408 s successful p95, 150 of 152 scheduled requests returned HTTP 200 | FAIL |
| Historical seek error at or below 500 ms | 33.3 ms maximum across 44 completed seeks | PASS |
| Visible timeline preview p95 at or below 1 s | 1.692 s across 44 measured previews | FAIL |
| Warm protected derivative API p95 at or below 300 ms | Timeline 2.127 s, crop 2.256 s and poster 1.752 s | FAIL |
| Sampled GPU memory within 6.5 GiB | 2,972 MiB maximum across 61 successful board samples | PASS |
| Clean-exit recording completeness | 29,040 independently verified frames per feed, 42 equivalent TS-to-MP4 segments | PASS |
| Exact completeness during an abrupt disconnect | Partial recovered and reconnect verified. Final sent count unavailable | INCONCLUSIVE |
| No duplicate committed results | Zero duplicate embedding and derivative keys | PASS |
| No continuously growing processing queue | Queue count grew through capture and six jobs remained at drain cutoff | FAIL |
| No unauthorized media responses | Four scoped direct requests and four post-revocation requests returned 403 | PASS |
| Crash recovery and owned-scratch cleanup | All scoped recovery cases passed. Zero scratch payload bytes after recovery | PASS |

**Stage 8.4.3 sustained acceptance: FAIL.** Recording, permissions and recovery passed, while sustained processing, search and protected playback responsiveness missed their targets. The pooled path remains optional based on the matched preflight result and verified restart behavior. Continuous processing remains off for ordinary startup. Stage 8.5 and Phase 9 remain paused for explicit review.

## Regression and reproduction

- `python -m pytest --import-mode=importlib -q -rs`, with the isolated PostgreSQL regression database, required fixtures, `GROUP8_TEST_POSTGRES=1` and the pinned pool package. The initial concurrent run had 296 passing tests, 93 passing subtests, three legacy fixture skips and one FFmpeg timeline verification failure. After the browser and frame audit concluded, the same backend command passed **297 tests and 93 subtests**, with three expected fixture skips. The two pool-specific tests cover checkout bounds, read-only transactions, schema exclusion, resetting prior session state, pgvector decoding and graceful ASGI shutdown.
- From `frontend`, `npm.cmd run build` passed type checking and the optimized production bundle. The existing HLS bundle-size advisory remains.
- From `frontend`, `npm.cmd test` recorded 61 passes, two expected Firefox skips and one Firefox timeout during a page reload. The separate `npm.cmd test -- --project=firefox -g "distinguishes no indexed footage from a forbidden camera scope"` rerun passed. The initial failures and targeted retry remain separate evidence.
- For the sustained run, use `python -m scripts.stage84_sustained --variant stage843-sustained --api-read-pool --lab <private-lab> --weights <yolo11n.pt>` with the initialized disposable database on port 16484, the two authorized loop files, the pinned dependency and the installed MediaMTX binary. The package contains exact commands, packet comparisons and decoded frame evidence, request traces, charts, the production walkthrough, a changed-file list and the checkpoint patch.

The evidence supports keeping the exercised recorder and recovery candidate isolated. Diagnose the observed worker service degradation and catalogue/database delays before attempting a later release gate. A controlled matched-host benchmark would help determine how much of the long-run variation is attributable to the application process.
