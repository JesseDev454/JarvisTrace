# Stage 8.2 · Model initialization, scheduling and resource optimization

The user accepted Stage 8.1 as a bounded functional pass at `7dbcd6c`. Stage 8.2 preserves normal startup with the continuous worker disabled, the approved appearance and motion system, production retrieval settings, evidence integrity and Stage 7 playback. Stage 8.3 and the sustained Phase 8.4 benchmark remain gated.

## Changes and correctness

- The API can optionally prewarm OpenCLIP in the background. Its authenticated readiness route reports the visual process state. Protected recording access remains available during initialization, and a visual search request receives a truthful warming response. Ordinary startup retains lazy model loading.
- Reviewed-text eligibility now runs before MiniLM. The guarded path retains current provenance, source digest, camera, time and policy rules. An authorized valid text candidate still uses the same MiniLM model, PostgreSQL cosine score and ranking order. The text evidence lookup and scoring use a single read-only repeatable-read snapshot. Visual-only, text-only, hybrid, restricted and empty scopes were exercised in regressions. Readiness describes the model process and exposes no index scope.
- The opted-in worker retains one YOLO detector and OpenCLIP model across jobs. It constructs fresh ByteTrack and BoT-SORT instances per recording and checks that the weights on disk still match the loaded detector. The fixed 640 px and 5 fps configuration is preserved. An explicit worker flag enables weight and encoder preloading. YOLO's first real-frame inference can still initialize predictor resources. The API and worker each keep their own OpenCLIP model and CUDA context.
- Keep one durable processing slot. Admission checks available system RAM, disk and GPU headroom. The worker leaves jobs queued when resources are low. No batch size, detector quality level or retrieval relevance threshold was changed. Separate decode, tracking, verification, embedding, write and transaction metrics were recorded without recording paths or query text in the lifecycle log.
- PostgreSQL lease comparisons use the wall clock. An additive deferred constraint checks the publishing lease again before commit. Regression tests reproduced the expired-lease bug and exercised a transaction that expired after it had staged a successful transition. Ownership, failed heartbeats, competing claims, rollback and duplicate prevention remain covered. The additive migration was applied to the isolated lab.

The [lifecycle diagrams and timestamps](PHASE_08_2_LIFECYCLE.md) describe the state transitions, optional configuration and measurement boundaries.

## Benchmark protocol

Used the same workstation, Stage 8.1 PostgreSQL lab, authorization, fixed weights and query. The benchmark restarted the API and worker across arms, published two concurrent short simulated streams through MediaMTX and submitted a finalized byte-identical segment in each comparison. A matched steady-state arm loaded the search model first and then processed a 60-second segment while sending authorized queries. The laptop's RTX 4060 reported 8,188 MiB visible and 7,956 MiB free at preflight. Stage 8.1 established the CPU, RAM, disk and installed toolchain. Raw runs retain model/process timings, queue wait, resource traces and per-request status. The bounded run supplies no conclusion about sustained deployment.

The preliminary publisher used stream-copy from fragmented files. Both dual-stream derivatives failed the existing CFR gate. The rejected attempt was stopped and its logs were preserved. The next baseline trial picked up one already-queued receipt from that attempt, so its manual queue drain is retained in the raw data and excluded from the matched statistics. The accepted arms use explicit 24 fps publishing with the same settings for both versions.

| Measurement | Stage 8.1 | Stage 8.2 |
| --- | --- | --- |
| API first response | 1,896 ms median, 1,881–1,911 ms, n=2 | 1,366 ms median, 1,342–2,127 ms, n=3 |
| First hybrid result | 32.66 s cold during the short comparison, n=1 | 471–533 ms after readiness, n=2 |
| API startup to observed visual readiness | Lazy loading on the first visual request | 22,966 ms median, 22,386–23,558 ms, n=3 |
| Warm search while a job was active | 483 ms median, 377–675 ms, n=13, p95 675 ms | 476 ms median, 372–598 ms, n=13, p95 598 ms |
| Warm search after processing | 442 ms median, 335–541 ms, n=8 | 402 ms median, 355–535 ms, n=12 |
| Peak sampled board VRAM | 1576 MiB | 1580 MiB |
| Peak sampled system RAM | 18.64 GiB | 18.51 GiB |
| Peak API / worker process tree RSS | 1478 / 1997 MiB | 1433 / 1846 MiB |
| Peak sampled CPU / GPU utilization | 54.0% / 100% | 61.5% / 96% |
| Median queue wait across included jobs | 22.00 s | 22.77 s |

Warm p95 uses nearest-rank order statistics for the matched arms with 13 active requests each. The sample is small enough that these p95 entries equal the observed maxima. The API startup row measures the first responsive session route. Prewarming moves initialization before the first visual request and the optimized worker can wait to claim until its models are loaded. Median queue wait and peak sampled CPU did not fall. No higher worker concurrency or batch-size change was introduced.

Across the three optimized processes, API OpenCLIP initialized once per process (16.69–17.33 s). Worker OpenCLIP initialized once per process (16.25–16.71 s). The optimized worker loaded YOLO once in each of three processes and reused it on all nine jobs following explicit prewarming. Stage 8.1 calls the constructor once per segment, while its OpenCLIP acquisition times show one cold load followed by cache hits. Each segment still initializes independent trackers. CUDA contexts remain process-local and their startup cost is included in the initialization and startup timings.

The optimized jobs used 622 MiB of PyTorch allocated GPU memory and 700 MiB reserved at publication. The sampled board peak included the API and other processes. Post-shutdown board samples returned to 0 MiB in the three benchmark restarts. Disk samples record byte deltas across the workstation and do not attribute every byte to JarvisTrace. Raw data and the resource plot are included.

For the optimized sampler, notification-to-commit acknowledgement took 24.43–48.84 s (n=9), and the first observed Ready took 25.17–49.61 s. This includes interim queueing and a benchmark-injected receipt for each byte-identical control segment. 6 camera-A jobs were also confirmed by an actual search after Ready. Stage 8.1 did not emit the new notification or commit clocks. Optimized publication transactions ranged from 0.70 to 3.80 s. Per-job decode, inference, tracker, source verification, embedding and write timings are in the raw logs.

## Verification and limitations

Two source-digest groups spanning six publication runs matched exactly for persisted 512-dimensional embeddings, sampling offsets, recording-relative evidence, and coverage. The comparison omits the intentionally different recording and event IDs while retaining coordinates and timestamps. The fixed authorized hybrid query preserved the same ordered windows across 75 completed benchmark requests. The disposable PostgreSQL tests also verify that retrying committed samples adds no duplicate rows.

The production Chromium walkthrough received HTTP 503 for visual search during initialization and a working video Range response. The first search after readiness returned a real candidate in 907 ms. The API benchmark met the two-second first-after-readiness and warm p95 targets within this scope. The sampled VRAM peak was below 6.5 GiB. Neither startup-to-ready time nor work completed before readiness is counted in the post-readiness request timing.

A disposable PostgreSQL fixture using the actual cached MiniLM ranked the expected caption first among 2 reviewed candidates. An unassigned camera returned no candidates without invoking the encoder.


- `npm --prefix frontend run build` passed type checking and bundle compilation. The existing HLS bundle-size warning remains.
- `python -m pytest --import-mode=importlib -q -rs` with PostgreSQL and MediaMTX enabled passed 278 tests and 93 subtests. 3 legacy fixture cases skipped. The lease regressions cover expiry during a transaction and expiry after a staged Ready transition when commit had yet to be acknowledged.
- `npm --prefix frontend test` passed 56 tests, in Chromium and Firefox, with two Chromium-only cases skipped in Firefox. The production Chromium walkthrough is separate from the automated suites. Its initial harness used a wrong local fixture path. The corrected run verified warming, playback access and a real result.


Optical pointer selection can still be ambiguous when two observed targets overlap. That remains a narrow usability follow-up. Representative crops, protected media optimization and sustained 1080p multi-camera verification remain in later stages. This candidate remains opt-in and is submitted for explicit user review.
