# Stage 8.4.4 — Sustained degradation and operating profiles

Baseline `b4a71d4`. Stage 8.4.3 remains a failed sustained release gate. Its recording completeness, authorization, seek, recovery and matched read-pool comparisons are accepted bounded passes. The 8.4.4 workloads preserve both publisher sources, 60-second segmentation, protected media, one worker, the existing YOLO11n batch size and five-FPS detector sampling, recording-local ByteTrack and OpenCLIP configuration.

## Experimental design

| Profile | Workload | Intended comparison |
| --- | --- | --- |
| A | Fixed queue of sixteen finalized 60-second managed clips after two short model primers | Worker service without a recording publisher, investigator API or browser |
| B | One 1080p24 stream for 1,210 seconds with scheduled search, protected requests and production browser investigation | Single-camera sustainability |
| C | Two 1080p24 streams for 490 seconds with the same scheduled investigation cadence | Increased input load with investigation active |
| D | Two 1080p24 streams for 490 seconds with no investigator or availability requests in the measured window | Same capture and conversion workload as C, with investigator contention removed |

C and D are matched diagnosis runs. The original 20-minute dual-camera gate still depends on the Stage 8.4.3 result. D keeps ingest, finalization, the worker and the warm API enabled and measures closure to committed Ready. The harness records successful retrieval probes separately. In A the queue is populated before worker startup to measure worker service.

The workstation was left in its Balanced power plan. The tests use separate disposable PostgreSQL databases and private media, journals and logs. They run consecutively. This is a shared-workstation comparison, with possible ambient drift between runs. Existing Blender MCP, StudioMCP, automation and agent processes were left running.

## Telemetry

- One-second Windows PDH readings cover committed and available memory, disk-backed page-ins, page reads, page-outs, processor frequency and performance, disk latency and queue depth, global context switching and the processor queue. Hard faults can involve executable or mapped-file pages. The system counters cannot identify which process caused them.
- Dedicated NVIDIA readings cover graphics and memory clocks, power state, sampled utilization, observed board memory, reported watts, temperature and the hardware thermal-slowdown flag. The installed driver reports the board power limit unavailable. Windows AC status is observed alongside the process samples. Native CPU temperature and CPU package power-limit telemetry were unavailable through the tested interface.
- Fast task-owned process samples retain working set, private bytes and total page faults. Thread and handle counts are measured with wider process inventory roughly every eight seconds. CPU normalization is relative to every host logical processor. The workload retains actual sample intervals and measured collector CPU and wall overhead.
- One in ten YOLO predictions is paired with CUDA events surrounding the active Ultralytics inference backend and the existing predict wall time. The interval is GPU stream elapsed time, including possible GPU scheduling gaps. It is separate from end-to-end prediction and caller thread CPU, and it does not provide kernel-only duration.
- FFmpeg/OpenCV and embedding/derivative service spans are retained. Per-process sampling can miss short-lived FFmpeg children. The resource summaries cannot assign every subprocess startup delay to a scheduled interval. PostgreSQL request spans and the catalogue comparison address the previously observed 1.217-second refresh case.

The initial short instrumentation attempt used excessive process polling and was stopped during startup/initial publishing. It is preserved separately. The matched sequence uses faster native counters and narrower process polling.

## Isolated-workstation preflight checklist

1. Save ongoing work. Decide which unrelated workloads can be closed or paused manually, including any active Blender render, YouTube encode, browser GPU work or inference process. Let active jobs finish when it is unsafe to interrupt them.
2. Keep the laptop on AC power and record the power plan, GPU model and driver. Use the same power state throughout every matched run.
3. Check Task Manager or Resource Monitor for unrelated CPU/GPU, disk and memory activity. Note active background services separately from rendering, encoding and inference. Capture at least one minute of idle telemetry before lab startup and preserve the process inventory.
4. Confirm the dedicated disposable database, local-only recorder/API ports, authorized source hashes and available disk. Keep the workload roots separate from valuable footage.
5. Repeat the inventory at the midpoint and end. Mark the run shared-host if unrelated heavy work continues, starts, or cannot be identified. An idle process name alone does not prove isolation.

The checklist leaves workstation process control with its operator. Strictly isolated and intentionally active-render comparisons remain pending.

## Single-camera profile

One 1920 × 1080, 24 FPS publisher ran for 1,212.1 seconds measured from launch to exit. The publisher exited normally after reporting 29,040 frames. The 21 live recordings exclude the two warm-up recordings. All 21 reached Ready and had a camera-scoped search result. No active-capture sample had a waiting job. The queue peaked at one after capture and drained completely. Zero scratch payload bytes remained after cleanup.

Closure to first observed search result was 60.61 seconds p95, with a 61.61-second maximum. Warm search was 840 ms p95 over 152 successful requests. The browser reported 51 verified seeks, with 33.33 ms maximum timestamp error, and 51 decoded timeline previews at 931 ms p95. Crop and poster endpoints met the 300 ms target at 293 ms and 271 ms p95. The protected timeline request missed it at 380 ms p95. One complete optical walkthrough passed. Twelve repeat cycles timed out at a click after seek. The browser log records a generic click error and the specific control remains unidentified. The result supports an opt-in capture and indexing lab profile with the full deployment gate still open.

## Dual-camera profile

The matched run with investigation traffic ended with 13 Ready, four queued and one still processing. The queue peaked at eight waiting jobs. The availability probe verified 12 of the Ready recordings through the retrieval API. Its 301.98-second p95 excludes five unfinished jobs and one Ready job whose search availability was unobserved. Mean service was 48.81 seconds per completed full segment. Both original targets, mean service below 30 seconds and closure-to-search p95 no higher than 90 seconds, failed. The short comparison cannot certify the original 20-minute gates. Stage 8.4.3 remains the sustained test of record.

Active capture produced 62 successful warm searches at 1.102 s p95. The protected timeline endpoint had 464 ms p95. No duplicate embedding or derivative keys were found in any profile. All 12 restricted requests across B, C and D returned HTTP 403. Scratch reconciliation left zero payload bytes after each run. AC power status was consistent across all captured process samples.

In that comparison, both MediaMTX feeds started at 18:20:40 WAT and finished about 490 seconds later. The runner recorded FFmpeg exits 27 seconds after MediaMTX stopped recording. The analysis retains both clocks and uses the receiver shutdown time for the active resource windows. There is insufficient evidence to assign the process-exit observation delay to any particular component.

With investigation traffic disabled, 14 jobs reached Ready, three remained queued and one remained in progress. The queue again reached eight waiting jobs. Mean full-segment service improved to 42.26 seconds and still exceeded 30 seconds. Closure to committed Ready was 237.11 seconds p95 for the 14 completed recordings. No search request verified that latency in this arm. Removing investigator requests was insufficient to keep pace with two 60-second feeds. Ambient activity varied between the runs, so the measured difference cannot isolate the effect of investigator traffic precisely.

## Worker-only control and diagnosis

All sixteen worker-only full segments and both primers reached Ready. Mean full-segment service was 39.08 seconds. The two five-minute claim cohorts averaged 39.55 and 38.61 seconds. This exceeded the dual-feed service target even without streaming, browser inspection or the API. Input volume exceeding worker capacity explains recurring dual-camera queue growth. It does not identify the cause of the much steeper Stage 8.4.3 late-run degradation. The full-length single-feed run remained near 50 seconds per segment across the corresponding cohorts. C and D ended before the previous 10–15 minute degradation window.

| Profile | Full-segment mean service | Peak commit | Minimum available RAM | Peak board VRAM | Maximum board temperature | Mean collector CPU per sample |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, worker only | 39.08 s | 24.32 GiB | 21.19 GiB | 809 MiB | 57.03 °C | 118 ms |
| B, single feed with investigation | 50.42 s | 28.67 GiB | 16.33 GiB | 1,693 MiB | 56.34 °C | 244 ms |
| C, dual feed with investigation | 48.81 s | 28.94 GiB | 16.76 GiB | 1,729 MiB | 56.83 °C | 226 ms |
| D, dual feed without investigation | 42.26 s | 27.63 GiB | 19.49 GiB | 1,580 MiB | 57.80 °C | 184 ms |

- **Inference and waiting.** Paired YOLO prediction wall time and CUDA event time averaged 54.9 and 41.8 ms in the first A cohort. First-cohort B, C and D pairs were 69.7/53.2, 72.9/54.9 and 62.9/47.5 ms respectively. Both the stream interval and end-to-end wall time moved. The difference includes preprocessing, scheduling and result handling. The event interval can include scheduling itself, and these measurements cannot isolate kernel execution from GPU waiting.
- **Paging and disk.** Abundant physical headroom persisted. Native counters recorded bursts of disk-backed page input above 1,000 pages/s in 31, 103, 34 and 26 samples respectively, with zero comparable page-output bursts. Read-latency observations above 50 ms occurred 0, 23, 2 and 0 times. Cumulative process faults include soft faults. Persistent paging pressure or disk saturation was not established for these runs, and attribution of the larger Stage 8.4.3 slowdown remains open.
- **Power and scheduling.** Reported CPU frequency medians were 2.23–2.28 GHz. CPU temperature, package power enforcement and the cause of any frequency reduction remain unverified. Sampled GPU board thermal slowdown was inactive in all four arms, and GPU utilization p95 was 33–40%. GPU counters include other consumers of the board. The worker's peak sampled thread count stayed near 50 after startup. The sample series does not show monotonic thread or handle accumulation. Background agents, Docker/WSL, native PostgreSQL and MCP processes were classified where identifiable. Process names alone leave ownership of any separate rendering, encoding or inference activity uncertain.
- **Recording and database contention.** C and D closure-to-receipt p95 was 44.83 s and 14.21 s, and claim waiting p95 was 274.96 s and 193.03 s. Work accumulates before and after the recorder receipt. The database container p95 was 10.38% with investigation and 4.75% without it, in Docker's CPU units. These measurements support investigation of contention and queueing, with temporal drift and differing ambient load limiting causal attribution.
- **Recorder timestamps.** Publisher and remux packet counts matched for all five feed runs. All 57 retained TS and staged MP4 pairs matched their conversion hashes. Each feed had a first-boundary metadata overlap of approximately 0.501–0.506 s, with subsequent boundaries within two frames. The overlap is in absolute capture metadata. Its mechanism and real-camera impact remain unverified. Each retained clip has recording-relative presentation timestamps for seek and observation verification.

The Windows collectors produced 2,687 PDH samples over the active windows. The initial discarded process sampler averaged 1.71 CPU seconds per collection across 53 samples. The final collector used 0.12–0.24 CPU seconds per sample on average. These CPU counts include the runner process and serve as an overhead estimate. The twelve alternate FFmpeg probes measured 40.67 ms median for program startup and version reporting and 172.79 ms for process startup plus a single sought frame decode. The control establishes a startup baseline and leaves the source of long conversion and derivative tail latencies open.

## Catalogue correction

Concurrent protected-media requests could each start the same expired catalogue refresh. First reproducing the issue with a deterministic six-request regression confirmed six database reads for one due refresh. A per-catalogue lock and a second freshness check now share one successful refresh across overlapping requests. Only a successful refresh updates the timestamp. The existing refresh interval and live authorization checks are preserved. The optional pool remains available, and diagnostics can report database-fetch time within catalogue refresh.

The separate real PostgreSQL before/after/after/before control used the same 44 recordings and six four-request bursts per version. It preserved the full roster on every comparison. Database fetches fell from 24 to six, and existing media file checks from 1,056 to 264. Median caller latency fell from 152.9 ms to 128.2 ms in the matched control. This demonstrates removal of redundant fetch and filesystem work. Its relationship to the Stage 8.4.3 1.217-second refresh under sustained load remains unverified.

## Uploaded and previously recorded profile

The ordinary FastAPI upload and one-job worker completed an authorized 12-second prerecorded clip in a dedicated PostgreSQL database. Upload returned HTTP 202, and its missing capture time remained unknown. The queue advanced from Queued to Ready. The cold worker invocation lasted 90.94 seconds on the shared workstation. The scoped production API returned three search candidates from that recording. Playback returned HTTP 206 and bytes matching the source. Restricted access returned HTTP 403. After the investigator's test grant was revoked, the same session received HTTP 403 for both playback and a previously cached timeline preview. This is a bounded pass for the prepared-footage workflow.

The first catalogue invocation missed the repository import path. The first upload preflight rejected a database clone with existing lab users. The corrected controls used the explicit import path and a cleared disposable upload fixture. The archive keeps both initial failures. Ordinary production settings and existing demo data remained untouched.

## Regression checks

- `python -m pytest --import-mode=importlib -q -rs` with `GROUP8_TEST_POSTGRES=1`, a dedicated regression database, the pinned pool package and the legacy prototype on `PYTHONPATH` passed 299 tests and 93 subtests. Three legacy sightings/Chroma fixtures were unavailable. The catalogue regression first failed on the original code as expected.
- `npm.cmd run build` passed the TypeScript and production bundle steps. The existing bundle-size advisory remains.
- `npm.cmd test` passed 62 Chromium and Firefox cases. The two Chromium-only visual and accessibility checks skipped in Firefox as expected. The production-browser optical timeouts above are separate from this suite and remain reproducible evidence.
- `node --check scripts/stage84_browser.mjs`, Python compilation of the changed benchmark modules and `git diff --check` passed.

## Operating decision

| Profile | Decision | Use |
| --- | --- | --- |
| Authorized uploaded or prerecorded MP4 | Bounded pass | Prepare footage before the research demo. This preserves the measured search, evidence access and playback workflow. |
| One 1080p24 stream with 60-second segments | Bounded functional pass with release gate open | Use only as an explicit lab or supervised demonstration profile. The protected timeline target, repeated optical browser checks and first-boundary capture metadata still need operational verification. |
| Two 1080p24 streams with 60-second segments | Fail | Keep automatic indexing experimental. Stage 8.4.3 sustained acceptance remains failed. |

Continuous processing remains disabled during ordinary startup. Keep the accepted Stage 8.4.3 recovery and reconnect evidence with this report. The 8.4.4 captures were uninterrupted tests, with fresh release evidence required for physical cameras. Prioritize semantic retrieval research with prepared footage. Treat the recorder timestamp and protected-playback issues as bounded operational work before broader deployment. Stage 8.5 and Phase 9 require explicit approval.

## Reproduction

Use the same dedicated PostgreSQL service on port 16484 with four fresh fixture databases, the private lab root, authorized 60-second 1080p24 source files named `source-a.mp4` and `source-b.mp4`, and the tested MediaMTX path in `GROUP8_TEST_MEDIAMTX`. The table lists the actual harness invocations in execution order. Replace the bracketed paths with local paths. The comparison retains the optional API read pool in both dual-camera profiles.

| Profile | Dedicated database | Command |
| --- | --- | --- |
| B | `stage844b` | `python -m scripts.stage84_sustained --variant stage844-single --api-read-pool --lab <lab> --weights <yolo11n.pt>` |
| C | `stage844c` | `python -m scripts.stage84_sustained --variant stage844-dual --api-read-pool --lab <lab> --weights <yolo11n.pt>` |
| D | `stage844d` | `python -m scripts.stage84_sustained --variant stage844-dual-quiet --api-read-pool --lab <lab> --weights <yolo11n.pt>` |
| A | `stage844a` | `python -m scripts.stage844_worker_control --lab <lab> --reference-run <stage843-sustained> --weights <yolo11n.pt>` |

The matched runs use the pre-correction catalogue. The fixed-catalogue comparison is a separate control against the existing Stage 8.4.3 recording roster. Keep the worktree and disposable storage distinct from everyday recording storage. The review archive supplies input hashes, complete timings, test output and the implementation patch.

The recording audit matches the terminal FFmpeg publisher frame counts with the journal's verified video packet counts. It also independently hashes the retained TS and staged MP4 and compares both digests to their conversion record. Stage 8.4.3 retains the decoded-frame comparison. The recording-bound browser probe reports successful presentation timings and failed cycles separately.

For the prepared-footage verification, use `python -m scripts.stage844_upload_control <stage-root> <authorized-12-second-mp4>` with the disposable `stage844upload` database. For the catalogue control, save `git show b4a71d4:src/stage12.py` as `outputs/stage844-catalogue-baseline.py`. Put the repository root and pinned pool package on `PYTHONPATH`, select the preserved `stage843run` database and run `python outputs/stage844-catalogue.py <stage-root> outputs/stage844-catalogue-baseline.py`. The control reads the baseline roster. Its process logs contain case counts, caller times and query counts. The renderer and fixed-command FFmpeg control are included with the archive's procedures.
