# Stage 8.1 · Continuous Segment Processing

**Decision** · Bounded functional pass for opt-in operation in the isolated lab. Accepted by the user at `7dbcd6c`. Phase 7 is closed at `24a8b49`. Sustained deployment remains gated.

## Preflight and scope

The existing recorder targets 60 seconds and calls an authenticated completion hook. The API validates CFR H.264 MP4, associates the registered camera, stages an immutable digest-bound copy and creates a PostgreSQL job. The original worker supports visual indexing, lease renewal, retries and optional offline evidence. Automatic detection and tracking, replay of completion receipts through outages, and atomic publication across embeddings and observations were missing. The older indexing path could label a capped prefix complete. Reviewed camera ingestion, Phase 3 tracking, Phase 4 retrieval, Phase 5 movement evidence and Phase 7 playback and authorization reports.

The lab used loopback FastAPI, MediaMTX 1.21.3, FFmpeg 9.0.2 and PostgreSQL 17.12 with pgvector 0.8.7. The hardware check found Windows 11 Pro, Core i7-13620H, 40 GiB installed RAM, about 925 GiB free on C:, and an RTX 4060 Laptop GPU with 8,188 MiB visible in the driver. Before the first runs it reported 7,887 MiB free. A later simultaneous snapshot reported 7,174 MiB free. Torch 2.14.0+cu130 verified CUDA 13.0. Ultralytics 8.4.202 used the local YOLO11n weights identified in the inventory. OpenCLIP 3.3.0 used the existing ViT-B-32 `laion2b_s34b_b79k` model. The additive migration was applied to the isolated lab. Repeatability was verified in disposable regression schemas. The shared demo database was not migrated.

## Implemented behavior

The opt-in worker consumes finalized MediaMTX jobs only. It uses one workstation processing slot and a single durable lease at a time. The optional recorder receipt spool preserves completed notifications through retryable API outages without scanning open MP4 files. The transaction publishes full required frame sampling, the protected observation report, the index watermark and Ready together. The 5 fps detection and ByteTrack/BotSORT configurations are reused. No identity is carried across recordings. Independent decoded timestamps are checked before controlled publication and the existing history API verifies observations on delivery. The production retrieval profiles and thresholds are unchanged.

The approved inventory and processing screens now label capped legacy indexing **Partially indexed**. A finalized recording can play before its index exists. The ordinary API startup left a new job queued in the restart verification. Only a separate explicit worker invocation processed it. See the [lifecycle specification](PHASE_08_1_LIFECYCLE.md) and [Phase 8 plan](PHASE_08_PLAN.md).

## Live smoke and performance

A 62-second single-camera publisher used the authorized Study room sample. With the 60-second target the recorder produced a 60.000-second segment and a 1.958-second tail at 640 × 360, 24 fps. No job appeared while the initial segment remained open. A short two-camera run then published Study room and authorized MEVID G507 material simultaneously. Its finalized segments were each 11.958 seconds at 24 fps. The G507 clip was 1920 × 1072. The hook pointed to a deliberately unavailable listener during that run. The worker replayed both completion receipts through the real API.

| Check | Measured outcome |
| --- | --- |
| Finalized segments published in corrected smoke | 4/4 |
| Finalization to queue, using source modification time as close proxy | 0.54–1.61 s |
| Finalization to searchable commit, same proxy | 5.86–21.53 s |
| 60-second segment ingest rate | Approximately 127 KiB/s, 7,806,193 bytes |
| Worker queue wait in the corrected run | 0.11–20.17 s across the four jobs |
| Search during processing | 24.49 s first request, 0.58 s later request |
| Search after publication | 0.29 s API, 0.86 s browser to listed results in the recorded walkthrough |
| Sampled system resources during the smoke | 74.2% CPU, 19.8 GiB used RAM, 38% GPU use, 1,576 MiB total VRAM peak |
| Separate embedding breakdown, two samples after restart | 4.89 s to initialize the encoder, 0.060 s encoding, 0.013 s writing index rows |
| After managed shutdown | No controlled API or recorder listeners, 83 MiB total VRAM |

Resource samplings are periodic and can miss peaks. Worker tracking reported approximately 1.64 GiB peak RSS for the dual-camera sequence. The launcher process RSS in the generic samples refers to the Windows Python shim. Exact worker details and recorder RSS are in the raw logs. Source consumption grew by approximately 18.4 MB of finalized footage in the corrected four-segment run, with derivative and other machine storage activity logged separately. These results cover one short run at each workload. They do not establish p95 latency, two simultaneous 1080p support, or the sustained backlog and reliability targets.

The production API returned a ranked result with a 206 supporting video range response. The tested Study room recording had 16 recording-local object tracks and 294 source-verified presentation samples. The browser walkthrough followed search → supporting footage → selected backpack observation → appearance history → restored results. The G507 worker completed its own index with zero object observation samples for the reviewed interval. Its Ready status reflects completed processing.

## Failure and recovery evidence

- The initial single-camera run recorded the target-length segment but failed processing because the schema-only test copy lacked the seeded search-settings row. The original failure logs are preserved. After restoring the default row in the isolated database, the worker published both original jobs. The 60-second recovery processed 300 detector samples, inserted 60 embeddings and verified 294 observation times.
- Duplicate completion returned the existing job. An isolated worker with a missing managed file reported Failed with zero embeddings and no observation report. After the file was restored, the first admin retry succeeded and an immediate duplicate retry returned 409.
- A PostgreSQL session was deliberately terminated after writing an uncommitted observation marker. Another session could not read the marker before or after the interruption. An expired lease was simulated on the clock to avoid a 15-minute wait. The replacement worker recovered the same job and published exactly two embeddings and one report. Disposable PostgreSQL regressions also verified rollback after a visual batch and failure after three expired claims.
- Seven job states survived the application restart. Normal startup still left a new recording queued, and the explicit worker published it afterward. A scoped investigator received 403 when requesting another camera's playback, history, preview and search, and when requesting administrator jobs.
- The first walkthrough attempt used pointer selection on overlapping optical targets. Another bracket intercepted the click. The recorded walkthrough used keyboard selection and verified the same real recording. Pointer ambiguity in densely overlapping boxes remains open.

## Regression commands

- `npm --prefix frontend run build` passed type checking and generated the production bundle. The existing HLS bundle-size warning remains.
- `npm --prefix frontend test` passed 56 Chromium and Firefox cases. Firefox skipped two existing Chromium review/accessibility cases.
- `python -m pytest --import-mode=importlib -q -rs` with the opt-in PostgreSQL and MediaMTX variables passed 273 tests and 93 subtests. Three legacy fixture skips remain.
- Baseline browser checks had the same 56 passes and two skips. The initial baseline PostgreSQL attempts used a published Docker port that had changed or was unavailable. Correcting the port yielded 270 passes and one test requiring a copied production bundle. That entry-point case passed on isolated rerun. The report package preserves these logs.

## Files and limits

The implementation adds `src/continuous_segments.py`, migration `0008_continuous_processing` and the worker, tracking, indexing, workspace/API and recorder-hook changes in the patch. The frontend change is confined to truthful status labels. The package includes the lifecycle and Phase 8 plan, PostgreSQL regression cases, resource samples, failure logs, screenshot evidence and the production walkthrough.

The Stage 8.2 was approved to proceed. See [the Stage 8.2 report](PHASE_08_2.md). Recorder-to-spool failures before durable receipt creation, stuck or overfull storage, scheduled derivative cleanup, cold model initialization, broad preview bottlenecks, persistent fullscreen, autonomous multi-camera reliability, and physical commissioning remain limitations. Continuous processing stays off in normal production startup.
