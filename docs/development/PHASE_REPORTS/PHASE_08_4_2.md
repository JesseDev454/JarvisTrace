# Stage 8.4.2 — Targeted throughput optimization

The worker remains opt-in, with one GPU slot and the existing 60-second segmentation. This stage continues from `6e55e6c`. The failed 20-minute Stage 8.4 report and the Firefox seek correction are preserved. This stage uses the previously recorded 1920 × 1080, 24 fps H.264 sources and an 8 GiB RTX 4060 Laptop GPU.

## Before and after

```mermaid
flowchart TD
  R[Finalized source and CFR receipt] --> T[Before: independent OpenCV tracking decode]
  T --> P[Independent observation checks and derivative decode]
  P --> D[Before: open transaction]
  D --> E[Second OpenCV decode and PNG write/read]
  E --> C[OpenCLIP, atomic publication and Ready]
  R --> S[After: shared OpenCV traversal]
  S --> B[ByteTrack plus bounded RGB batches]
  B --> V[Full-frame vectors and retained lossless artifacts]
  V --> F[Independent FFmpeg derivative and presentation-clock pass]
  F --> H[Verify source digest and prepare immutable results]
  H --> X[Short fenced transaction and Ready]
```

The normal full-frame path uses three complete traversals from receipt instead of four, plus the FFprobe metadata call. The previous additional observation traversal is folded into the independent FFmpeg derivative decode. If derivative rendering fails, exact observation timing still requires independent verification. A contradiction in a successfully completed independent decode blocks publication. The checked segment is immutable and its SHA-256 is checked before processing and again before opening the transaction. Each recording constructs its own ByteTrack. Stored evidence remains tied to that recording and is never interpolated.

The OpenCV pass retrieves the union of 5 fps detection samples and the existing one-second embedding stride. The media frame count, FPS, ordinal sequence and complete required sample set are checked. It keeps at most eight RGB samples, plus compact embeddings and their metadata for publication. Indexed PNG artifacts preserve their lossless pixel representation and content hashes. The independent derivative path uses private low-compression PNG intermediates and writes the same bounded WebP payloads. Its internal stream is disk-backed and capped at 93 selected inputs, even for 120-second segments. The controlled path keeps CPU and GPU calls interleaved inside a single worker. It creates no background batch queue. The production CLIP preprocessing and retrieval settings are unchanged. The optional crop index remains on its existing separate path and was disabled for these comparisons.

## Isolated changes and repeated trials

| Probe | Preserved baseline | Optimized measurements |
| --- | --- | --- |
| Tracker-only wall time (A / B) | 13.42 / 14.26 s with both trackers | 7.72 / 7.25 s with ByteTrack |
| Warmed segment check (A / A / B / B) | 67.48–71.98 s in Stage 8.4.1 | 16.45 / 17.12 / 19.26 / 17.72 s including claim, mean 17.64 s |
| Fenced publishing transaction | 18.639–23.163 s | 0.170–0.215 s, including commit |
| Independent derivative path | 10.16–12.59 s, plus separate observation verification when needed | 2.62–3.09 s |
| OpenCV shared decoding | Separate tracking and full-frame decoding | 1.47–1.67 s measured in shared tracking loop |
| Persistent frame artifact preparation | Encode to disk, reread and preprocess | 4.33–5.97 s including PNG write and RGB conversion |
| OpenCLIP batch path | 2.79–3.04 s, prior instrumentation | 1.48–1.94 s, includes preprocessing and forward pass |
| Production YOLO and ByteTrack | 19–21 s in diagnosis for YOLO | 5.22–6.15 s YOLO and 0.23–0.28 s ByteTrack under current host conditions |

The tracked application reports and representative choices had identical hashes with and without BoT-SORT. A produced 15 application histories and B produced none, so the direct nonempty history comparison comes from A. Phase 5's report builder consumes ByteTrack. The offline Python interface preserves the historical comparison default and the CLI offers `--compare-trackers`. The controlled worker explicitly uses ByteTrack.

Across all four warmed outputs, the 60 full-frame ordinals, relative timestamps and PNG hashes matched the historical rows. Maximum vector element difference was zero. The exact cosine ordering of the same three probes on those stored vectors matched. That check is evidence for the full-frame embedding path. Production API and browser tests exercise the application ranking and playback path separately. The preserved B report used the Stage 8.4.1 transform wrapper label, which is different from the current canonical encoder provenance label. The vectors, artifact hashes, and decoded timings still matched. Protected derivatives matched by slot, time and payload SHA-256. The first optimization trial is retained separately, including the derivative timeout fallback and a harness error while reading pgvector values.

| YOLO batch | Predict time A / B | Evidence outcome |
| --- | --- | --- |
| 1 | 5.76 / 5.47 s | Control, retained |
| 4 | 3.22 / 3.17 s | A history differed. B confidence difference reached 0.181 for compared boxes |
| 8 | 2.37 / 2.23 s | A +6 and B +1 detections. B box difference reached 32.36 px |
| 16 | 2.43 / 2.41 s | A history differed and B added 5 detections |

All four batch sizes selected the same ordinals and timestamps at the original detector model, resolution, confidence and cadence. Category counts and geometry differed at larger sizes, including changes at detector acceptance edges. The measurements do not establish exact threshold-edge equivalence. CPU preparation, PNG encoding and FFmpeg still dominate time outside inference on these runs. Individual CUDA kernel idle times were not instrumented. The old and new worker runs share the two source recordings, but happened at different times with different ambient conditions. Treat the total improvement as a paired workload comparison and the tracker/batch probes as within-session component comparisons. Strict workstation isolation and an active Blender or YouTube comparison remain pending.

## Reconciliation and recovery

A new operator command atomically queues a retry marker for a confirmed-finalized file under the configured recording root. It validates the MediaMTX recording filename, rejects paths outside that root, and passes the payload through the existing authenticated hook and normal validation/idempotency. It acts after a notification was lost before durable receipt and requires independent confirmation that the recorder closed the file. The new marker records the reissue time. It cannot recover the original notification time. There is no scan of open files or automatic inference of closure.

The final database transaction continues to fence Ready publication against lease ownership and wall-clock expiry. Unpublished artifacts do not become searchable without a committed database reference. Only normal lease expiry/retry reclaims abandoned jobs. The standard worker no longer needs a named tracking report directory or a separate materialized verification copy.

## Two-camera MediaMTX smoke

The test published two 1080p24 streams over loopback for 310 seconds. It used a fresh PostgreSQL database, a single GPU worker, FastAPI's production frontend and an investigator account. Two preflight seed recordings were excluded from the 12 workload recordings and their availability statistics. The run started before the final fail-closed mismatch distinction and graceful API shutdown changes. Final regressions and the independent graceful-shutdown probe cover those changes.

| Gate | Measurement | Decision |
| --- | --- | --- |
| Single-slot service | Ten full segments averaged 19.51 s (18.62–20.44 s) | Pass for this short workload |
| Index availability | All 12 segments became searchable. Median 41.48 s and p95 49.01 s from completion notification | Pass |
| Queue behaviour | Sampled waiting depth p95 1, peak 2. Unfinished capture work drained in 55.02 s. No jobs remained queued or processing | Pass for this short workload |
| Warm authenticated search | 38 HTTP 200 responses, p95 0.857 s. One of 39 probes returned HTTP 503 | Latency pass, availability exception retained |
| Production browser | 14/14 historical seeks, p95 error 33.33 ms and completion 24.98 ms. Eight live checks and four optical appearance checks passed | Pass |
| Protected media | Timeline API p95 628 ms, visible browser preview p95 851 ms. Poster p95 280 ms, representative crop p95 331 ms, appearance history p95 601 ms with a 9.45 s maximum | Timeline and crop above the 300 ms provisional media target |
| Recorder continuity | No unregistered or unmatched segments and no gap over the benchmark threshold. Each publisher reported 7,440 packets and each recorder contains 7,439. Every full segment has 1,440 packets | **Fail. Each final segment lost the last frame** |
| GPU budget | Peak board sample 1,693 MiB, below 6.5 GiB | Pass |
| Forced shutdown cleanup | Owned processes and the hook spool cleared. 77 files totaling 21,650,103 bytes remained in the isolated scratch directory | **Fail** |

The final frame comparison independently decoded each tail, matching all 239 frames to the exact original prefix. Both FFmpeg publishers reached a normal end and returned exit code zero. This is a clean publisher-end case. Padding, synthetic frames and inferred timestamps are excluded. The final frame remains absent from the recorded evidence.

The board GPU samples reached 67% utilization. System CPU median/peak was 54.4%/61.7% and total RAM peaked at 21.78 GiB. On a normalized system basis, worker CPU median/peak was 6.90%/12.06%, API 1.09%/1.75%, MediaMTX 0.24%/0.44%, and the two FFmpeg publishers peaked at 0.20% and 0.23%. Worker RSS peaked at 1.89 GiB. Process GPU telemetry peaked at ~809 MiB for the worker and ~815 MiB for the API. PostgreSQL's separate container reported up to 30.63% CPU on Docker's scale and 78.05 MiB. Blender MCP and studio MCP were present with no sampled active CPU or GPU. Other agent hosts used a median 2.71% normalized CPU and peaked at 1.87 GiB RSS. Windows GPU attribution and system totals use different counters. No unrelated process was interrupted. Further process distributions and disk counters are in the raw traces.

The sampled temporary disk peak was about 296 MiB. Shutdown retained 423,397,835 bytes each of test recorder output and managed source evidence, plus 524,777,178 bytes of persistent index artifacts. These are tracked separately from scratch. The worker's shared decode retains existing indexed-frame PNGs, which remain the largest storage cost in this short run.

Six separate CPU/NVDEC probes compared the first 48 decoded 1080p frames, PTS, durations and YUV420P pixel hashes. All matched. CPU elapsed 0.310–0.337 s and CUDA readback 0.999–1.148 s including process startup. This is a short decode-control result. It does not establish full-length speed or hardware resource use under contention. Production keeps CPU decoding and one worker slot.

## Fault and cleanup verification

The fault environment used another disposable PostgreSQL database and an independent MediaMTX instance. It verified a 4.686 s reconnect gap, duplicate completion, receipt recovery through an operator-confirmed spool marker, a worker killed before publication with zero committed embeddings or derivatives, and a restart that reclaimed the expired lease. The killed recording reached Ready on attempt 2 with four embeddings and five derivatives. Backend transaction tests cover rollback when a lease expires at publication. The real fault run also verified API restart, PostgreSQL interruption (503 followed by 200), corrupt or missing derivative fallback, authorization revocation following cache warmup across preview, poster, range and history, and retention with a hold before expiry of disposable media.

Two cached timeline snapshots accounted for 15,868,567 bytes of the forced smoke shutdown residue. Chromium accounted for the other 5,781,536 bytes, with one zero-byte worker lock file. The forced fault shutdown left two cached timeline snapshots totaling 2,340,630 bytes. FastAPI now releases its own timeline snapshots on graceful lifespan shutdown and leaves other cache owners' snapshots alone. A hard process stop cannot execute a lifespan handler. No global scratch deletion was performed.


A separate run with real authorized PostgreSQL footage verified the graceful API path. A protected fallback preview returned HTTP 200, created one private source snapshot, and removed it on application shutdown. The two snapshots from the earlier forced benchmark remained untouched. The test suite also verifies that closing one cache leaves another live cache's snapshot available.

Review of the installed recorder's matching v1.21.3 source identifies the mechanism consistent with the reproduced loss. The fMP4 track keeps the newest sample pending to calculate its decode duration from the next sample. The close method closes the current segment without flushing that track sample. An application hook cannot recover a frame that the recorder omitted. A validated recorder-side fix or format alternative remains open. [MediaMTX v1.21.3 sample handling](https://github.com/bluenviron/mediamtx/blob/v1.21.3/internal/recorder/format_fmp4_track.go#L68-L114) · [MediaMTX v1.21.3 shutdown](https://github.com/bluenviron/mediamtx/blob/v1.21.3/internal/recorder/format_fmp4.go#L925-L929)

## Regression and reproduction

- From the repository root, run the project virtual environment's `python -m pytest --import-mode=importlib -q` with `GROUP8_TEST_POSTGRES=1`, the installed MediaMTX test binary, and `scene-search-prototype` on `PYTHONPATH`. The disposable regression database returned **288 passed, three existing fixture skips, 93 subtests passed**.
- In `frontend`, `npm.cmd run build` passed typecheck and bundle generation. Vite retained its existing large-chunk warning. `npm.cmd test` recorded 62 passes and two expected Firefox skips for Chromium-only phone/screenshot and accessibility checks. Six separate targeted cases passed in Chromium and Firefox, covering fragmented-media seeks, browser clamping and overlapping observation selection.
- The short workload can be reproduced with `python -m scripts.stage84_sustained --variant stage842-smoke --lab <private-lab> --weights <yolo11n.pt>` and a fresh disposable `stage842smoke` database. Both authorized source inputs are documented by digest. Keep the normal-startup continuous-processing flag disabled. The review carries the runner procedures, raw measurements, failed trials, browser captures, walkthrough and patch.
- Measured tool versions include MediaMTX v1.21.3, FFmpeg 9.0.2, Python 3.13.17, Node v24.22.3 and npm 11.19.1. Model, source, preprocessing and artifact provenance are included in the raw comparisons.

## Decision

The targeted throughput and sampled output equivalence pass. The five-minute integration gate **fails on final-frame loss and forced shutdown cleanup**. One warm search error and protected preview latency remain visible in the record. The 20-minute Stage 8.4 result remains failed. Address recorder tail closure and forced-stop scratch ownership before the sustained benchmark. Stage 8.4.3 remains paused for review.
