# Stage 8.4 — Sustained multi-camera workload

**Release gate: FAIL.** The run started from Stage 8.3 checkpoint `43fba5f`. Two loopback MediaMTX sources published distinct authorized 1920 × 1080 H.264 streams at 24 fps for 20 minutes 10 seconds. Both publishers exited successfully. The worker used one slot with the existing YOLO11n sampling, detector resolution, OpenCLIP profile, PTS verification and fenced atomic publication. Normal startup still leaves continuous processing disabled.

## Acceptance evidence

| Gate | Result | Evidence |
| --- | --- | --- |
| Two 1080p sources for at least 20 minutes | PASS | 1,210.042 seconds of publisher progress per camera with monotonic progress. |
| Registered files and durable jobs | PASS | 42 segments, 21 per camera. Two primer recordings are excluded. All 42 match finalized files and managed copies. |
| No unexplained loss | FAIL | Both publishers reported 29,040 video packets. Both recorders wrote 29,039. Each camera had 20 complete 1,440-packet segments and a 239-packet tail. No internal wall-clock gap exceeded two 24 fps intervals. The decoded-frame audit matched all 239 final-segment frames to the expected source prefix. The missing frame is the final source frame for each camera. Without a transport trace, responsibility for the missing final frame remains unresolved. |
| Sustained processing, no growing backlog | FAIL | 10 segments ready at capture end. A subsequent snapshot showed 31 queued and one active. At cutoff after 485.1 seconds of drain, 16 were ready, 25 queued and one still marked processing when its worker stopped. |
| Time until searchable, p95 ≤90 s | FAIL | 16 externally observed completions, median 712.1 s, p95 and maximum 1,206.0 s. The other 26 are censored and excluded from successful latency summaries. |
| Warm search, p95 ≤2 s | FAIL | 152 successful requests. Median 1.413 s, p95 3.226 s, maximum 4.232 s. |
| Warm protected derivative API, p95 ≤300 ms | FAIL | Timeline 1.683 s over 67 requests, crop 2.013 s over 31, poster 1.706 s over 66, search image 1.440 s over 51. |
| Browser visible preview, p95 ≤1 s | FAIL | 43 decoded preview samples, p95 1.551 s. One browser cycle timed out separately. Three history requests timed out. |
| Historical seek error ≤0.5 s for supported cases | PASS within measured scope | 43 Chromium seeks, maximum 33.3 ms. Firefox bounded verification below. |
| Board VRAM ≤6.5 GiB | PASS within sampled scope | NVIDIA peak 1,721 MiB. |
| No duplicate or unauthorized results | PASS within measured scope | Zero duplicate committed derivatives or embeddings. Scope, warmed-cache revocation, anonymous sessions, session expiry and camera disable returned the expected denials. |
| Cleanup after shutdown | FAIL | No owned worker or recorder remained, but 12 scratch files totaling 16,475,258 bytes remained after the sustained stop. The fault workload recorded another 2,340,630 bytes of scratch. Retained original recordings, managed media and index artifacts are recorded separately. |

## Workload attribution

The sustained host trace includes 63 CPU and RAM snapshots at an actual median interval of 17.9 seconds, p95 25.2 seconds and maximum 81.6 seconds. Of these, 61 include board readings and 51 have matched per-PID GPU counter records. Windows GPU-provider errors are retained. Per-process GPU counters are engine-local and can cover more than one adapter. Short-lived FFmpeg child CPU cannot be inferred when the process falls between snapshots. OS idle accounting polluted the original catch-all CPU bucket. Use the named process groups, separate physical system counters, and the explicitly estimated residual. The repeat harness excludes PID 0 from process CPU data and records GPU counter interruptions.

| Sampled process or group | Median CPU share of host | Peak working set |
| --- | ---: | ---: |
| JarvisTrace worker | 3.74% | 1.67 GiB |
| JarvisTrace API | 1.98% | 1.38 GiB |
| Controlled browser | 1.34% | 1.65 GiB |
| MediaMTX | 0.31% | 0.12 GiB |
| FFmpeg publisher A / B | 0.15% / 0.17% | about 0.03 GiB each |
| Agent hosts | 2.73% | 3.29 GiB |
| Shared Docker / WSL | 3.24% | 1.78 GiB |
| Blender MCP / StudioMCP | 0% measured | 0.12 / 0.05 GiB |

Docker provides separate PostgreSQL container CPU, memory and I/O. The Windows shared Docker working set cannot be assigned to one container. Whole-host CPU p95 was 44.8%, RAM peak 25.29 GiB, and physical write peak 15.34 MiB/s. Database size at last sample was 19,928,755 bytes including 6,160,384 bytes for protected derivatives. Worker CUDA allocations at successful publication were 652,248,576 bytes and 734,003,200 bytes reserved. GPU thermal slowdown was inactive in all 61 board samples with a reading. No sustained active Blender render or YouTube encode was verified. Agent hosts remained active. A fully isolated comparison and deliberate active-render comparison remain pending. No unrelated workloads were suspended.

## Playback and recovery

Firefox could return a partial fragmented MP4 duration and clamp a requested seek to the available fragment. The player now bounds its request against finalized catalogue duration, waits for the browser to discover sufficient duration, and retries the pending target. It suppresses the verified presentation clock and optical evidence on a native clamp. At a requested 5.600 s, Firefox browser pixels matched the independent FFmpeg frame at 5.583322 s on the tested recording, including a seek initiated during playback. Firefox reported callback time 5.600 s and could finish the retry paused. The Chromium browser trace separately verifies supported seeks. The correction preserves the approved workspace and recording evidence semantics.

Controlled faults verified camera reconnect with a 4.677-second deliberate gap, duplicate receipt returning the original job, killed-worker rollback, expired lease retry, API restart, PostgreSQL interruption and recovery, missing or corrupt derivative fallback, disabled-camera access, and held/expired disposable recording cleanup. A completion event lost before any durable receipt still required operator redelivery. Preserve the fault result as a failure independent of uninterrupted capture.

## Regression and capture artifacts

- The PostgreSQL-enabled backend suite passed 282 tests and 93 subtests, with three skips. The production build passed typecheck and Vite.
- The full Chromium and Firefox browser run recorded 61 passes, two skips and one Firefox timeout during screenshot capture after the gap assertions. The focused Firefox rerun of the same test passed. Both fragmented-MP4 seek regressions passed in both browsers. The original full run and focused retry remain separate.
- The review ZIP includes raw timestamped telemetry, the partial-queue manifest, independent frame samples, a production walkthrough, a separate connected search walkthrough captured during drain, and the patch.

The aborted chat left the report and Git checkpoint unfinished. Recovery found the raw ambient and fault traces, full test logs, pixel comparisons, and production browser captures. It did not find an isolated sustained run or a network packet trace. The original failed setup and browser trial remain in the archive.

See the [benchmark protocol](PHASE_08_4_PROTOCOL.md) for inputs and methodology and the [throughput diagnosis](PHASE_08_4_1.md) for the short worker profile. Stage 8.5 remains paused.
