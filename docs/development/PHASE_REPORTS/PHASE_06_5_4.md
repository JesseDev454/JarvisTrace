# Stage 6.5.4 — Optical analysis and appearance history

**Decision: implementation and isolated verification complete. Visual approval pending.** Stage 6.5.5 and Phase 7 remain paused. Continuous analysis and tracking remain disabled.

## Production flow

An investigator selects a possible search match and opens the supporting recording. Search keeps the original query, filters, selected match and resume position. The selected preview uses a compact transport and remains beside the ranked list on desktop. The camera workspace offers **Analyze footage**, with actual recording-local observations from the existing authenticated history API. The optical plane fits the decoded video image inside the player, including letterboxed and fullscreen states.

A selectable detection displays geometric brackets, its detected category and the recording-relative sample timestamp. Selecting it reveals the connector and contextual readout using the Balanced 105 ms trace and 235 ms evidence timing. **View appearances** opens the selected track history next to the footage on desktop and below it on smaller screens. The rail shows the first and last samples, a verified representative crop, observed sample intervals, gaps and timestamp jumps. The technical chart plots stored object centers. It draws no inferred path between samples. Movement and interaction estimates stay out of the investigator interface.

Presentation requires browser video-frame metadata and a matching stored sample at millisecond resolution. Seeking and media invalidation hide targets synchronously and remove the evidence reveal. A supported new frame can re-enable the alignment. Incompatible dimensions and unsupported video-frame callbacks suppress targets. A timestamp used to resume playback is separate from the timestamp used to place evidence. Footage remains playable when history or observations are unavailable.

## API and data

- `GET /api/recording-history/{media_id}` retains the existing source-bound recording/track response and the existing camera permission check.
- `GET /api/recording-history/{media_id}/thumbnail/{track_id}` returns a JPEG from the artifact's exact representative frame and bounds. The recording must be accessible, present and hash-verified. The thumbnail decoder validates the representative frame index, time and pixel rectangle against a verified snapshot. Missing or invalid evidence returns 404. An unauthorized scoped request returns 403.
- The existing offline command remains the producer of history artifacts. Point `JARVISTRACE_MOVEMENT_REPORT_ROOT` at a trusted directory of `<media_id>.json` reports. The report must bind the recording ID, camera ID and source digest. One authorized report never establishes continuity beyond its recording.

## Verification

The authorized Chrome run observed 1116 ms for the history response, 278 ms from an observation jump to selectable geometry, 28 ms from selection to the readout becoming observable, and 329 ms to load and decode the representative crop. These single loopback observations include browser driver and scheduling time. They do not measure sustained latency or frame-rate overhead.

Browser canvas captures at source frames 101 and 144 were compared with independent FFmpeg extraction from the hash-matched recording. The expected frame was closer than either adjacent frame in both tests, with mean absolute RGB differences of 1.19 and 1.21 on a 0–255 scale. The evidence bundle contains the decoded frames, neighboring samples and matching timestamps.

The production Chromium test used an isolated PostgreSQL fixture and the actual FastAPI-served bundle. The authorized, indexed Reception clip used the previously recorded analysis, rebound only after checking source bytes, and retained 29 samples in the later backpack track. Search returned actual candidates. The investigator selected the 4–8 s result, opened the recording, sought to the verified observation at 4.208 s, opened appearance history, selected 6.000 s and returned to the same search at 6.000 s. The first and last observations for the selected track were 4.208 s and 9.833 s. Its representative crop came from frame 106 at 4.417 s.

The browser exercised rapid seek, no sample between stored timestamps, play and pause, repeated selection, camera and recording switching, fullscreen, resizing, reduced motion and disabled video-frame callbacks. Seek and switch scenarios removed previous targets. The review includes whole-page production screenshots and reference comparisons at 1920 × 1080, 1440 × 900, 1280 × 720, 768 × 1024 and 390 × 844. Optical comparison uses the approved camera workspace for the shell and the approved appearance screen for its overlay treatment. The production rail has live sample controls and a real representative crop. The reference illustration has more pictorial shortcuts and a different sample label. At 1440 pixels the approved history and production share an approximately 284 px rail, 24 px gutter and media x-position of 340 px. The media begins around y=390 in production versus y=223 in the standalone reference because production retains the camera and recording controls above the video. The measured media heights are about 396 px and 391 px respectively. Exact visual approval remains pending.

The known protected history, crop and recording all returned 403 to a user assigned to the other camera. Anonymous requests returned 401. A properly scoped investigator retrieved the matching history and representative crop. The production Chrome axe scan reported no violations in the selected appearance state. This is an automated accessibility check.

## Automated checks

- `npm --prefix frontend run build` passed baseline and final TypeScript and Vite builds. Vite retained its HLS bundle-size warning.
- `npm --prefix frontend test` with the installed Chrome executable passed 38 cases with two expected skips at baseline, then 42 cases with two expected skips after integration. Chromium ran the phone capture and axe tests once. Firefox covered the other regressions, including the unsupported-frame API fallback.
- `python -m pytest --import-mode=importlib -q -rs` with `GROUP8_TEST_POSTGRES=1`, `GROUP8_TEST_MEDIAMTX` pointing to MediaMTX and `PYTHONPATH` pointing to the prototype directory passed 277 cases and 93 subtests. Three legacy local-artifact-dependent cases were skipped.
- The separate production evidence script exercised actual PostgreSQL, stored tracking observations, the media endpoint, crop generation and the built browser workflow. The fixture runs are independent of the mocked browser tests.

## Retrieval closeout and scope

The preliminary retrieval diagnosis passed and the reserved validation ran. Frozen policy promotion and absent-object rejection failed. Broader retrieval generalization remains inconclusive. The confirmed negatives came directly from the investigator after clip review and sampled-frame recheck. Assisted suggestions did not become ground truth. The exposure is documented in the [research backlog](../../evaluation/RETRIEVAL_RESEARCH_BACKLOG.md). Its manifests, policies, annotation exports and scores remain preserved. Ranked retrieval, detector and tracker algorithms remain unchanged.

The checkpoint contains the optical and appearance UI, protected thumbnail route and tests. It also carries the existing Stage 6.5.3.1 playback-return and empty-scope corrections in the edited frontend files. Other earlier worktree changes were kept separate. No Phase 7 playback overhaul, identity continuity, physical movement claim or camera commissioning is implied.

## Limits

The local capture shows one reviewed recording and one supported backpack fragment. The camera without tracked objects demonstrates a separate empty state. Recorded intervals are spans bounded by stored observations. Visibility can change between samples. A representative crop is on-demand and hashes the recording before decoding. Preview timings and protected crop signals are local observations. Physical mobile testing and sustained concurrent recording/processing performance remain open.
