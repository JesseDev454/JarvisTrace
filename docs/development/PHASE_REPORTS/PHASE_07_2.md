# Stage 7.2 · Advanced Camera Timeline

**Decision** · Accepted by the user as a bounded functional pass at `d7ba79e`. See [Stage 7.3](PHASE_07_3.md) for connected historical investigation. The user approved Stage 7.1 at `b9c7968`. The implementation starts from published baseline `d426083`. Phase 8 remains gated. Continuous processing was left disabled.

## Temporal contract

The chart projects authorized recording metadata onto a UTC axis in the existing camera workspace. Recording and index extents have independent lanes. Adjacent playable intervals leave no gap, and overlapping files remain individually selectable through the recording controls. Missing timestamps make apparent internal gaps unknown. A dated but unavailable recording marks only its intersecting extent unknown. Hollow bands mark known catalogue gaps. The chart establishes the state of the available catalogue at review time.

Search results retain the selected recording identifier and bounded relative window when entering the camera workspace. The observations lane shows verified presentation timestamps as individual ticks. With a track selected, the ticks belong only to that recording-local track. No track continuity is inferred between observations or across recordings.

The solid playhead updates from accepted video-frame presentation events mapped onto the capture clock. The browse cursor is independent. The optical overlay still requires the original dimensions, frame-time alignment and exact source verification when requested. Seeking clears stale evidence immediately. Without browser presentation callbacks, the recording-relative transport works while the absolute presented clock and overlays remain unavailable. Chromium real footage verification reproduced a paused seek where the frame arrived before the seek event, while analysis was closed. The timeline now holds that frame through seek completion and checks it against the active request. Only optical analysis consumes a frame as an overlay source.

## Preview API

`GET /media/{media_id}/timeline-preview?at_ms=<recording-relative milliseconds>` returns `image/jpeg`, `X-Presentation-Seconds` and `X-Preview-Cache`. The timestamp is the decoded frame's media time. Requests must be inside the recording. Empty, changed, or unverifiable sources return 404. Out-of-range inputs return 422, and a busy decoder returns 503. The normal 401 and camera-scope 403 boundaries apply to warm requests.

A pointer or key burst settles for 180 ms before fetching its 500 ms bucket. Movement away or a change of recording/window cancels stale browser work and releases the image URL. Image responses use no-store. At the server, the initial source use hashes and copies it in one pass. Private snapshots are bounded to two recordings and 1 GiB total. Existing snapshots skip rehashing and recopying. Up to 96 JPEGs are held in a process-local cache. Concurrent cold work is serialized, with a 400 ms wait limit and 5 second FFmpeg deadline. The decoder seeks near the requested bucket, checks the presentation timestamp, and scales down to 320 px width for ordinary landscape footage. Session scope and file presence are checked again before delivering cached or newly decoded bytes.

## Independent production verification

- FastAPI served the production bundle on loopback with real PostgreSQL, approved footage and stored backpack observations. Scoped search returned the Study room 00:00–00:04 candidate and placed it in the search window lane. A separate appearance review used the verified backpack frame at 00:04.208.
- Actual camera recordings covered consecutive and overlapping segments, undated capture, plus a known gap between two uploaded, dated segments. Clicking inside the known gap left the recording and playback position in place. The protected preview returned 401 for an unsigned request, 403 outside camera scope, and 403 on the same bucket after access was revoked following a cache hit.
- Independent FFprobe frame enumeration found source indices 96 and 144 at 4.000 and 6.000 seconds. The served JPEGs matched those frames with mean absolute RGB differences of 2.810 and 2.843 on a 255-level scale after scaling. The source frames differ visibly.
- Chromium exercised pointer dwell, keyboard selection, zoom, pan, observation selection and all five viewport widths without horizontal page overflow. Firefox verified keyboard preview, keyboard seek, dismissal and reduced motion on real footage. The Chromium WCAG 2 and 2.1 A/AA axe check for the populated timeline and appearance state reported zero violations. Physical mobile devices were outside this run.
- The reference comparisons keep the original application shell and appearance layout. The chart carries the precise monospaced timestamp, blue coverage and amber observation markers from the Temporal Intelligence reference. It remains below the original recording-local transport, which still works when absolute time is unavailable. The tablet and phone comparisons use the approved appearance design, since the Temporal Intelligence archive provides desktop captures.

## Measurements

| Check | Measured result |
| --- | --- |
| First source copy, decode, and authorized response | 887 ms |
| Existing snapshot, unseen JPEG bucket | 931 ms |
| Nine warmed authenticated responses | 314 ms median, 205–718 ms range |
| Transfer size at two timestamps | 10,608 and 10,790 bytes |
| 26-event Chromium hover bursts | One request each. Three follow-up runs took 846, 1,476 and 1,588 ms. The run overlapping other checks took 4.20 seconds. |
| Chromium timeline seek | Requested 09:30:04.208 UTC, frame callback 09:30:04.166 UTC, 41.3 ms error, 402 ms to verified playhead |
| Firefox timeline keyboard seek | 659 ms to accepted browser presentation callback, within 100 ms of requested position |

The request timings use one local Windows lab and a ten-second source. Individual cache hits were slower under test contention. The verification does not establish a production latency target for concurrent investigators, long-GOP footage, slow disks or remote networks. The first large recording copy remains bounded by size but may spend time on disk I/O. Browser cancellation prevents repeated stale work on the client while an already-started server decode can continue to its deadline. The 500 ms bucket serves a nearby frame, and the caption shows its actual timestamp. The camera time axis stays in UTC. Moving playback across recording boundaries remains Stage 7.3 work.

## Regression commands

- `npm --prefix frontend run build` passed type checking and production compilation with the existing HLS chunk-size warning.
- `python -m pytest --import-mode=importlib -q -rs` with `GROUP8_TEST_POSTGRES=1`, `GROUP8_TEST_MEDIAMTX` pointing to the installed MediaMTX binary, and absolute `scene-search-prototype` in `PYTHONPATH` passed 271 tests and 93 subtests. Three legacy tests skipped for missing external fixtures.
- `npm --prefix frontend test` exercised Chromium and Firefox, including four timeline model cases across the two browsers. The first run passed 52 tests, had two expected Firefox skips, and exceeded the test timeout in the existing Chromium accessibility/capture and Firefox keyboard/account cases. Each timed-out case passed when rerun on its own. Both original and targeted logs are preserved.
- Review automation and raw measurements ship in the ZIP with the screenshots, reference pairs, interaction recording and commit patch. The walkthrough trims setup downtime and accelerates the review recording.

## Changed files

`frontend/src/camera-timeline.tsx`, `timeline-model.ts` and `timeline.css` implement the chart, input and previews. `App.tsx`, `main.tsx`, `recording-time.ts` and `surveillance.tsx` wire the existing catalogue, search context and frame presentation. `src/stage12.py` and `src/timeline_preview.py` serve protected preview frames. `tests/test_stage12.py` and `frontend/tests/e2e/timeline.spec.ts` cover the new behavior. The Stage 7.1 closeout, continuity guides and Stage 7.2 structural specification record the bounded verification and remaining work.
