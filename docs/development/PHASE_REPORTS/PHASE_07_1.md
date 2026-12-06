# Phase 7.1 — Playback correctness and temporal foundations

## Decision

Stage 6.5.5 is approved and Phase 6 frontend integration is closed at 80ebb87. Stage 7.1 passed the bounded acceptance tests and is ready for review. Stage 7.2 and Phase 8 remain paused. Continuous processing stayed disabled and the workspace retrieval configuration remained unchanged.

See the [Phase 7 implementation plan](PHASE_07_PLAN.md) and [temporal model](../PHASE_07_TEMPORAL_MODEL.md).

## Preflight and corrections

- Audited the approved appearance reference and Balanced motion, Phase 2 recording and gap evidence, Phase 4 search windows, Phase 5 recording-local observations and Phase 6 playback. The checked-in MediaMTX profile uses 60-second segments and one-second parts. Its hook associates the authenticated path with an enabled camera and derives capture time from the UTC segment name. Recorded duration, indexed extent and browser duration can have different endpoints.
- The former representative-image verifier used OpenCV's ordinal position and nominal FPS as a proxy for time. The replacement decodes the stored frame and reads its actual presentation time in the same FFmpeg operation that produces the image. History loads verify source-bound observation times before exposing them to the optical player. A VFR derivative reproduced the ordinal-time mismatch. Ingest returned 422 with its constant-rate requirement and left the invalid clip outside the recording library. A controlled legacy evidence test verified the exact VFR ordinal and timestamp pair and rejected the nominal-time pair.
- Search gap logic previously filled missing indexed coverage with recording duration. Recorded and indexed coverage now use separate interval rules. The library reports known gaps between available dated recordings, and search reports gaps in indexed extent. Overlaps merge only for coverage. Consecutive clip endpoints remain valid and undated recordings supply no absolute interval. Search-preview controls use bounded recording-relative windows.
- Presented-frame callbacks formerly accepted a late callback as soon as the video left the seeking state, without correlating it to the pending target. The viewer now rejects callbacks that disagree with the active seek and playhead. It uses source-verified timestamps for optical targets and clears stale overlay state synchronously on seeking. A browser that cannot report presented-frame metadata still plays footage with optical targets suppressed.

## Real recording verification

The authorization and playback checks used the isolated PostgreSQL and FastAPI integration workspace at migration head 0007_camera_configuration. The original authorized study clip, a rejected VFR derivative, and bounded CFR segments derived from that study clip supplied independent cases. The CFR segments used known simulated capture times and were deliberately left unindexed. The recorded coverage disclosure reported a single gap from 12:00:05 to 12:00:15 UTC. The overlapping portion and the undated recording contributed no false gap coverage. A separate pair of visually distinct consecutive clips met at 13:00:02 UTC. Manual selection played the second clip at its own zero position and both frames matched the expected file by pixel comparison.

Chromium and Firefox matched independently decoded source frames 101 and 144 at 4.208333 and 6.000000 seconds. Both browsers displayed source frame 133 at 5.541667 seconds after the rapid scrub to 5.546000, a 4.3 ms error. Firefox's callback reported 5.546000 for that scrub, so the error is based on independently verified pixels. Fullscreen and resizing preserved the selected frame on both browsers. The 6.000000-second frame also matched at all five review sizes. The independent representative crop matched source frame 106 at 4.416667 seconds with mean absolute RGB difference 2.07 after JPEG encoding.

The real Chromium default hybrid search preview retained its scoped recording and landed on frame 97 at 4.041667 seconds for the 4.000-second result start. Returning to search restored the selected result and the 4.036415-second playhead. Unauthenticated history and crop requests returned 401. Scoped investigator requests for an unassigned camera's recording, history and crop returned 403.

## Performance

These measurements describe one local walkthrough per browser. First presentation includes navigating to the camera. Seek and switch times begin at input and end at the measured ready or presented frame. The crop response includes the protected route and source decode.

| Browser | Initial presentation | Rapid scrub | Verified appearance seek | Manual clip switch | Camera switch | Representative crop | Detached callbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chromium | 896 ms | 93 ms | 282 ms | 181 ms | 211 ms | 277 ms | 0 |
| Firefox | 610 ms | 353 ms | 380 ms | 115 ms | 180 ms | 366 ms | 0 |

The search preview's first qualifying presentation took 884 ms from the preview element mounting. The distinct-segment switch took 157 ms. No detached player retained a pending frame callback in these runs.

## Regression results

| Check | Baseline 80ebb87 | Stage 7.1 |
| --- | --- | --- |
| npm --prefix frontend run build | Passed | Passed, with the existing HLS chunk-size warning |
| npm --prefix frontend test | 47 passed, two expected skips, one first-run setup hook timeout | 50 passed, two expected Firefox skips |
| python -m pytest --import-mode=importlib -q -rs | 277 passed, 93 subtests passed, three expected skips, one bounded FFprobe failure on the existing H.264 upload fixture | 280 passed, 93 subtests passed, three expected legacy fixture skips |
| Production accessibility | Stage 6.5.5 results recorded separately | Zero axe violations in the exercised WCAG 2/2.1 A and AA rules in production Chromium and Firefox appearance states |

Pytest used GROUP8_TEST_POSTGRES=1, the installed binary via GROUP8_TEST_MEDIAMTX, and the absolute scene-search-prototype directory in PYTHONPATH. Final release suites ran sequentially. Baseline failures are included in the review logs. The fixture initially queried the playback catalog before its refresh and was corrected to wait for the real availability condition.

## Files changed

- src/playback_timing.py, src/appearance_thumbnail.py, src/stage12.py and src/stage12_ingest.py implement bounded source timestamp verification and reuse the local media-tool configuration.
- frontend/src/recording-time.ts, App.tsx, administration.tsx, appearance.tsx and surveillance.tsx separate interval semantics, protect the pending seek and bind optical targets to verified presentation time.
- tests/test_playback_timing.py and frontend/tests/e2e/app.spec.ts exercise decoded CFR and VFR timing, gap and clip bounds, and browser verification regressions.
- The Phase 7 plan, temporal model, Phase 6 approval record, report and continuity documents describe the verified state.

Open work includes complex edit-list and physical device coverage, on-demand source hashing, temporary copies, and decode-prefix cost on long recordings. Measurements cover the tested local recordings. The user approved Stage 7.1 at checkpoint `b9c7968` on 6 December 2026. Stage 7.1 is closed. See [Stage 7.2](PHASE_07_2.md) for the advanced timeline review.
