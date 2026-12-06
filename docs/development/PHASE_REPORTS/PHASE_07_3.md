# Stage 7.3 · Connected Historical Investigation

Stage 7.2 received a bounded functional pass at `d7ba79e`. Stage 7.1 remains recorded at `b9c7968`. The user approved Stage 7.3 as a bounded functional pass at checkpoint `24a8b49`. Phase 7 is closed. Continuous processing was disabled throughout Phase 7. See the [Phase 8 plan](PHASE_08_PLAN.md).

## Results

The camera timeline opens the authorized recording that covers a selected absolute timestamp. The open recording takes precedence in an overlap, followed by the latest start and stable recording ID. Playback continues at an exact consecutive or overlapping boundary. Known gaps, unavailable footage, and coverage that cannot be placed on the camera clock stop the transition. Users can explicitly open the next playable recording. Undated recordings retain relative seeking and can be selected by name.

Recorded coverage and gaps are visible beside the transport area. Indexed coverage, search windows and observation ticks are available under **Show evidence lanes**. The timeline uses the configured display zone while calculations retain UTC. The recording, search window, requested instant and accepted presented-frame time remain independent. See the [cross-recording contract](PHASE_07_3_SPEC.md).

Production investigation used the scoped Study room search for “black backpack,” opened a possible match, selected its verified backpack observation, entered appearance history, selected a recorded representative sample, opened a consecutive recording, and returned to the original search result at the saved position. The outgoing optical selection cleared immediately. Each recording's observations remain local to it.

## Backend inventory reconciliation

The Stage 6.5.5 report recorded 278 passed, 3 skipped and 93 subtests in its development worktree. That worktree contains the untracked `tests/test_retrieval_relevance_experiment.py`. Separate collection confirms eight parametrized category cases and two ranking/acceptance cases. The tracked Stage 6.5.5 to Stage 7.2 diff removed no backend test and added two Stage 7.1 playback cases plus one Stage 7.2 preview case. The numbers reconcile as 278 − 10 + 3 = 271. Stage 7.3 still executes 271 tracked passing backend cases. The experimental file and its retrieval logic remain outside this checkpoint. The Stage 7.2 full-run and isolated Chromium and Firefox timeout logs are preserved in the package.

## Production verification

Real FastAPI served the built frontend on loopback with isolated PostgreSQL. The acceptance dataset used the original ten-second, indexed Study room sample generated for the project with stored observations, authorized two-second derivatives, known and unknown gaps, a dated lab upload temporarily moved to test unavailability, and an undated recording. The file was restored after that check. This short playback test used existing captured assets plus direct uploads. The MediaMTX regression ran separately in the PostgreSQL-enabled backend suite.

A separate real-camera check used the authorized MEVID G507 Round 2 clip `g507_v2_05_941e0bdd49f3_f2`. Three H.264 test recordings span source offsets 9–11 s, 11–14 s and 19–21 s. The assigned 15:00:00, 15:00:02 and 15:00:10 UTC anchors are lab timestamps. Playback continued into the three-second segment, stopped at the five-second gap, and opened the third segment only after the explicit jump (354 ms to decoded frame). The browser image after that jump matched FFmpeg's independently decoded source frame 0 at PTS 0.000 s with mean absolute RGB difference 2.445.

The browser captures contain the approved shell, footage framing, and appearance history. At 1440 px, the footage still starts at y=217 px in focused mode. The chart follows the compact local seek without an intervening coverage summary. Mobile and tablet inherit the same controls and default to two visible coverage lanes. Five paired screenshots use the prior production appearance state as the layout reference. Footage frame, search marker, title context and displayed timezone can differ by test state. The overlay comparisons are for alignment review, with footage excluded from geometry judgments.

A real Chromium run exposed an exact seek landing on the predecessor when a decimal presentation timestamp fell at a frame boundary. A fractional bias inside the intended frame fixed the seek while retaining the exact acceptance gate. Firefox also reported a slightly biased media time which fell into the neighboring millisecond lookup key. Optical lookup now retains the verified sample key after the unchanged exact match gate. Independent FFprobe enumeration and FFmpeg pixel comparisons identified frames 106 (4.416667 s), 236 (9.833333 s), and 11 of the consecutive source (0.458333 s after a 0.500 s request) in both browsers. RGB differences after downscaling ranged from 1.93 to 2.06 on a 255-level scale. The independent cross-recording seek error was 41.7 ms.

The recording, preview and history endpoints each returned 403 for an unassigned camera and again after revocation of a warmed preview scope. An unsigned preview request returned 401. A deliberately delayed preview was aborted during a source switch, and the new source displayed its own authorized preview. Four consecutive manual source changes each detached the old video, cleared its URL and left one active video element. Detection boxes disappeared on the change, and verified observations could be selected on reopening the original.

## Performance

| Check | Observation |
| --- | --- |
| Cross-recording seek to accepted clock | 367 ms Chromium, 1346 ms Firefox |
| Independently identified cross-recording frame error | 41.7 ms in both browsers |
| Natural end to first accepted frame in consecutive recording | 615 ms Chromium, 344 ms Firefox |
| New element mount to first callback | 38 ms on a warm Chromium source, local PTS 0 s |
| Optical restoration and suppression | 145 ms from a verified jump to a restored overlay, stale overlay gone at video replacement during a 41 ms keyboard handoff |
| Return to original search position | 648 ms Chromium, 562 ms Firefox |
| Repeated source replacements | 4/4 detached and released the outgoing source in each browser |

These are loopback measurements from bounded Windows runs. Timing differs between the browser's presentation notification and independently identified source pixels. The benchmark verifies the source frame separately. Phase 8 should use longer recordings and simultaneous investigators. Stage 7.2 measured median warm server response of 314 ms and a 4.2 second hover under local contention. Those logs remain in the package. Stage 7.3 preserves the cache and its bounds.

## Regression commands

- `npm --prefix frontend run build` passed type checks and production compilation. Vite emitted the existing HLS chunk-size warning.
- `python -m pytest --import-mode=importlib -q -rs` with PostgreSQL integration enabled via `GROUP8_TEST_POSTGRES=1`, installed MediaMTX via `GROUP8_TEST_MEDIAMTX`, and the absolute prototype directory on `PYTHONPATH` passed 271 tests and 93 subtests. Three legacy external-fixture tests skipped.
- `npm --prefix frontend test` ran Chromium and Firefox and included six timing-model cases across the two engines. Final run passed 56 tests. Two Chromium-only review and accessibility cases were skipped in Firefox.
- Real production checks used Chromium and Firefox. Chromium exercised layouts at 1920 × 1080, 1440 × 900, 1280 × 720, 768 × 1024 and 390 × 844. It also verified fullscreen, camera and recording changes. The scoped WCAG 2/2.1 A/AA axe check reported zero violations. Firefox exercised the connected flow with reduced motion. The review records browser reruns, including the diagnosed appearance seek and a transient pointer-harness failure.

## Files and remaining limits

Implementation changes are in `frontend/src/surveillance.tsx`, `camera-timeline.tsx`, `timeline-model.ts`, and `timeline.css`. The targeted regression is in `frontend/tests/e2e/timeline.spec.ts`. Continuity documents, the cross-recording specification, screenshots, walkthrough, raw metrics, test logs and implementation patch describe the review.

The browser may exit fullscreen when a transition replaces the video surface. A missing native frame callback keeps optical annotations suppressed. Test data covers ordinary CFR uploads and existing segmentation fixtures. Long-media throughput, persistent cross-session search state, physical mobile and camera hardware, background processing, and sustained concurrency were outside this stage.
