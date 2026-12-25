# Phase 2 test results

[Stage 8.4.4](PHASE_REPORTS/PHASE_08_4_4.md) records the single-feed and matched dual-feed MediaMTX tests, worker-only control, upload check and real PostgreSQL catalogue comparison. The review ZIP retains failed attempts, raw monitoring and the exact regression results.

[Stage 8.4.3](PHASE_REPORTS/PHASE_08_4_3.md) preserves the matched PostgreSQL pool, dual-camera load, independent frame, failure-injection and regression evidence with an explicit decision for each gate.

[Stage 8.4.2.2](PHASE_REPORTS/PHASE_08_4_2_2.md) records 295 PostgreSQL-enabled backend passes, 93 subtests, 62 browser passes and the real dual-camera, fault and frame-equivalence checks.

[Stage 8.4.2.1](PHASE_REPORTS/PHASE_08_4_2_1.md) records recorder-version and MPEG-TS frame comparisons, real forced-process recovery, request correlation, and the full dual-camera integration results.

[Stage 8.4.2](PHASE_REPORTS/PHASE_08_4_2.md) passed 288 PostgreSQL-enabled tests and 93 subtests with three fixture skips, the production build, and 62 browser cases with two expected Firefox skips. Its real two-camera test measured 49.01 s indexing p95 and reproduced recorder-tail and forced-cleanup failures.

[Stage 8.4](PHASE_REPORTS/PHASE_08_4.md) reports 282 backend passes, 93 passing subtests and three skips. The full browser run logged 61 passes, two skips and one Firefox screenshot timeout. A focused Firefox retry passed. The production frontend build passed.

[Stage 8.3 evidence](PHASE_REPORTS/PHASE_08_3.md) records 282 Python passes, 93 passing subtests, three legacy skips, 56 browser passes and two browser skips. The new overlap test passed separately on both browsers. Warm protected API p95 exceeded target for several routes.

Stage 8.2 passed the production build, 278 backend tests, 93 subtests and 56 Chromium and Firefox cases. See the [controlled benchmark and regressions](PHASE_REPORTS/PHASE_08_2.md).

Stage 8.1 passed 273 backend tests and 93 subtests, the production build, 56 Chromium/Firefox cases and bounded real MediaMTX and PostgreSQL checks. See [results and measurements](PHASE_REPORTS/PHASE_08_1.md).

Stage 7.3 reconciles the backend inventory and records regression, independent camera-frame comparisons and bounded cross-recording seek timings. See [Stage 7.3](PHASE_REPORTS/PHASE_07_3.md).

Stage 7.2 build, PostgreSQL and MediaMTX regression results, browser checks and independently decoded preview evidence are recorded in the [Phase 7.2 report](PHASE_REPORTS/PHASE_07_2.md).

## Automated checks

- `npm.cmd ci --no-audit --no-fund`, production build and typecheck passed. Vite reports that the on-demand HLS chunk exceeds 500 kB before gzip.
- Chromium and Firefox passed 26 Playwright cases with two expected Firefox skips. The bundled Chromium executable could not launch on this workstation. The successful rerun used `$env:PLAYWRIGHT_CHROMIUM_EXECUTABLE='C:/Program Files/Google/Chrome/Application/chrome.exe'` followed by `npm.cmd test` from `frontend`.
- The final PostgreSQL regression passed **252 tests and 93 subtests**. It used `GROUP8_TEST_POSTGRES=1`, `GROUP8_TEST_MEDIAMTX` set to the installed binary, `PYTHONPATH` set to the absolute `scene-search-prototype` path and `python -m pytest --import-mode=importlib -q` from the project virtual environment. `DB_NAME` targeted a disposable schema-only copy with pgvector. Shared-database attempts overlapped an active publisher and the historical crop test observed changes in the public corpus. The isolated run avoided that race without stopping the existing demo.
- The isolated PostgreSQL upload test checked that a validated two-second upload was playable via a 206 range response while its job remained queued, that indexing coverage was null, and that the reported end time was two seconds after the supplied start.
- The real MediaMTX test used `GROUP8_TEST_MEDIAMTX` set to the installed executable. FFmpeg published a six-second H.264 fixture. The test submitted the closed file to the real segment endpoint, verified HTTP 202 and replayed the event to check that the original job ID was preserved. Recording availability and capture end were present while indexing remained queued. The test drives the endpoint directly.
- A separate loopback acceptance run let MediaMTX invoke the actual PowerShell completion hook against FastAPI with an isolated test store. The hook returned HTTP 202 and registered one job about 0.604 s after the publisher exited. The 5.966656-second recording was `mtx_e64cc224e6f72ed82d9807aaae4c59db`, with recorder start `2026-12-01T10:04:03.545466Z`. This single run estimates exit-to-registration latency, with publisher exit as a proxy for file closure.
- Retention tests verified dry runs, explicit holds, unchanged bytes, out-of-root paths and repeat expiry. The real capture test expired the eligible original in its isolated temporary directory and confirmed that playback became unavailable while the indexing status remained Ready.
- A separate production-bundle smoke test used FastAPI, a fixture account store, an isolated MediaMTX instance and a real 320×180 H.264 RTSP feed. Both Chromium and Firefox decoded video and advanced playback through the authenticated HLS route. The initial Chromium native HLS path could fetch files but failed to demux this stream. The verified path uses the lazy HLS.js Media Source player, with native HLS available as a fallback.

## Capture measurements

MediaMTX v1.21.3 and FFmpeg/FFprobe 9.0.2 ran on the RTX 4060 Laptop workstation. Tests used separate loopback ports to avoid disturbing the running demo.

The existing authorized `test01.mp4` was republished without transcoding. Each pass produced a decodable 9.874989-second H.264 recording, including the two disconnect/reconnect passes at a four-second target. The recorded end-to-next-start gap was 1.608 seconds. The four observed times to reported path readiness were 0.086, 0.216, 0.230 and 0.225 seconds. The clip was shorter than the 60- and 300-second targets and did not contain a compatible earlier split for the four-second target. These checks establish file output and recovery, independent of ingestion.

### Segment size comparison

Two isolated MediaMTX instances concurrently recorded a 306-second, real-time H.264 fixture at 320×180 and 12 FPS. FFmpeg encoded via CPU with a two-second GOP. FFprobe measured file durations and FFmpeg decoded every file with `-xerror`. The accelerated pilot lost coverage and was excluded from the segment recommendation.

| Target | Time to first close, log precision | Decodable segments | Total media length | CPU time, recorder / publisher | Peak sampled RSS, recorder / publisher |
| --- | --- | --- | --- | --- | --- |
| 60 s | About 59–60 s | 5 × 60 s and 1 × 5.92 s | 305.9166 s | 1.56 / 6.06 CPU-s | 39.8 / 28.0 MiB |
| 300 s | About 299–300 s | 1 × 300 s and 1 × 5.92 s | 305.9166 s | 1.45 / 5.58 CPU-s | 39.5 / 27.9 MiB |

GPU samples taken every 30 seconds reported 0% and 930 MiB device-wide memory for both runs. The comparison measured capture only. It excludes indexing, decode under viewer load and disk cleanup. The summed media length was about one source frame below the requested 306 seconds. The initial wall-clock start-to-start difference was about 0.53 seconds shorter than the media duration, so recorder filenames alone cannot certify frame-accurate coverage. Keep the 60-second demo default for earlier availability. Five minutes produced fewer files at the same media duration but delayed the first closed file by approximately four minutes.

The research target of two 1080p feeds for 20 minutes with hook-to-search-ready p95 at or below 90 seconds for 40-second segments remains unmeasured. The measured run used low-resolution fixtures for roughly five minutes with the indexing worker outside the benchmark.

## Final verification and rollout

- The demo was stopped before the backup. A 60,263,261-byte custom-format PostgreSQL archive was copied to `outputs/phase2-rollout/phase2-20261201-114643.dump`. SHA-256 `AC827B7417AD672C0CB881D29DF7E8AC330804AF8D1E18508BD7F95FFF5DCCBC`. A full `pg_restore --exit-on-error` into a disposable database succeeded.
- `python -m src.stage10 migrate` advanced the live schema from `0006_crop_search` to `0007_camera_configuration`. A second migration invocation succeeded. Stable counts and row fingerprints matched for 223 video recordings, 222 app recordings, 222 jobs, 21,861 embeddings, 15 users, 14 camera grants and 222 segment events. Existing camera identities, names, source paths and enablement also matched.
- A scoped retention preview for an existing recording returned `would_expire`. Repeating the same preview with its ID in `--hold` returned `held`. The file remained present with the original SHA-256. The live check omitted `--apply`.
- The first soak attempt exposed a recording catalog conflict when FFprobe reported 59.999989 seconds and the index reported 60.0 seconds for the same file. The managed recording is now the authoritative playback source. Legacy index-only playback still uses its pinned source. The PostgreSQL upload test covers the transition.
- The browser also exposed a MediaMTX cookie-probe redirect on a new master playlist, surfaced as HTTP 503 by the proxy. The application now requests the fixed MediaMTX master-playlist query directly. It still refuses to follow redirects.
- The restored-database regression run after the catalog fix passed **252 tests and 93 subtests** with the real MediaMTX test enabled. The later HLS regression plus scoped API and retention checks passed **19 tests**. `npm ci`, the production build and Playwright passed **26 browser tests**, with the two expected Firefox skips for the Chromium-only mobile screenshot and accessibility checks. Chromium used installed Chrome.

### Sustained rollout measurements

MediaMTX v1.21.3 carried two concurrent H.264 1920×1080, 30 FPS streams over loopback while FastAPI, PostgreSQL and one indexing worker ran. Both streams replayed the authorized `test01.mp4` sample upscaled from 640×360. The run lasted **20 m 35.53 s**, including one planned interruption, so both publishers overlapped for more than 20 minutes. The segment target remained **60 seconds**.

| Metric | Camera A | Camera B |
| --- | ---: | ---: |
| Closed files / registered recordings / Ready jobs | 21 / 21 / 21 | 21 / 21 / 21 |
| Recorded duration | 1,206.50 s | 1,235.97 s |
| Gaps greater than 1 s | One planned gap of 29.95 s | None |
| File last write to PostgreSQL registration, p95 | 2.00 s | 2.00 s |
| Registration to Ready, p95 | 51.02 s | 48.89 s |

FFprobe matched each registered duration and identified all files as 1080p H.264. Every closed file mapped to a unique PostgreSQL completion event. The first segment boundary on each feed showed approximately 0.51 seconds of recorder-clock overlap, so wall-clock filenames have limited frame-alignment precision.

The 83 host samples had CPU median/p95/peak of **29.3% / 41.3% / 55.6%**, RAM used of **12.82 / 13.83 / 14.41 GiB**, GPU utilization of **0% / 54% / 75%**, and GPU memory of **930 / 1,672 / 1,672 MiB**. Host samples include background applications. Ready timing measures the existing worker and is a different metric from the proposed 40-second hook-to-search-ready benchmark.

Concurrent Chrome playback rendered the requested 10- and 15-second frames within **0.37 s** in the passing trials. Observed time from opening the media element through the target frame was **7.79–15.78 s**. Concurrent live previews advanced after about **5.60–6.57 s** in the passing instrumented checks. The tested historical open-to-seek path therefore still needs performance work against the provisional three-second playback target.

The first in-outage browser probe timed out while signing in. The sustained API probes confirmed the expected offline/online transition. A separate already-authenticated check on the final production listener confirmed that B's live playback advanced **4.01 s** during A's outage, both historical ranges returned **206**, and A resumed live 1080p playback after reconnecting. The demo was left on port **8770** with the regular `CAM-TEST` publisher.

Evidence is stored under `outputs/phase2-rollout/`, including the backup checksum, migration fingerprints, per-segment measurements, FFmpeg/Playwright logs and the retention preview.

## Phase 3 offline detection and tracking

- With PYTHONPATH pointing to the absolute scene-search-prototype directory, the existing virtual environment ran python -m pytest --import-mode=importlib -q. Result 236 passed, 20 skipped and 81 subtests passed. PostgreSQL and external-service opt-ins were not enabled for that run.
- Focused sampling, workspace API, MediaMTX config, upload and retention regressions passed 33 tests and 3 subtests.
- A real installed Chrome smoke test opened the diagnostic HTML, loaded the G507 clip and analysis report, selected a track and initialized the source-sized overlay canvas.
- Three completed CUDA runs processed 120 and 240 G507 samples plus 50 controlled test01 samples. See the Phase 3 report for tracker timings, resource usage and experimental limits.
- The first run exposed a NumPy scalar serialization error, and an early CUDA invocation needed device initialization before resetting its memory counter. Both paths were corrected and the listed runs wrote complete reports.
- The production front-end build passed. Playwright with installed Chrome and Firefox passed 26 tests with two expected Chromium-only checks skipped in Firefox. The dev proxy logged a refused connection to the inactive demo during the mocked suite. That run did not verify the real API listener.
- The offline runner processed two adjacent captured 1080p segments at 5 FPS, each with 300 sampled frames. Fresh tracker state was used for each segment. Docker Desktop and the shared demo listener were unavailable during this phase, so the live PostgreSQL and mixed-load capture checks remain open.

Phase 3.1 verified a CUDA operation, the existing MediaMTX YAML, and source-bound precision, recall, F1 and AP50 on three manually labeled frames. See the Phase 3.1 report for commands and limits.

With Docker restored, Phase 3.1 passed 256 tests and 93 subtests with PostgreSQL and MediaMTX enabled in a disposable database. Two scorer tests passed separately. API, frontend and MediaMTX control returned HTTP 200.

Phase 3.2 passed five focused tracker and scorer tests plus an installed Chrome annotation/export smoke test. The 640 and 960 CUDA pilot runs and read-only artifact audit completed. See the Phase 3.2 report.

Phase 4 passed 260 PostgreSQL-enabled tests and 93 subtests, 26 browser tests with two expected skips, and a real isolated semantic API, thumbnail and playback smoke test.

Phase 4.1 compared six profiles on seven reviewed G507 clips and ran 32 API search/range pairs during bounded indexing. Chrome also rendered a requested frame within 0.017 seconds of target while the isolated indexing task was still active. Nineteen focused regression tests passed.

Phase 4.2 passed 263 PostgreSQL/MediaMTX-enabled backend tests and 93 subtests with zero skips, 15 focused tests, the production build and 26 Playwright tests with two expected Firefox skips. Disposable expiry removed all four profile vectors, preserved them under a hold and blocked stale thumbnail links after source loss.

## Recording history and indexed poster release

- `python -m pytest --import-mode=importlib -q -rs` passed 247 tests and 81 subtests in the isolated checkout with 23 expected skips for external services and legacy fixture data.
- With `GROUP8_TEST_POSTGRES=1` and `GROUP8_TEST_MEDIAMTX` set, the full rerun passed 266 tests and 93 subtests, skipped three legacy fixture cases, and encountered a Windows file lock during one existing Chroma test's cleanup. The affected test passed on a targeted rerun with the PostgreSQL, MediaMTX, Stage 12 and Phase 5 tests. That run passed 53 tests and 39 subtests.
- The PostgreSQL poster lookup selected the earliest full-frame row for the matching camera and source hash and returned no row for mismatches. These checks used a disposable pgvector database restored from the demo schema without its data.
- `npm run build` passed TypeScript and Vite. `npm test` passed 26 Chromium and Firefox tests, with two expected Firefox skips.
- The Phase 5 command processed the existing authorized review fixture into five recording-local histories and three events. The diagnostic page script passed `node --check`.

## Stage 6.5.1

Stage 6.5.1 passed the production build, 26 browser tests and 267 PostgreSQL-enabled Python tests, including the opted-in MediaMTX case. See the stage report for the skipped cases, live browser evidence and reproduction settings. See the [Stage 6.5.1 report](PHASE_REPORTS/PHASE_06_5_1.md).

## Stage 6.5.3 — Footage search integration

- Baseline at 21e422a. Production build passed. Browser suite passed 34 with 2 planned Firefox skips.
- Final production build passed typecheck and emitted the Vite bundle. Vite reported the existing HLS chunk-size warning.
- Final Chromium and Firefox regression passed 38 with 2 planned Firefox skips. The Chromium screenshot and axe checks passed. The outcomes from the mocked suite are independent of the real search acceptance run.
- PostgreSQL and MediaMTX-enabled pytest passed 267 tests and 93 subtests with 3 legacy fixture-dependent skips.
- The locally served production bundle verified scoped search, protected evidence, decoded playback, a search-to-camera handoff at 4.000 s, and a return to the original result at 6.000 s with matching filters.
- Search quality remains limited. See the [Stage 6.5.3 report](PHASE_REPORTS/PHASE_06_5_3.md).

## Stage 6.5.4
Production build passed. Browser regressions passed 42 with two expected Firefox skips. The PostgreSQL and MediaMTX-enabled Python suite passed 277 tests and 93 subtests with three legacy artifact-dependent skips. Real Chrome verification exercised scoped history, protected thumbnails, frame proof, seek and search return. See the [Stage 6.5.4 report](PHASE_REPORTS/PHASE_06_5_4.md).

## Stage 6.5.4.1
The production build passed. Chromium and Firefox passed 44 tests with two expected skips. PostgreSQL and MediaMTX-enabled pytest passed 277 tests and 93 subtests with three fixture skips. Independently decoded source frames confirmed the selected observations at 4.208 and 6.000 seconds, and all five viewport captures used the verified 6.000-second frame. See the [refinement report](PHASE_REPORTS/PHASE_06_5_4_1.md).

## Stage 6.5.5

Stage 6.5.5 passed the build, 48 Chromium/Firefox checks with two expected skips and 278 PostgreSQL/MediaMTX-enabled pytest cases with 93 subtests and three legacy fixture skips. Isolated production verification covered upload, live MediaMTX, offline indexing, appearances, session expiry and camera-scope revocation. See the [stage report](PHASE_REPORTS/PHASE_06_5_5.md).

## Phase 7.1

Stage 7.1 passed the production build, 50 Chromium and Firefox tests with two expected skips, and 280 PostgreSQL and MediaMTX-enabled tests with 93 subtests and three legacy skips. Baseline setup and FFprobe failures were retained in the review logs. Independently decoded source frames verified the real browser seek, crop and manual boundary cases.

## Gate B · isolated R&D · 12 December 2026

287 passed, 93 subtests passed, 3 missing-fixture skips. Playwright 64 passed, 2 skips. 9/9 fault cases. Native simulated RTSP passed with a 16.3 s recovery search delay. [Handover](../rd/GATE_B_HANDOVER.md).


### Isolated Gate B review · 12 December 2026

293 backend tests and 93 subtests passed, three missing fixture skips. Production build passed. Browser suite 64 passed and two skipped. Fault harness 9/9. See ledger for earlier failed overlap assertion. [Evidence](../rd/GATE_B_REVIEW.md)


### Gate D research checkpoint

64 targeted PostgreSQL-enabled checks passed. An offline audit checked 3146 ranked entries and 95 reverse-order verifier pairs. [Gate D report](../rd/GATE_D_REPORT.md)


### [ECHO V2 stages 0–2](PHASE_REPORTS/ECHO_V2_0_2.md) · 2026-12-25

ECHO 72 browser passes, default 64, two expected skips each. Backend 423 passed and 93 subtests passed. Both builds passed.


[2026-12-25 · ECHO V2 Stage 3](PHASE_REPORTS/ECHO_V2_3.md) — ECHO 80 passed, default 64 passed with two expected skips each. Backend 425 tests and 93 subtests passed. Both builds passed.

## [ECHO V2 Stage 4](PHASE_REPORTS/ECHO_V2_4.md)

Stage 4 PostgreSQL and backend checks passed 427 tests and 93 subtests. Real Tapo clips opened at 48.120 and 40.120 seconds in Chromium and Firefox. See the report for builds and browser runs.
Final ECHO browser suite passed 82 with two expected skips. Flag-off build passed 64 with two expected skips. Both builds passed.

## [ECHO V2 Stage 5](PHASE_REPORTS/ECHO_V2_5.md)

Real fresh PostgreSQL first-admin races yielded 201 and 409 in both runs. Investigator requests to users, jobs and search settings returned 403. Backend passed 427 tests and 93 subtests.
Final ECHO run with VITE_ECHO_V2=1 passed npm run build and npm test -- --output ../outputs/echo/tests5final. Chromium and Firefox passed 88 tests in 3.5 minutes with zero failures and two expected Chromium-only checks skipped in Firefox. Both local hostnames served the current build. All 108 images linked by the local review page resolved.


## [ECHO V2 Stage 6](PHASE_REPORTS/ECHO_V2_6.md)

PostgreSQL and MediaMTX enabled, 427 tests and 93 subtests passed. Browser regression 64 legacy and 88 ECHO passed with two expected Firefox skips each. Real FastAPI production suite 2/2 per mode. Native Windows smoke and Docker builds passed.

Extra two-worker ECHO pass had 87 passed, one Firefox setup timeout and two skips. Separate Firefox diagnostics also reproduced runner failures. Keep release on hold. Both Windows supervisor modes passed playback and role checks.

## [Stage 6 Firefox and image follow-up](PHASE_REPORTS/ECHO_V2_6_FIXES.md)

431 backend and 93 subtests passed. Final legacy 64 passed and ECHO 88 passed with two expected Firefox skips per mode. All four production browser checks, both serial Windows smoke modes, both builds and offline Docker image checks passed.

## ECHO V2 default

Default browser suite 88 passed and legacy 64 passed, two expected Firefox skips per run. Production lab 4 passed. Backend repeat 431 passed plus 93 subtests after one initial timeout. See [verification and build details](PHASE_REPORTS/ECHO_V2_DEFAULT.md).
