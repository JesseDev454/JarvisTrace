# ECHO V2 Stage 6 — Release verification

Branch feature/echo-v2, starting at 909bc52. Conditional review only. Main, the default build, inference, thresholds, camera configuration and schema remain unchanged. No release approval is implied.

## Changes

- deploy/Dockerfile.backend and .dockerignore include the existing Stage 11 exclusion policy. A packaged Windows server missing that file returned four search 503 responses. Restoring the unchanged file fixed search. The Docker frontend accepts VITE_ECHO_V2=1 explicitly and defaults to legacy.
- frontend/src/echo/Collections.tsx restores focus to a connected invoker on dialog teardown. A production Chromium failure prompted a regression assertion in frontend/tests/e2e/echo-collections.spec.ts. frontend/tests/e2e/app.spec.ts isolates simulated previews and media from the Vite proxy after refused connections showed missing stubs.
- frontend/playwright.production.config.ts, frontend/tests/production/echo.spec.ts and frontend/tsconfig.json add an opt-in single-worker real-server suite. frontend/scripts/demo_smoke.cjs checks automatic top-result playback in ECHO and preserves manual selection in legacy. frontend/scripts/echo-benchmark.cjs measures the actual build using Chromium.

## Parity and operational evidence

| Path | Evidence | Boundary |
| --- | --- | --- |
| Sign-in and administration | Real admin list, investigator user API 403, cleared cookie expiry, mocked first run and errors | No existing account changes |
| Search and playback | Both browsers, both bundles. LAB-A and LAB-B scoped backpack windows start at 0, 4 and 8 seconds in the same order. Decoded video within returned window. | Synthetic test01 repeated, no accuracy claim |
| Tapo playback | Private prior CAM-01 bottle 40–44 s and CAM-02 backpack 48–52 s saved intervals checked on local ECHO review service | No private imagery exported. Fresh live physical checks pending |
| Archive and Collections | Save note, reopen after reload, play original interval, close to trigger, Archive visible. Duplicate request produced one reference. Removing a disposable investigator grant cleared open preview and note after 4.342 s. | Polling delay. Existing saved references do not extend retention |
| Capture | Windows MediaMTX v1.22.1, FFmpeg, PostgreSQL, real FastAPI and worker. Two loopback paths, no audio. Seven segments Ready including the rollback segment, plus two Ready in separate native Windows smoke. | Short functional test only |
| Failure and recovery | A finalized while UI index unavailable. Corrected A intervals separated by 14.266 s. Two initial A stream-copy submissions returned 422, nominal 24 fps vs average 6936/287 on one. Kept rejection. B had a roughly 0.718 s overlap between subsequent segments. One busy object preview returned 503, subsequent checks succeeded. | Do not infer continuous coverage or guarantee unnormalized feeds |
| Rollback | Retained hashed assets for open tabs. Switched lab HTML back to legacy. Open ECHO tab still played media, reload switched modes, five saved references remained. New legacy session, restricted access, ranking, playback and new recording checked. Restored ECHO in lab. | No database rollback. No production cutover |

## Reproduction

Use a disposable migrated pgvector database and isolated storage. Never target an active recorder. Use the existing Python environment and Windows hook token in environment only. For production browser replay register LAB-A and LAB-B as MediaMTX paths. Create review@example.test with both grants, limited@example.test with only A and admin@example.test as administrator. Use a generated lab-only ECHO_TEST_PASSWORD for all three and display name Review operator for the first. Bind API to loopback. Point JARVISTRACE_MEDIAMTX_HOOK_PORT at the lab API. Keep the static root under frontend/dist.

1. With PYTHONPATH including scene-search-prototype, GROUP8_TEST_POSTGRES=1 and GROUP8_TEST_MEDIAMTX pointing to mediamtx.exe run python -m pytest --import-mode=importlib -q -ra --ignore=outputs. Result 427 passed and 93 subtests passed, zero skips in 182.93 s.
2. In a clean frontend copy run npm ci, npx playwright test --list and npm run verify with VITE_ECHO_V2 unset, then repeat discovery and verify with VITE_ECHO_V2=1. Store each dist separately. Zero install vulnerabilities. Legacy 64 passed, ECHO 88 passed, two expected Firefox skips per mode for Chromium-only phone and accessibility capture cases. ECHO verified again after focus correction with 88 passed. TypeScript and Vite passed. Existing large HLS chunk warning remains.
3. Run python -m src.stage12 --port 8789 --storage-root managed and python -m src.stage12_worker with isolated configuration. Start MediaMTX using a loopback copy of config/mediamtx/mediamtx.yml with the existing completion hook and 60 s segment target. Publish test01 (640×360) to both paths. For regular timing use ffmpeg -re -stream_loop -1 -i test01.mp4 -t 70 -vf setpts=N/(24*TB) -r 24 -fps_mode cfr -c:v libx264 -preset ultrafast -bf 0 -g 24 -pix_fmt yuv420p -an -rtsp_transport tcp -f rtsp rtsp://127.0.0.1:8554/LAB-B. Publish A for 12 s then disconnect for 14 s and republish for 14 s. Wait for finalized jobs. Keep other cameras out of the measurement scope.
4. From frontend set ECHO_TEST_URL=http://127.0.0.1:8789, ECHO_DISPOSABLE=yes, ECHO_DIST to the absolute served dist and ECHO_MODE to the matching legacy or echo. Run npx playwright test --config playwright.production.config.ts for each. Production 2/2 per mode. Validated served HTML with normalized newlines and exact asset bytes. Early runs exposed newline comparison, missing policy, browser evaluation closure, focus and collection selection timing issues. The test waits for the destination and avoids reselecting an already open folder.
5. Set ECHO_METRICS to a fresh local JSON path. Run node scripts/echo-benchmark.cjs per mode. No mock routes. A preliminary legacy run timed out on navigation while other work ran. The reported pair used the same post-rollback catalogue with each mode run in sequence. No additional workers started between measurement arms.
6. Stop isolated services before Windows smoke. Run python -m src.demo_windows smoke --mediamtx <exe> --video <test01.mp4> from the staged Windows runtime with default hook port 8770. FFmpeg normalized to 30 fps. Exit 0. Playback started at 0.0647 s against 0 s, scoped search and playback denial passed. Browser assertion marker recorded before supervisor shutdown.

## Performance

Chromium 1440 × 900, one fresh page and 30 warm reloads per arm. Times in ms, nearest-rank median / p95. Fresh means new browser context with the API already warm. No model cold-start or sustained load claim.

| Measure | Legacy fresh | ECHO fresh | Legacy warm | ECHO warm |
| --- | ---: | ---: | ---: | ---: |
| Camera option available | 332.3 | 308.5 | 245 / 332.6 | 250 / 282.9 |
| Search HTTP | 180.2 | 206.7 | 182.6 / 234.9 | 184.1 / 217.4 |
| Response to result animation frame | 15.5 | 50.5 | 9.2 / 17.7 | 16.8 / 29.6 |
| Video loadstart to first presented frame | 107.2 | 108.3 | 87.3 / 114.2 | 115.6 / 126.7 |
| Protected 2 s timeline preview | 87.7 | 80.5 | 89.1 / 117 | 87.3 / 105.5 |
| Requests | 14 | 16 | 14 / 14 | 16 / 16 |
| JS heap in decimal MB | 4.69 | 5.13 | 28.07 / 49.44 | 24.74 / 50.84 |

Uncompressed dist 1,274,255 vs 1,529,022 bytes. ECHO adds an asset request and automatic protected object preview. Network logs show concurrent media, evidence and preview work at result render. Legacy waits for manual selection before media load. Render and first-frame increases exceed the proposed 10% review trigger. The additional work is a plausible explanation, not an isolated causal measurement. No duplicate search per measured iteration. First presentation at 0 s throughout for this query. Navigating to account removed the video element. Heap snapshots across reloads do not prove stream cleanup or leak freedom. No hardware recommendations.

## Visual review and accessibility

216 screenshots across 12 states in both themes. CSS sizes 1920×1080, 1440×900, 1280×720, 768×1024, 390×844, 320×740, 1050×800, 1051×800 and 720×450 (200% layout proxy). No measured document overflow. A physical phone, true browser zoom and screen reader review remain open. Touch preview, Escape, reduced motion, keyboard focus restoration and automated accessibility checks exercised. Additional axe scans of both themes on Archive and camera configuration plus light Collections returned no violations.

At 1440 the sign-in action is 461 px against about 462 in V2 and settings rail 274 against about 272. Search playback starts at x475 y275 versus approximately x475 y229 in the reference. The extra row provides real scope and camera context. Production preserves video aspect ratio with letterboxing, distinguishes ranks from confidence and shows stored evidence instead of invented observations. At 390 the player measures 357×201. Sparse camera and collection grids reflect real lab data. Processing and reference health are different workflows, included for navigation comparison only. No hardware telemetry or unsupported switches added. Initial loading capture retained and camera settings and Archive recaptured after data settled.

Review checklist: inspect search and box placement, narrow controls, gallery, Archive, saved clip focus, administration and sign-in. Review the measured latency differences, clock limitations and deployment notes before deciding on release. Keep VITE_ECHO_V2 unset by default. To revert a trial, restore the previous complete bundle with its matching entry document last, keep existing hashed assets while old sessions drain and preserve all database records.

## Deployment and repeat runs

Docker commands from the repository root:

    docker build --target frontend-builder --build-arg VITE_ECHO_V2=1 -t jt-echo6-web:review -f deploy/Dockerfile.backend .
    docker build --build-arg VITE_ECHO_V2=1 -t jt-echo6-final:review -f deploy/Dockerfile.backend .
    docker run --rm --network none --entrypoint python jt-echo6-final:review -c "import json,pathlib;from src.reviewed_text import DEFAULT_POLICY; from src.stage12 import create_app;assert json.loads(DEFAULT_POLICY.read_text())['format']=='group8-reviewed-text-exclusions-v1';print(pathlib.Path('frontend/dist/index.html').read_text().splitlines()[8])"

Both builds and the offline import and policy check passed. Docker and Windows entry documents reference index-CPIbgQBO.js. Full Docker Compose service orchestration was not exercised. Windows used the supervisor module through the existing virtual environment, not a new installer.

Extra test isolation run used npm test -- --workers 2 with separate output directories. Legacy 64 passed and two skipped. Two requests for a simulated timeline preview escaped to the offline Vite proxy during that run. Added a fallback route before the ECHO pass. Two refused session requests appeared during the parallel ECHO run. The production suite uses no Vite proxy. A redundant legacy Firefox-only run on another port stalled under concurrent load and was stopped. The parallel ECHO Firefox search case exceeded 60 s in beforeEach, before the search assertion. No timeout increase or automatic retries. See the separate single-worker log.

The first Windows legacy smoke reached Ready but depended on an obsolete heading. Corrected the browser harness to check Find a missing object and the first result's source instead of a generated camera label. No production heading change.


## Release decision and diagnostics

Hold the merge. Both final Vite builds matched the respective tested assets byte for byte. The extra parallel ECHO pass finished with 87 passed, one failed and two skipped. In the additional Firefox-only single-worker run the first beforeEach also timed out. The runner recorded 111.45 seconds for Navigate versus 0.856 seconds for the browser-level goto event. A second case reported Browser.removeBrowserContext with an undefined session-store window on teardown. These are distinct from a failed ranking assertion. The underlying cause has not been established. The successful original regression runs and independent production runs do not erase these failures.

The revised Windows legacy smoke passed search, playback and authorization, with a 0.9601 s currentTime read during playback of the first 0–4 s window. This is not a presented-frame seek measurement. Two legacy evidence image requests returned 503 during this pass. The server raises this response when generation is busy. The ECHO supervisor pass had no such responses. Thirteen Ready rows in segments.txt include both legacy attempts, the ECHO smoke and the seven original lab rows. Do not treat a successful player assertion as a guarantee that every thumbnail loaded. Investigate preview contention and repeat the Firefox checks on a quiet host before release.

Review package contents include the interactive comparison index, 54 reference comparisons including illustrative states, 31 same-size overlays, a separate results overlay with footage regions masked, enlarged search and navigation comparisons, geometry, checksum manifest, test logs, performance samples, a 16.28 s synthetic walkthrough and the patch relative to 909bc52. No private Tapo imagery, raw authentication data or browser traces in the package.

Final Firefox diagnostic commands in frontend with VITE_ECHO_V2=1 and CI=true:

    npm test -- --project firefox --workers 1 --output ../outputs/echo6/single-echo-ff
    npm test -- --project firefox --workers 1 --trace off --grep "searches footage, opens a candidate" --output ../outputs/echo6/untraced

The full Firefox diagnostic finished with 41 passed, two failures described above and two expected skips. The isolated untraced search assertion passed in 8.0 seconds. The capture bounds case passed in both browsers during the parallel run. This is not a clean full-suite rerun. Keep default tracing and the original timeouts. Review Firefox worker stability independently of the UI before merging.
