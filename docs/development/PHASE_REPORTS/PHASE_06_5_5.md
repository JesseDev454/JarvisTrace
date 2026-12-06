# Stage 6.5.5 — Administration and settings integration

## Decision

Functional acceptance passed in the isolated Windows workspace. The user approved this stage in their Phase 7 instruction, closing Phase 6 at checkpoint 80ebb87. The baseline was the approved Stage 6.5.4.1 checkpoint `ff49c49`. Phase 7 proceeds with Stage 7.1 only. Continuous processing stayed disabled and the workspace retrieval configuration was preserved.

## Integrated surfaces

- **Camera configuration.** Added production camera forms, site and group fields, enable and confirmed disable, connection state and live navigation. MediaMTX upstream URLs, credentials, recording segmentation and retention remain in server configuration. The camera form accepts path aliases. Account changes and deletion use only the available production contracts.
- **Recordings and uploads.** The library provides camera and capture-date filters, a readable source label, duration and capture timestamps, indexed extent, protected playback and known recording file size in details. The exact selected recording opens in the established camera workspace. The import form supports a file picker or drop, real byte progress when reported by the browser, server validation and a queue receipt.
- **Processing.** The stored queue shows waiting, processing, completed and failed. Manual retry uses the existing failed-job endpoint. The library identifies recordings without indexed evidence. A job’s optional details can check the protected detection and tracking report on demand.
- **Users, authentication and settings.** Real account creation and camera grants, scoped recording access, session-expiry feedback, account details, authenticated sign-out and browser-local display time zone are linked to the existing API. The experimental crop option remains opt-in. The prototype’s playback quality, automatic processing and account mutation controls have no corresponding web API.

See the [preflight inventory](STAGE_06_5_5_INVENTORY.md) for the actual route and feature boundaries.

## Production verification

- Isolated FastAPI used PostgreSQL and pgvector with migration head `0007_camera_configuration`. Camera registration and account creation ran through production forms. The authorized H.264 upload returned HTTP 202. Its capture time persisted as `2026-12-05T09:30:00+00:00` and the stored file was 1,954,014 bytes. MediaMTX v1.21.3 received the RTSP simulation and the hook registered the 8.042-second segment. Both selected recordings reached Completed and their actual indexed extents were returned.
- The finite existing worker processed the queued recordings, including embedding generation. Measured job times were 83.109 seconds on the cold run and 3.879 seconds on the warm run. Offline CUDA detection and tracking took 10.277 seconds on the upload. The first run could not find optional crop weights in the isolated checkout. After restoring the verified local weights, offline crop indexing completed for both recordings without changing search settings.
- Administrators and scoped investigators searched the uploaded recording through the default hybrid mode, played the protected footage, entered optical analysis and opened the recorded appearance history. The selected frame was 4.208 seconds. FFmpeg source frame 101 was closer to the browser capture than either neighbor. The warm scoped search took 321 ms and successful live playback presented its first frame in 3685 ms.
- Nine administrative method and route pairs denied anonymous requests with 401 and scoped investigators with 403. Unknown camera updates returned 404. Malformed camera input returned 422 without returning a supplied credential. Disabling the assigned camera revoked direct recording and history access with an existing session, and enabling it restored access. The expiry check on the disposable investigator account returned 401 and recovered to the sign-in screen.
- The browser walkthrough initially timed out in a cold search request. The same default profile returned three hits after restarting the disposable lab with cached-model offline mode and bounded CPU threads. The subsequent connected browser checks completed. An initial looped stream produced a non-CFR segment that was correctly rejected by the hook, and the first live-preview attempt exceeded its time limit. The short-GOP H.264 simulation passed live playback. These are local measurements and events. Sustained workload, physical CCTV and relevance accuracy are separate gates.

## Visual and accessibility review

Reference Fidelity Enforcer supplied the matched viewport and geometry comparison. Impeccable helped consolidate the administrative hierarchy around each task. Hallmark’s product design critique was applied to the flat tables, angular form surfaces and limited status cues. Web Design Guidelines supplied the accessibility checklist. React and composition guidance informed the move to dedicated management components and re-use of the common heading, list and dialog patterns. Dialogs and controls use the existing Balanced motion primitives, including reduced motion.

The review archive includes 1920 × 1080, 1440 × 900, 1280 × 720, 768 × 1024 and 390 × 844 captures. At 1440 px, approximate production-minus-reference surface start differences were +1 px for recordings, +5 px for camera configuration, +4 px for settings and +4 px for upload. The reference uses sample rows, preview controls and a timezone selector in the top bar. Production moves its display preference into Settings and uses scoped data and real states. Loading and error images use controlled response delays and failures. The restricted, empty, populated and authenticated playback images use the production services. Automated browser checks exercised the layout, focus restoration and reduced motion. Results do not constitute visual approval or physical-device validation.

## Test commands and outcomes

| Check | Baseline | Final |
| --- | --- | --- |
| `npm --prefix frontend run build` | Passed | Passed, existing HLS chunk size warning |
| `npm --prefix frontend test` | 44 passed, 2 Chromium-only checks skipped in Firefox | 48 passed, 2 expected skips |
| `python -m pytest --import-mode=importlib -q -rs` | 277 passed, 93 subtests passed, 3 legacy fixture skips | 278 passed, 93 subtests passed, 3 legacy fixture skips |
| Production axe | Stage 6.5.4.1 checks recorded separately | 18 desktop and mobile-width scans across administration and authentication with zero violations in the selected WCAG 2 and 2.1 A/AA rules |

The pytest runs used `GROUP8_TEST_POSTGRES=1`, `GROUP8_TEST_MEDIAMTX` set to the installed MediaMTX executable and the absolute prototype `PYTHONPATH`. Browser fixtures and selectors were adapted to the exact playback route and the new account menu. Initial tests caught missing dialog focus restoration, which was fixed. Other early browser failures involved outdated selectors or ambiguous headings, which were corrected and rerun.

## Changed files

- `frontend/src/administration.tsx` and `administration.css` implement the production administration surfaces.
- `frontend/src/App.tsx`, `api.ts`, `foundation.tsx`, `surveillance.tsx` and `types.ts` connect navigation, upload progress, device timezone, session transitions and exact recording selection.
- `src/stage12.py` and `src/stage12_workspace.py` redact submitted validation values and expose authorized file sizes and actual processing update timestamps.
- `frontend/tests/e2e/app.spec.ts` and `tests/test_stage12_workspace_api.py` cover the new flows and secret redaction. The phase report, inventory and continuity documents record the results.

Remaining operational limits include configured rather than browser-editable upstream RTSP credentials, retention and segmentation, no account deletion or editing API, and offline optical processing outside the administration controls. The next milestone is explicit review of this stage.
