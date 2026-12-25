# ECHO V2 Stage 5 — Sign-in, administration and first run

Review branch feature/echo-v2 from a130245. User approval is pending. Stage 6 and merge are outside this checkpoint.

## Implementation

- frontend/src/App.tsx integrates first-run and recovery states into the existing session lifecycle. Only an affirmative setup_required starts setup. Account-service failures offer Retry. A concurrent setup loser clears the password and offers normal login. Management-list errors and initial recording-list responses have separate state in ECHO.
- frontend/src/echo/Access.tsx, access.css, entry.png, Shell.tsx and echo.css extend the opt-in identity. Sign-in uses real credential validation, a password visibility control, generic failure messages and the outer architectural regions of the user's ECHO V2 assets/07.png. The simulation's demo sign-in, hardware specifications, users and connection results are excluded.
- frontend/src/administration.tsx keeps existing account creation, camera grants, configuration and processing workflows. The contextual navigation exposes administrator links only to administrators. Settings keeps the time zone, role-specific controls and the existing advanced crop search switch. The account menu retains theme and sign-out controls. Advanced profile choices remain in Search. No API, data model, recording configuration, retrieval or inference changes.
- frontend/tests/e2e/echo-admin.spec.ts and app.spec.ts exercise sign-in, interrupted first run, refresh, concurrent setup conflict, expired sessions, failed access checks and investigator direct navigation. The password field uses an exact label to distinguish the visibility button.

## First run and operations

The five steps check public session readiness, explain storage, create the administrator, register optional cameras and open the workspace. Readiness says nothing about GPU, capacity or capture. No public hardware or storage queries. An authenticated camera-stage refresh resumes using a tab-local user ID on the camera-settings route. This marker grants no rights. If browser storage is unavailable or the tab is lost, sign in normally and use camera configuration. A lost response after account creation requires refresh or login. Do not reset a populated installation.

A completely empty database failed baseline adoption as expected. On a separate PostgreSQL database with pgvector, restored just the schema of video_recordings, scenes, frame_candidates and temporal_window_index with associated sequences from the review copy. Applied migrations through 0014 and repeated the workflow using a second empty workspace restored from that migrated schema. The original populated copy on port 8786 still returns setup_required=false. Ports 8787 and 8788 were temporary local servers and have been stopped.

## Evidence

- npm ci reported zero vulnerabilities. npm run build included TypeScript and Vite. The existing HLS chunk warning remains. With the flag off, the isolated frontend copy on port 5196 passed 64 browser tests with two expected Firefox skips. This run preceded the last ECHO-only color and catalogue-state corrections.
- Backend command python -m pytest --import-mode=importlib -q -ra --ignore=outputs with GROUP8_TEST_POSTGRES=1 and GROUP8_TEST_MEDIAMTX configured against jt_echo_suite_2512 passed 427 tests and 93 subtests in 103.01 seconds. No backend edits.
- Earlier ECHO browser runs caught an ambiguous password locator and insufficient contrast in upload hints and processing details. Fixed both color issues and restored gold primary actions after inspecting the screenshots. Vite test logs include refused fixture proxy requests to port 8770. Real verification used separate FastAPI servers.
- Both real Chromium setup races returned one 201 and one 409. In the second run, an administrator created an upload-only camera and investigator, reloaded records, edited the camera location, persisted Africa/Lagos, and the investigator logged in. Users, jobs and search settings each returned 403 for the investigator. Re-bootstrap returned 409. Sign-out cleared the server session. The randomized credential did not appear in the captured browser console or web storage. Real checks did not record traces. This is bounded evidence, not a guarantee about arbitrary proxies or browser extensions.
- Local outputs/echo/verify5b.log contains axe checks for both themes on six management routes, login, public setup steps and both creation dialogs. No violations reported for the selected rules. The local stage5.html index includes full captures and reference comparisons with enlarged regions and same-size overlays. The main dark captures cover 1920, 1440, 1280, 768 and 390 px widths. Light variants cover 1440 and 390 on login and administration. No page-width overflow recorded. Test data is disposable.

## Visual and functional review

Reference Fidelity Enforcer guided matched-state comparisons and reference hashes. Impeccable informed density and readable hints, Hallmark informed the removal of unsupported badges and metrics. The React and composition guidance informed shared form behavior and layout composition. The supplied ECHO reference was sufficient without additional external research. Watch, Style Decoder, Design to Code and Web Design Guidelines were unavailable under those names. Used local reference CSS, Playwright and axe directly.

At 1440 px the sign-in form is approximately 461 px wide against 462 px in the reference. The settings sidebar is about 274 px against 272 px. The extra navigation entries reflect actual routes. Camera registration keeps the existing secure path-only dialog instead of collecting RTSP secrets. The service does not expose live connection tests, direct disk configuration, user editing or a protected-clip retention exception. Sign-in requires real credentials. Verify the sign-in form, account navigation, investigator restrictions, camera registration, theme and time zone before approval. Physical phone testing and manual accessibility review remain open. Roll back by building with VITE_ECHO_V2 unset.

## Final regression

Final ECHO run with VITE_ECHO_V2=1 passed npm run build and npm test -- --output ../outputs/echo/tests5final. Chromium and Firefox passed 88 tests in 3.5 minutes with zero failures and two expected Chromium-only checks skipped in Firefox. Both local hostnames served the current build. All 108 images linked by the local review page resolved.
