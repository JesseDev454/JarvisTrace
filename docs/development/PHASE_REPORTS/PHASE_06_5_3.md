# Stage 6.5.3 — Intelligent footage search integration

**Decision: PASS for integration and scoped playback. Visual approval is pending.** The controlled absent-object query still returned candidates. The run establishes workflow correctness on the isolated fixture. Phase 9 owns formal retrieval accuracy. Stage 6.5.4 and Phase 7 remain suspended.

## Implementation

The checkpoint starts from 21e422a. The footage workspace uses authorized camera names, examples, dates that narrow the recording selector, recording-relative time limits, ranked evidence, and the existing playback routes. Applying dates requires selecting one recording. Unknown capture times are labeled. Raw filenames are available in recording details. Camera and search views distinguish restricted, unavailable, unindexed, and zero-candidate outcomes.

The selected preview opens its associated camera and recording at the settled preview position. If the preview is still seeking, the handoff uses the candidate start. Returning to search restores query, camera, date and clip filters, selected rank, scroll position and the camera offset. The existing keyboard and reduced-motion foundations remain active. The result rail uses the Balanced selection token. Footage remains untransformed. The lightweight native supporting preview and existing camera player preserve actual playback. The prototype-only analysis overlays and appearance-history workspace remain outside this stage.

## Real data and measured results

The isolated PostgreSQL 17.12 database used the existing schema, an administrator, and an investigator restricted to Reception. Two authorized MP4 recordings were uploaded. The Reception test01 clip is 10 seconds at 640 × 360. The second camera uses a distinct 12-second G507 excerpt transcoded to 24 fps. Stage 10 indexed 22 full frames at one-second intervals with OpenCLIP ViT-B/32, using CUDA on the RTX 4060 Laptop GPU (8188 MiB). The workstation has an Intel i7-13620H. Only one-off indexing was used.

| Search | Status | Ranked windows within Reception | Loopback request |
| --- | --- | --- | --- |
| Black backpack | matches | 0–4 s, 4–8 s, 8–10 s | 28,237 ms cold |
| Water bottle | matches | 0–4 s, 4–8 s, 8–10 s | 372 ms warm |
| Backpack on a table | matches | 0–4 s, 4–8 s, 8–10 s | 249 ms warm |
| Red wheeled suitcase | matches | 0–4 s, 4–8 s, 8–10 s | 239 ms warm |
| Black backpack, repeat | matches | 0–4 s, 4–8 s, 8–10 s | 274 ms warm |

Review of the Reception footage samples shows the backpack initially on the chair, then on the table, with the bottle visible near 6 s. The suitcase is absent in the controlled Reception clip. All three suitcase windows are false positives for this test. The first-ranked bottle window ends before the bottle is visible. These observations are fixture-level findings. Retrieval defaults and thresholds are unchanged.

On the final Chromium acceptance run, a warm browser request took 2,541 ms from click to response. Results became observable 84 ms after the response. The three authenticated thumbnails reported resource durations of 2,213–2,312 ms. The decoded selected preview took 2,970 ms. Navigation to the camera heading took 2,542 ms and decoded playback took 2,609 ms. Returning to the selected search took 206 ms. These are single-run loopback observations with test and workstation contention possible. The API-only and browser measurements used different instrumentation. No percentile or continuous workload claims are supported.

Playback started at 4.000 s in both workspaces. The browser-decoded frame PNGs match byte for byte. After seeking to 6.000 s in the camera view, the return preview reopened at 6.000 s with the original camera, date and selected result. The reviewer used keyboard selection and Playwright touch emulation. Physical mobile performance remains unmeasured.

## Authorization

Unfiltered investigator search returned only the assigned camera. Explicitly requesting the other camera returned 403. Restricting by its recording ID returned an empty 200 with zero candidates. The protected thumbnail and playback URL each returned 403 for the investigator. An unauthenticated thumbnail returned 401. The administrator could load the same thumbnail and receive a 206 media byte range.

## Visual verification

The review includes 1920 × 1080, 1440 × 900, 1280 × 720, 768 × 1024, and 390 × 844 production screenshots against the approved populated reference. The 1440 px layout preserves the 284 px result rail, 24 px inter-column gap and 1,068 px preview width. The production preview starts roughly 77 px lower due to the visible examples, filter control and clip metadata. The supporting player, evidence and role-based navigation differ from the prototype. The geometry overlay compares screen edges independently of footage pixels.

Reference Fidelity Enforcer informed the matched captures and measurements. Impeccable and Hallmark informed the angular rail, density and removal of decorative surfaces. The final phone pass moved candidate guidance below the preview and recovered approximately 150 px of vertical space above the footage. Web Design Guidelines informed contrast, focus and responsive checks. React Best Practices and Composition Patterns informed component-local media effects, cleanup and parent-owned navigation state. The existing shared tokens were reused. The visual comparisons remain for the user's approval.

## Regression commands

Run from the repository root.

- Build and typecheck: `npm --prefix frontend run build`. Baseline and final passed. Vite emitted its existing HLS chunk size warning.
- Browser regression: `npm --prefix frontend test` with `CI=true` and `PLAYWRIGHT_CHROMIUM_EXECUTABLE` pointing to installed Chrome. Baseline 34 passed, 2 skipped. Final 38 passed, 2 skipped. Firefox skips the duplicate Chromium-only phone screenshot and axe checks.
- Python: `python -m pytest --import-mode=importlib -q -rs` using the project virtual environment, isolated PostgreSQL connection, `PYTHONPATH` set to the absolute scene-search-prototype directory, `GROUP8_TEST_POSTGRES=1`, and `GROUP8_TEST_MEDIAMTX` pointed at the installed MediaMTX executable. Final 267 passed, 3 skipped, 93 subtests passed. The three skips require legacy sightings.db, Chroma artifacts or laptop footage.
- Real production checks used the built FastAPI-served bundle, Stage 10 indexing at one-second intervals, an isolated database, Chrome and local FFmpeg media.

## Changed files

- `frontend/src/App.tsx`, `api.ts`, `surveillance.tsx`, `foundation.css` and `styles.css`.
- `frontend/tests/e2e/app.spec.ts`.
- Operations guide, project status, architecture decisions, feature parity, test results, known issues and this phase report.

## Remaining work

Search does not poll its catalogue. The camera routes refresh both full catalogue lists every six seconds, which remains a Phase 8 scalability concern. Live startup varied from 3.8 to 12.9 s in the previous loopback check and MediaMTX reported recorder clock-drift resets. Phase 8 must examine both under sustained load. The review package contains screenshots, comparisons, a walkthrough, command outputs and search evidence. The next integration stage requires explicit review.
