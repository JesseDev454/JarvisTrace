# Phase 6.5.M.3 — Balanced motion integration

The shared motion foundation is ready for review on the integration branch. Stage 6.5.1 remains available at `a36ccae`. The approved Phase 6.5.M.2 archive is identified by hash in the [Balanced motion reference](../../../references/jarvistrace-approved/BALANCED_MOTION.md). Stage 6.5.2 and Phase 7 remain paused.

## Changes

- `frontend/src/motion.ts` uses a layout effect to animate the temporary navigation rail. Route changes, a reduced-motion preference change, window resize, and unmount cancel the animation. The current link remains available with its static indicator throughout.
- `frontend/src/motion.css` defines the approved 135, 160, and 220 ms timings. It adds the navigation and focus edges, button press geometry and account-sheet reveal. The account sheet presents its controls immediately when keyboard focus enters.
- `App.tsx`, `main.tsx`, and `styles.css` connect the rail and stylesheet and replace the old button press translation. No animation library was added.
- `frontend/tests/e2e/app.spec.ts` covers animation interruption, reduced motion, keyboard access, and operation without native animation APIs.
- `AGENTS.md` and the approved motion reference record the interaction authority. The standalone return-to-search polish lives under `outputs/phase-6-5-m-3/polished-reference` in the primary checkout. It restores the selected result immediately and animates its rail. Other shared text transitions show only their incoming label.

The current React foundation uses CSS and the Web Animations API. It keeps route commits synchronous and requires no View Transitions API for navigation. The current production playback and retrieval code remain separate from animation. Camera and investigation motion will be integrated with the corresponding screens and verified recording metadata.

## Verification

- `npm --prefix frontend run build` passed typechecking and bundling. The existing HLS chunk-size warning remains.
- `npm --prefix frontend test` passed 30 Chromium and Firefox tests. The two existing Chromium-only checks were skipped in Firefox. The run set `CI=true` and `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to the installed Chrome executable.
- `python -m pytest --import-mode=importlib -q -rs` passed 267 tests and 93 subtests, with three legacy artifact skips. The run enabled PostgreSQL and MediaMTX using a disposable pgvector database and the installed MediaMTX executable. It ran from the integration worktree with its scene-search-prototype directory on PYTHONPATH and the project virtual environment.
- Chromium recorded the real production bundle with FastAPI and PostgreSQL. The measured header, navigation and search controls matched the original foundation at 1920 × 1080, 1440 × 900, 1280 × 720, 768 × 1024 and 390 × 844. Axe reported zero violations for the Search and open Account states at desktop and phone widths.
- The standalone browser check returned from appearance history with one visible selected label, the same query and camera and verified footage at 00:08. The restored label used no shared snapshot.
- The original and new bundles used the same FastAPI and PostgreSQL instance and account while profiling. Across three alternating warmed Chromium trials per variant, the median 95th-percentile requestAnimationFrame interval was 6.2 ms for Stage 6.5.1 and 6.3 ms for the motion foundation. Each run contained one frame interval above 33.33 ms. The median layout count was 7 and 10 respectively. The measured workflow includes real route data requests and is a desktop sample. Physical phone performance and continuous indexing or processing load remain unmeasured.

Screenshots, both recordings, geometry and profile data are in `outputs/phase-6-5-m-3` in the primary checkout. Review the production motion before continuing to Stage 6.5.2.
