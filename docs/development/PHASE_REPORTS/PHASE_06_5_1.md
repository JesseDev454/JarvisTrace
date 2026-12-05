# Phase 6.5.1 — Shared frontend foundation

**Decision:** Ready for visual review. Stage 6.5.2 requires user direction.

## Baseline and boundaries

The integration worktree uses branch `codex/phase-6-5-1-foundation` from production main `36eb177` (scoped recording history and indexed posters). The original checkout had local changes and remains separate.

The production React entry point mounts App.tsx. Startup queries `GET /api/session`; the server issues an HttpOnly, SameSite=Strict cookie. FastAPI serves the Vite bundle, and the existing API protects camera listings, live assets, recorded media, posters and administrator operations. The search page submits the current hybrid request to `POST /api/search` and uses server-issued playback paths. The stage keeps Seek, HLS handling, recording/history contracts, the search default, the experimental crop toggle and tracking intact. MediaMTX still publishes to the existing segment hook and serves HLS through the authorized FastAPI proxy.

## Changes

- `references/jarvistrace-approved/` preserves the exact approved ZIP, its archive and member SHA-256 manifest, and a readable copy of the supplied usability procedure. AGENTS.md points to the complete archive as the visual authority.
- `frontend/src/foundation.tsx` contains the brand, SVG icon set, keyboard-operable account disclosure and reusable feedback. App.tsx uses them in the shared shell and demonstrates the approved controls on Search footage. Account identity and available destinations come from the real session.
- `frontend/src/foundation.css`, `frontend/src/styles.css`, `frontend/src/main.tsx` and `frontend/src/fonts/` implement the shared tokens, locally licensed Manrope and IBM Plex Mono, angular selection and action states, compact navigation, responsive form and focus styles. The old authenticated footer and superseded shell rules were removed.
- `frontend/tests/e2e/app.spec.ts` updates keyboard and navigation expectations and checks the account disclosure and direct restricted route.
- `PROJECT_STATUS.md`, `TEST_RESULTS.md` and `KNOWN_ISSUES.md` link this stage and its outstanding verifications.

## Verification

| Check | Baseline | Integrated foundation |
| --- | --- | --- |
| `npm --prefix frontend run build` | Passed | Passed. Existing lazy HLS chunk size warning |
| `npm --prefix frontend test` | 26 passed, 2 Firefox skips | 26 passed, 2 Firefox skips |
| `python -m pytest --import-mode=importlib -q -rs` | 247 passed, 23 skipped, 81 subtests passed | 267 passed, 3 skipped, 93 subtests passed with PostgreSQL and MediaMTX enabled |

The Python commands ran from the worktree with the project virtual environment and absolute `PYTHONPATH` pointing to its scene-search-prototype directory. The integrated run used `GROUP8_TEST_POSTGRES=1`, `GROUP8_TEST_MEDIAMTX` pointing to the local v1.21.3 executable, and a disposable PostgreSQL 17 pgvector database. Three legacy tests require saved SQLite, Chroma or laptop-video fixtures. Chromium used the installed Google Chrome executable and Firefox used the Playwright browser. The two skipped Firefox cases are the Chromium-only screenshot and accessibility captures.

The real browser used the compiled bundle at loopback FastAPI over PostgreSQL, with no route mocks. An administrator session could list users, create cameras and create a scoped investigator. The investigator could list only their assigned camera. The administrator API returned 403, the other camera's HLS path returned 404 and the direct user-management route showed Restricted access. Unauthenticated recording and poster requests returned 401. A logout and a forced expiry of the review session each returned 401 for recording access. After forced expiry, a reload showed Sign in. Media scope for recorded evidence and poster binding also ran in the backend regression suite.

In the disposable database, an initial search returned 503 because a schema-only copy omitted the default singleton inserted by migration 0006. The production UI displayed an error and kept the search form. Inserting the original default row in the disposable database restored `POST /api/search` to HTTP 200 with `no_candidates`. No production data or settings were edited.

## Visual review

The browser captured Search footage at 1920×1080, 1440×900, 1280×720, 768×1024 and 390×844. The matched approved state is `app.html#search/not_indexed` from the immutable archive. The review folder `outputs/phase-6-5-1/` in the primary checkout contains both captures per width, paired comparisons, overlays, measured boxes, the real browser log and replay scripts. The header and search-toolbar rectangles matched at all three desktop sizes. The tablet toolbar starts 2 px higher. At phone width the header is 2 px taller and the toolbar starts 3 px higher. Axe reported zero WCAG A/AA rule violations in the five captured production states. Both local fonts loaded and each capture fit its viewport width.

Reference Fidelity Enforcer informed viewport matching, visual inspection and geometry overlays. Impeccable informed the critique of tablet title hierarchy, phone navigation spacing and the empty-state composition. Hallmark's static lint flagged the tracked uppercase signature typography, absent Hallmark stamp and stylesheet-local focus check. The approved typography was retained and focus styling is present in styles.css and exercised by Playwright. Web Design Guidelines informed focus visibility, keyboard order, labelled controls and reduced-motion behavior. React Best Practices and Composition Patterns informed the shared disclosure and feedback composition and retention of runtime HLS splitting.

The approved reference has a time-zone control and example search data. Stage 6.5.1 preserves the current server-backed recording selectors and shows the actual contents of the signed-in scope. Fine-grained timestamp display preferences remain for a later screen integration. The result layout, full live camera workspace, synchronized observation overlays and complete camera-to-appearance browser journey remain to be integrated and verified in their respective stages. No participant sessions were conducted. Use the supplied USABILITY.md for formative testing after the relevant workflows are available.

**Next stage on approval:** Stage 6.5.2, beginning with the registered camera directory and authenticated live and recorded playback.
