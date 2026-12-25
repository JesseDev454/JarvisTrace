# ECHO V2 · stages 0–5

The review branch starts from e14fe3e on 25 December 2026. Keep the original workspace and every earlier study. The V2 simulation is the review target for Search Home, Results and their shared header. Permanent visual approval is pending. Local simulation SHA-256 is 7BE4A0223917467AFF33230F6B5519BD033A6C024DE0B3F06B804593895C243D.

## Capability map

| UI | Contract and invariant |
|---|---|
| Sign in | Existing /api/session and /api/login. Server determines role and scope. Stage 5 adapts sign-in to ECHO with no blank login. Logout and expiry clear in-memory recent queries. An optional tab-local first-run marker stores the creating user ID until Finish. |
| Header | Search → #/search, Cameras → #/cameras, Archive → #/recordings. Account exposes secondary settings, theme and sign out. Keep legacy permission checks on all direct routes. Private Collections → #/collections. |
| Home | Search text is required. Examples fill the field. Recent submissions are deduplicated, limited to five, memory-only, and clearable. Dates narrow the recording selector. A date-scoped search requires choosing a matching recording. The backend does not provide a general object-type filter. |
| Results | POST /api/search retains hybrid, limit 10, optional camera_id, video_id, start_seconds, end_seconds and semantic_sources. Preserve /api/search/fine-grained and /api/search/reference-image. Reject unsupported clip time restrictions for these alternative paths in ECHO. Abort superseded requests and guard response application. Display rank only. No new confidence or identity inference. |
| Evidence | Use server-issued playback and evidence URLs. Show capture start plus window offset when available and retain recording-relative bounds. Samples mark actual evidence timestamps. A sampled frame may differ from the first frame of the window. |
| Labels | Only on demand via authorized recording history. Require matching camera, recording, media, source dimensions, browser frame callback and API-verified PTS. Never copy a search response box over arbitrary frames. Hide on seeks and unverified frames. The labels are recorded detections, not guaranteed semantic matches. |
| Investigation | Open the existing camera workspace and preserve query, selection and time on return. Stage 3 extends ECHO to Cameras, the existing camera player and Archive. Stage 5 adds a role-aware settings directory and setup steps. Stage 4 adds private clip references and notes. No video export or model policy change. |
| Cameras | Group the authorized catalogue by site. Distinguish recorded posters from connectivity. Details selects a camera for inspection. Tile opens its workspace. Use the switch rail above 1050 px and compact selector below. |
| Archive | Refresh the camera and recording catalogue together. Filter by camera, site and local date. Show six recordings per page and one protected preview. Open in camera passes the recording ID. Full metadata and gap information stay available on demand. |

## Structural and visual checks

App → TopBar → EchoBrand, main navigation with existing motion rail and AccountMenu. App → SearchPage → home identity, search form, scope selectors, disclosure, recent list or feedback, results list, player, evidence and coverage disclosure. On phones the selected footage precedes the list. Preserve keyboard and reduced-motion behavior. Manrope and IBM Plex Mono remain local. The two supplied waveform SVGs and a separate architectural illustration avoid baking simulation pixels into production.

Dark canvas #101317, text #faf9f7, accent #ebc89d. Light canvas #f7f3ee, text #251f19, accent #805932. At 1440 × 900 the target home input spans x=240–1200 and y=305–377. The capture matches these edges to visual inspection. Three filters follow at y=409. Result list and media columns use approximately 30% and 68% of the inner width. Full evidence frames use contain. Thus the 16:9 Tapo picture has side margins in the wide reference surface. Preserve the native aspect ratio.

Review covered the V2 simulation, supplied measurements and captures. Reference Fidelity Enforcer guided matched-state overlays. Impeccable and Hallmark informed the smaller mobile controls, uncluttered navigation and compact coverage disclosure. Web Design Guidelines and the React skills informed keyboard order, native controls, effect cleanup and conditional rendering. Existing evidence was sufficient for the task. No additional vendor investigation. Style Decoder and Design to Code were unavailable by those exact names. The application was compared directly. Earlier workspace guidance still applies outside this scoped design review.

## Build and rollback

Use Node 24 and the frontend lockfile. From frontend in a fresh PowerShell session:

~~~powershell
npm ci
Remove-Item Env:VITE_ECHO_V2 -ErrorAction SilentlyContinue
npm run build
npm test
~~~

ECHO V2 is the default. To build the legacy interface, set `$env:VITE_ECHO_V2 = '0'` before the build and tests, or use `--build-arg VITE_ECHO_V2=0` for the backend Docker image. To restore ECHO remove any override including frontend .env files or explicitly set 1, then rebuild and redeploy. Keep the previous dist and hashed assets together. The feature is a build selection, not a runtime permission. Never point this test suite at a production database. Review failures in the phase report before deciding on release.

## Stage 4 private references

Apply 0014_echo_collections before serving the opt-in bundle. Use existing authenticated sessions and origin checks. All paths below are relative to /api/collections. Request bodies are JSON. IDs and client-generated request_id keys are UUIDs.

| Method and path | Input | Success |
|---|---|---|
| GET / | — | Array of {id,name,count} with camera-scoped counts |
| POST / | request_id, name (1–100 characters) | {id,name} |
| GET /{id} | — | {id,name,clips} ordered by capture plus offset, unknown capture last |
| PATCH /{id} | name | {id,name} |
| DELETE /{id} | — | {removed:true} including local notes and references |
| POST /{id}/clips | request_id, media_id, start_ms, end_ms, optional note (≤2000 characters) | {id} |
| PATCH /{id}/clips/{clip} | note and/or destination collection_id | {id} |
| DELETE /{id}/clips/{clip} | — | {removed:true} |

Each clip contains id, video_id, camera_id, camera_name, start_ms, end_ms, note, available, nullable capture_start and nullable media_id. Offsets are integers in [start_ms,end_ms) inside one source. Use the protected media route and timeline preview subject to independent permissions. Missing footage disables playback. Revoked cameras disappear. Only the owner controls folder names. Clients reuse the same request_id for an interrupted creation with identical values. A conflicting existing key gives 409, hidden records give 404 and invalid intervals give 422.

## Stage 5 access and settings

GET /api/session is authoritative. Only setup_required=true without a user offers bootstrap. A session failure offers Retry. POST /api/setup/admin accepts display_name, email and password once, returns 201 with user and sets the session cookie. A conflict (409) returns to sign-in. POST /api/login uses email and password. POST /api/logout ends the session. Avoid recording credentials in screenshots and traces.

Both roles can open #/settings and #/account. Administrator-only #/users, #/camera-settings, #/import and #/processing retain the existing protected operations. GET and PUT /api/admin/search-settings keep the crop_search_enabled contract. Do not send camera credentials to the path field. No new privileged public service or fabricated storage measurements.


## [ECHO V2 release review](PHASE_REPORTS/ECHO_V2_6.md)

Closing a saved clip returns focus to its invoking control when still mounted, without scrolling the page. Preserve the real filter and evidence context even where it moves the player lower than the illustrative reference. Test both themes at the five reference widths and around the 1050 px breakpoint. Visual approval remains with the user.
