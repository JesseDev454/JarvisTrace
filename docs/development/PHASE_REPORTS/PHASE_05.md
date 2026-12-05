# Phase 5 — Object movement and interaction

| Gate | Decision |
| --- | --- |
| Object appearance history | PASS for bounded recording-local observations |
| Movement detection | FAIL on the two reviewed relocation cases. Experimental only. |
| Anonymous person-object interaction | CONDITIONAL PASS for local diagnostics only |
| Phase 6 frontend readiness | CONDITIONAL PASS for source-bound history and diagnostic overlays. Action claims and public event search remain gated. |

## Implemented

- src/phase5_movement.py reads a completed Phase 3 report and binds it to a source SHA-256, recording, camera, CFR timestamps and frame bounds. It emits an atomically published movement-v1 artifact with the upstream analysis hash. Each local track has first and last observed timestamps and boxes, original observations, best-confidence representative frame, duration and observation count. Last observed is a historical observation.
- The movement estimator uses five contiguous observations, median-smoothed endpoints and box-relative displacement. At 5 FPS it inspects approximately 0.8 seconds per decision. Small bounded variation is treated as stationary. Large size change and intermediate displacement preserve uncertainty. Missing intervals do not count as movement. An explicit static-camera assertion is required. No physical distances, automatic pan compensation or entry/exit certainty are inferred.
- Experimental person-object analysis looks for close relative position and sustained, similarly directed displacement on both tracks. It is disabled by default and local diagnostics may opt in. Pickup, carrying, placement, ownership and identity labels are unsupported.
- src/stage12.py adds opt-in GET /api/recording-history/{media_id}. It uses existing authentication and camera scope, checks the protected playback source, verifies its digest and returns only a matching configured movement artifact. Optional movement and category parameters filter recording-local metadata. Experimental person associations are excluded from the endpoint. Semantic search and its workspace defaults were preserved. Action phrases remain appearance queries there.
- tools/phase3-diagnostics.html loads the source-bound movement report alongside the video and Phase 3 analysis. It shows first and last appearance, track support, intervals and experimental associations, and seeks to a selected event. The existing track selector and representative crops remain available.
- tools/phase5_evaluate.py replays the controlled Stage 7 review and emits machine-readable evidence. No database migration was required.

## Measured control and failure cases

The Stage 7 review supports two coarse relocation windows and one stationary backpack control. The analyzer returned **0/2** reviewed relocation matches. It detected the stationary desk interval and gave **zero** backpack movement candidates during the reviewed 6–9 s stationary control. Movement-event precision and localization error are undefined with no true-positive move. The Backpack ID split around the transition and the bottle's stable track began after placement. Across the entire controlled clip the analyzer generated no geometric person-object association. That does not establish interaction precision or recall.

The later backpack fragment contains 29 observations from 4.21–9.83 s. Chrome loaded the actual report and selected its stationary interval, seeking to 4.520833 s. The short analysis pass took about 0.75 ms over 50 input samples, excluding decode and inference, with about 46 MiB sampled process RSS. These are single-fixture measurements.

Two adjacent closed 1080p segments from the Phase 2 soak were processed independently. They shared 21 anonymous local ID strings and had zero shared event IDs. A reused local number is not continuity evidence. Synthetic regression checks confirmed jitter stays stationary, a visibility gap breaks the window, uncertain camera motion suppresses movement, a passerby does not generate co-motion with a stationary object, and explicit co-motion can be surfaced locally.

The missing controlled cases require clips in which the objects and their movement are continuously visible. Record a fixed wide view of a backpack relocation and bottle relocation with at least two seconds of rest before and after. Add a same-view pass-by versus carry pair, a temporary occlusion, two visually similar bags that cross, and a camera pan with stationary objects. Review local IDs and event intervals in these clips before scoring false associations. The 180-frame unreviewed pack was not used as verified evidence.

## Retention and usage

The endpoint will not serve a report when the source is missing, expired, modified, or outside the user's camera scope. A stale local report can remain on disk. Existing thumbnail protection remains in place and the new endpoint exposes representative frame positions rather than direct detached crop URLs. Physical detached-artifact deletion and shared workload testing remain Phase 8 work.

From the repository root:

```powershell
python -m src.phase5_movement outputs/phase3/test01-cuda/analysis.json scene-search-prototype/videos/test01.mp4 outputs/phase5/test01.json --static-camera --experimental
python -m tools.phase5_evaluate outputs/phase3/test01-cuda/analysis.json outputs/phase5/evaluation.json
```

For an authorized offline deployment, set JARVISTRACE_MOVEMENT_REPORT_ROOT and store a verified report as MEDIA_ID.json, with MEDIA_ID from the authenticated recording listing. The opaque media ID is specific to the original. Leave static-camera off when uncertain. No shared services were reconfigured. Phase 6 has not begun.

## Verification

The disposable PostgreSQL regression run used GROUP8_TEST_POSTGRES=1, GROUP8_TEST_MEDIAMTX pointing to v1.21.3, and PYTHONPATH pointing to scene-search-prototype. The project virtual environment ran python -m pytest --import-mode=importlib -q -rs. After fixing a missing JSON import caught by the new endpoint test, the complete rerun passed 269 tests and 93 subtests with zero skips. The focused movement and API command python -m pytest -q tests/test_phase5_movement.py tests/test_stage12.py passed 17 tests. The production build passed and Playwright passed 26 tests with two expected Firefox skips. The separate Chrome diagnostic smoke tested the actual local artifact and video.

[Raw evaluation](../../../outputs/phase5/evaluation.json) and [controlled movement report](../../../outputs/phase5/test01.json) are local generated artifacts.
