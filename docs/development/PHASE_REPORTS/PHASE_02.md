# Phase 2 — Camera infrastructure and recording

Date 2026-12-01. The original [project audit](../../PROJECT_AUDIT.md) is historical. The implementation baseline was the working Stage 12 PostgreSQL workspace, MP4 upload and byte-range playback, idempotent MediaMTX completion hook, and the existing worker. The camera, ingestion and playback sections of the [Verkada research](../../../research/verkada-command/phase-2/README.md) informed distinct status indicators, operator-managed source configuration and gap handling.

## Changes

- `src/stage12_workspace.py`, `src/stage12.py`, `src/camera_infrastructure.py` and `migrations/versions/0007_camera_configuration.py` add persistent camera metadata, admin editing, scoped live assets and real MediaMTX readiness. Verified recordings are cataloged independently from the index, with capture endpoints derived from recorder time and verified duration.
- `src/stage12_ingest.py`, `config/mediamtx/mediamtx.yml` and `scripts/mediamtx_segment_hook.ps1` tighten corrupt-media validation, expose a loopback status API, configure a regular fMP4 HLS variant and retry transient hook errors. The original storage roots, segment token and idempotency keys remain in use.
- `src/recording_retention.py` adds opt-in expiry for age-eligible Ready stream recordings from a named camera. The command defaults to a dry run with explicit per-recording holds.
- `frontend/src/App.tsx`, `frontend/src/types.ts` and the frontend package manifests add camera management, same-origin HLS previews and a recording player separate from indexing status. `src/demo_windows.py` restarts a disconnected simulated publisher with capped backoff while the local services stay running.
- Regression coverage changed in `tests/test_camera_infrastructure.py`, `tests/test_recording_retention.py`, `tests/test_mediamtx_config.py`, `tests/test_stage12_workspace_api.py`, `tests/test_visual_index.py` and `frontend/tests/e2e/app.spec.ts`. [Test results](../TEST_RESULTS.md) record commands and measurements. [Architecture decisions](../ARCHITECTURE_DECISIONS.md) document the API and MediaMTX configuration.

## Release gate

The initial implementation checks covered authorized playback while indexing was queued, registration of a real closed RTSP segment, and live playback with the production bundle in Chromium and Firefox. The subsequent rollout applied `0007_camera_configuration` to the demo workspace with a verified backup. See the final verification section of [test results](../TEST_RESULTS.md) for the rollout checks. Physical camera commissioning remains a separate operational task. Detection and tracking remain a later phase.

## Final decision — CONDITIONAL PASS

The data-preserving migration, recording continuity, one-camera recovery, scoped concurrent playback and retention holds were verified. Both streams ran concurrently for more than 20 minutes and all **42** segments reached Ready. The rollout corrected two issues in `src/stage12.py` and `src/camera_infrastructure.py`, with regression coverage in `tests/test_visual_index.py` and `tests/test_camera_infrastructure.py`.

Phase 3 can safely begin as isolated development. Shared-workstation rollout of continuous tracking remains conditional on measuring the combined workload and improving playback latency under load. The tested end-to-end historical seek took as much as 15.78 seconds, and sampled host memory use reached 14.41 GiB. Physical camera commissioning remains deferred. Phase 3 has not started.
