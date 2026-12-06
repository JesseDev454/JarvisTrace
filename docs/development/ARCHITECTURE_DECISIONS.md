# Architecture decisions

Stage 8.2 uses process-local OpenCLIP and YOLO caches with fresh trackers per recording. PostgreSQL fences successful publication at commit with a wall-clock lease check. See [the lifecycle](PHASE_REPORTS/PHASE_08_2_LIFECYCLE.md).

Stage 8.1 extends the existing PostgreSQL queue and one-worker process. It replays durable recorder-completion receipts, atomically commits observations with required index coverage, and does not infer finalization from files still being written. See [the lifecycle contract](PHASE_REPORTS/PHASE_08_1_LIFECYCLE.md).

Stage 7.3 keeps capture-time selection and the viewport in the camera workspace. A new source changes the recording-player identity, which disposes the old decoder and optical state. Exact-frame verification remains stage-local and protected previews retain the Stage 7.2 contract. See [the playback specification](PHASE_REPORTS/PHASE_07_3_SPEC.md).

Stage 7.2 derives camera coverage from the existing permission-scoped recording catalogue. The browser uses the Stage 7.1 presentation event for the absolute playhead and makes preview requests only after a stable time selection. The preview API caches small JPEGs and private digest-bound snapshots, with current authorization enforced before lookup and again before response. See [Stage 7.2](PHASE_REPORTS/PHASE_07_2.md).

## Phase 2 camera and recording contracts

```mermaid
flowchart LR
    RTSP["Authorized RTSP or simulator"] --> MTX["MediaMTX"]
    MTX --> STAGE["Closed fMP4 segment"]
    STAGE --> HOOK["Completion hook"]
    UPLOAD["Administrator MP4 upload"] --> INGEST["Validate and hash"]
    HOOK --> INGEST
    INGEST --> STORAGE["Managed media"]
    INGEST --> DB["PostgreSQL recordings and jobs"]
    DB --> WORKER["Existing indexing worker"]
    STORAGE --> HTTP["Authenticated Range playback"]
    MTX --> LIVE["Scoped HLS and readiness"]
```

The app stores aliases only. Configure explicitly authorized RTSP upstreams under `paths` in a private MediaMTX configuration or via its environment overrides. Use a unique alias with `source: rtsp://...`, `rtspTransport: tcp` and `sourceOnDemand: no` for continuous capture. Restrict upstreams to known camera hosts. Browser-ready H.264 is the supported baseline. Transcode incompatible authorized feeds upstream before publishing. Keep the bundled listeners on loopback and keep upstream credentials out of Git and browser responses.

| Request | Successful response |
| --- | --- |
| `GET /api/cameras` | `{cameras: [...]}` for the signed-in scope. Rows carry `camera_id`, `name`, `source_type`, `mtx_path`, `enabled`, `location`, `camera_group`, `connection_status`, `connected_since`, `live_url` and the legacy relative `searchable_until`. Readiness can be `online`, `offline`, `unknown`, `disabled` or `upload only`. |
| `POST /api/cameras` | Administrator sends `camera_id`, `name`, optional `source_type`, `mtx_path`, `location` and `camera_group`. Returns 201 with `{camera: ...}`. ID and stream alias must be unique. |
| `PATCH /api/cameras/{camera_id}` | Administrator sends any of `name`, `location`, `camera_group`, `enabled`. Null clears location/group. Returns `{camera: ...}`. Disabled cameras reject new uploads and hook events and disappear from investigator scope. Administrators can still access historical footage. Disabling the app camera leaves the MediaMTX source running until its operator disables it. |
| `GET /api/cameras/{camera_id}/live/{asset}` | Scoped HLS playlist or segment from the configured loopback MediaMTX HLS server. Start with `index.m3u8`. Subsequent asset URLs may carry the MediaMTX `session` UUID query. Every asset request checks the JarvisTrace session and camera scope. The browser uses HLS.js with a native fallback. |
| `POST /api/recordings/upload` | Administrator sends multipart `file`, `camera_id` and optional `capture_start_local` and `capture_timezone`. Returns 202 with the queued recording and job identifiers. |
| `POST /api/mediamtx/segment` | Local bearer-token hook sends JSON `path` and `segment_path`. Returns 202 with `video_id`, `job_id`, `status` and `duplicate`. Transient errors are retried with bounded delays; invalid files and out-of-root paths are rejected. |
| `GET /api/recordings` | Scoped `recordings` list. `playback_status` and `playback_url` describe local media. `status` and `coverage` describe indexing. `capture_start` and exclusive `capture_end` are UTC ISO timestamps or null. End is start plus probed duration. |
| `GET /media/{media_id}` | Authenticated MP4 bytes with HTTP Range support. Missing or changed content fails playback verification. |

Camera status is MediaMTX path readiness sampled on request. Historical file availability and index readiness are independent. The MediaMTX filename timestamp represents local recorder time. Uploads use the supplied capture clock. Absolute alignment to an upstream camera clock is uncalibrated.

The hook posts to loopback port 8770 by default. Set `JARVISTRACE_MEDIAMTX_HOOK_PORT` when running an isolated API on a different local port. The hook and API share the existing token and recordings-root configuration.

Default segment target is 60 seconds. MediaMTX closes at compatible frame boundaries or source end, so actual lengths vary. Configure `recordSegmentDuration` globally or per path. Set `recordDeleteAfter` only for staging once the operator has a reconciliation policy. The managed copy uses a separate path.

Managed expiry is an explicit operator task. It selects aged, Ready segments from one named camera and requires the canonical managed filename and original content hash before removing the local original. The command defaults to a preview. Use `--hold VIDEO_ID` for footage exempt from cleanup. Uploads, pending or failed jobs, undated footage, other cameras and legacy files are excluded. Historical metadata is retained. Apply mode removes the original and its matching visual embeddings. The recording listing then shows playback unavailable and indexed false. The completed job status remains Ready. Shared thumbnails and detached analysis files remain on disk, with stale web evidence links blocked when the source is unavailable.

## Phase 3 offline job boundary

A single process decodes selected CFR frames and applies YOLO once per sampled frame. Both trackers consume that same detector output for comparison. The investigation UI can inspect the persisted attachment files without requiring the demo stack or changing the production search database. Each source/rate pair has an independent report, and a segment boundary always starts a new tracker context. The report stores the model checksum, exact installed tracker settings and recording-relative timestamps.

## Recording-local investigation evidence

- `GET /api/recording-history/{media_id}` accepts optional `movement` and `category` filters and returns source-bound observations. Set `JARVISTRACE_MOVEMENT_REPORT_ROOT` to the local report directory. The API verifies authentication, camera scope, the recording hash and the artifact binding. It excludes experimental person-object events.
- `GET /media/{media_id}/poster` returns an authenticated JPEG up to 480 × 270 pixels. The lookup uses the recording ID, camera and original source hash. The frame artifact must be available within an evidence root and pass checksum verification. A missing source or frame returns 404. The endpoint serves a still from recorded footage.

## Stage 6.5.3 — Search scope and camera handoff

The existing search route accepts a camera, one recording, and recording-relative time bounds. Local capture dates narrow the authorized recording selector. Searches with capture dates require one selected recording so ranking runs over the requested scope in the existing API. A recording with unknown capture time is available without a date filter.

The camera handoff uses the selected result's camera and recording identifiers and carries its playback position in workspace state. The camera route resolves the recording against the authorized catalogue. The return action restores the selected result, filter values, scroll position, and latest settled camera playback offset.

## Stage 6.5.4
Use the existing recording-history endpoint and exact presented-frame time for optical alignment. Keep resume offsets separate from frame proof. Derive a representative crop only from hash-verified source bytes and after checking recording access.

## Stage 6.5.4.1
The camera workspace owns the focused layout and disclosure. The existing player retains the selected track and frame lifecycle. History pages bound the displayed sample controls while preserving the current server response and protected representative crop contract.

## Stage 6.5.5

Administrative screens share the approved shell and reuse existing scoped endpoints. Validation responses omit submitted values. The recordings API exposes file size for available verified media, and jobs expose actual UTC update times. Optical analysis status is checked on demand against the existing protected report endpoint.

## Phase 7.1

Use offset-bearing capture intervals for a camera clock, recording-relative browser bounds for playback, and verified source PTS for optical evidence. Reconcile stored frame ordinals against the decoded stream before exposing tagged observations. The UI merges overlap for coverage and does not merge recording identities.
