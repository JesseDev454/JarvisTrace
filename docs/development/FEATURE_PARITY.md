# Surveillance workflow coverage

[Stage 8.4.4](PHASE_REPORTS/PHASE_08_4_4.md) keeps automatic indexing limited to controlled evaluation. A sustained single feed indexed all 21 finalized segments and met the search and seek targets. Protected timeline and repeat optical interaction issues keep that profile at a bounded result. Dual-feed automatic indexing remains experimental.

[Stage 8.4.3](PHASE_REPORTS/PHASE_08_4_3.md) preserved all 58,080 frames in sustained simulated capture. Durable recording and authorization passed. Sustained search availability and responsiveness remain below acceptance.

[Stage 8.4.2.2](PHASE_REPORTS/PHASE_08_4_2_2.md) verifies an isolated MPEG-TS capture and durable MP4 finalization path with exact clean-exit frame equivalence. Search queues a bounded number of overlapping requests in one API process.

[Stage 8.4.2.1](PHASE_REPORTS/PHASE_08_4_2_1.md) adds private scratch recovery at an eligible startup, with distinct process identities and scoped evidence retention. The production fMP4 recorder still loses its final pending video sample.

[Stage 8.4.2](PHASE_REPORTS/PHASE_08_4_2.md) supports opt-in single-slot segment processing with shared decoded samples, atomic publication and operator-confirmed receipt recovery. Sustained multi-camera readiness remains open.

[Stage 8.4](PHASE_REPORTS/PHASE_08_4.md) verified dual simulated 1080p capture, protected investigation and controlled recovery. Sustained indexing and protected media latency remain below the release standard.

[Stage 8.3](PHASE_REPORTS/PHASE_08_3.md) provides private generated posters, timeline previews and verified representative crops, plus WebP search images from existing indexed evidence. The investigator can choose between intersecting verified observations.

Stage 8.2 adds authenticated search-model readiness while preserving camera playback during initialization. Reviewed-text search skips MiniLM when authorized footage has no compatible evidence. See [Stage 8.2](PHASE_REPORTS/PHASE_08_2.md).

Controlled finalized-segment processing now publishes verified recording-local observations and frame embeddings together. Live single-camera and short two-camera checks passed. Sustained-workload readiness remains open. See [Stage 8.1](PHASE_REPORTS/PHASE_08_1.md).

Connected historical investigation resolves authorized overlaps, continues at exact recorded boundaries and requires an explicit jump over gaps. Evidence and undo context remain recording-scoped. See [Stage 7.3](PHASE_REPORTS/PHASE_07_3.md).

Camera timeline coverage now includes separate recorded, indexed, selected search, verified sample and gap lanes. The same authorized workspace serves verified frame previews and retains explicit same-recording seeking. Verify measured outcomes and exclusions in [Stage 7.2](PHASE_REPORTS/PHASE_07_2.md).

| Workflow | JarvisTrace Phase 2 |
| --- | --- |
| Camera commissioning | Stable IDs, source aliases, location and grouping are supported in the migrated workspace. Verified with local simulated cameras. Physical commissioning remains deferred. |
| Live and historical access | Scoped 1080p HLS and historical Range playback were verified during concurrent use and camera recovery. Under-load historical playback latency remains above the provisional target. |
| Capture continuity | Two 1080p feeds ran concurrently for over 20 minutes. All 42 segments reached Ready with the 60-second default. The unaffected feed had no observed gap over one second. |
| Retention | Staging expiry is configurable. The per-camera managed preview and explicit holds were verified against existing footage by checking that its SHA-256 stayed the same. |

See [camera research](../../research/verkada-command/phase-2/research/camera-infrastructure.md) for vendor evidence and the distinction between documented behavior and proposed equivalents.

Phase 3 adds recording-scoped offline detection and anonymous track reports, with local diagnostic playback. Adjacent segment and continuous tracking parity remain open.

Phase 3.1 quantified detection and sampled track associations on three controlled frames. Broader class accuracy and segment continuity remain unverified.

Phase 4 adds four explicitly selectable evidence profiles and recording-local rank fusion. Continuous track indexing and representative quality remain unverified.

Phase 4.1 measured source-profile ranking and concurrent isolated indexing/search/media access. Reliable rejection of verified absent queries remains an open retrieval requirement.

Phase 4.2 adds explicit versioned floor requests, unavailable-footage handling, and managed expiry of searchable derivative vectors. Reliable rejection remains unverified for default rollout.

Phase 5 adds recording-scoped appearance history and local diagnostic event overlays. An authenticated recording can return a poster when a matching indexed frame is available.

## Stage 6.5.3 — Investigator search

| Workflow | Verified production behaviour |
| --- | --- |
| Natural-language footage search | Scoped ranked windows with authorized thumbnails, recording-relative times and playable source footage |
| Date and time selection | Local capture dates narrow the recording selector. Clip-relative time bounds are passed to the existing search route. |
| Search-to-camera navigation | Opens the associated camera and recording at the preview offset. Return restores the selected result and playback offset. |
| Result quality | A controlled absent query still returned three windows. Formal retrieval accuracy remains Phase 9 work. |

## Stage 6.5.4
Recorded optical overlays use a presented-frame callback and a matching stored detection. Appearance history is recording scoped, with protected representative crops and sampled trajectory markers. Cross-recording continuity and claimed actions remain outside the implementation.

## Stage 6.5.4.1
The investigation view preserves the playback element and reveals an object-focused history, recording-local coverage, protected representative image, and paginated sample navigation. Coverage marks recorded evidence and gaps without inferring continuous visibility. Approval of the visual integration is pending.

## Stage 6.5.5

Production now provides camera configuration, scoped recording filters and playback, measured upload progress, processing status, account creation and device-local time zone. Stream credentials, recorder controls, account mutations and continuous processing remain outside the web interface.

## Phase 7.1

The existing player verifies optical observation and representative image timestamps against decoded source presentation time. Recorded and indexed gaps have distinct interval calculations. The advanced timeline, protected timeline previews and automatic cross-recording navigation remain future work.

## Gate B · isolated R&D · 12 December 2026

Native simulated RTSP to fine-grained search and playback verified in isolation. Physical CCTV and complete container stack pending. [Handover](../rd/GATE_B_HANDOVER.md).


### Isolated Gate B review · 12 December 2026

Isolated Linux MediaMTX restart and hook delivery passed with a test receiver. Native vision workflow passed independently. Containerized application parity unverified. [Evidence](../rd/GATE_B_REVIEW.md)


### Gate D research checkpoint

The isolated scorer distinguishes a scene hit from a localized object. Real action correctness and physical generalization are unverified. [Gate D report](../rd/GATE_D_REPORT.md)


### [ECHO V2 stages 0–2](PHASE_REPORTS/ECHO_V2_0_2.md) · 2026-12-25

Search, themes, scoped recordings, preview labels and context return connected. Object-type filtering and Collections unavailable. Existing camera and Archive views preserved.


[2026-12-25 · ECHO V2 Stage 3](PHASE_REPORTS/ECHO_V2_3.md) — Recorded camera tiles, camera switcher, archive filters and protected preview linked to existing investigation. No Collections.

## [ECHO V2 Stage 4](PHASE_REPORTS/ECHO_V2_4.md)

ECHO V2 supports private collections, notes, chronological clip selection, move and protected playback. Sharing and file export are outside Stage 4.

## [ECHO V2 Stage 5](PHASE_REPORTS/ECHO_V2_5.md)

Settings, account access, upload, queue and camera management use ECHO. Server-managed storage is informational. RTSP testing and account editing remain unavailable.


## [ECHO V2 Stage 6](PHASE_REPORTS/ECHO_V2_6.md)

Both modes returned the same three backpack window starts on each of two simulated paths. ECHO additionally demonstrated protected save, reload, playback, focus return and revocation. No fresh live Tapo claim.

## [Stage 6 Firefox and image follow-up](PHASE_REPORTS/ECHO_V2_6_FIXES.md)

Both modes validated decoded top thumbnails against a real API and both recorded paths. All 68 thumbnail burst requests decoded and a restricted warm-cache read returned 403.


## ECHO V2 default build

Development, local production and the backend Dockerfile now select the same ECHO interface by default. Search, playback and camera permissions are unchanged. See the [release check](PHASE_REPORTS/ECHO_V2_DEFAULT.md).
