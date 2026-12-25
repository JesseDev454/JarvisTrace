# Known Phase 2 limitations

[Stage 8.4.4](PHASE_REPORTS/PHASE_08_4_4.md) retains the dual-feed throughput failure with investigator traffic disabled. The full single-feed trial missed the protected timeline endpoint target and logged repeat optical click timeouts. Each fresh simulated feed showed about 0.5 seconds of overlap in absolute capture metadata at its first segment boundary, with matching publisher and recorder packet counts. Workstation isolation, CPU thermal attribution and the cause of the accelerated late-run degradation in Stage 8.4.3 remain open.

[Stage 8.4.3](PHASE_REPORTS/PHASE_08_4_3.md) ended with six unfinished indexing jobs. Warm search, visible preview and protected derivative p95 missed the original targets. Shared-host contention remains unisolated, and automatic retention of original transport footage needs approval.

[Stage 8.4.2.2](PHASE_REPORTS/PHASE_08_4_2_2.md) resolves clean tail loss in the isolated MPEG-TS candidate. Protected derivatives miss the 300 ms p95 target. Abrupt publisher sent-frame counts and sustained TS storage lifecycle remain open.

[Stage 8.4.2.1](PHASE_REPORTS/PHASE_08_4_2_1.md) reproduced fMP4 recorder tail loss on MediaMTX v1.21.3 and v1.22.1. MPEG-TS passed short clean-exit frame comparisons and remains a candidate for a durable conversion path. Warm search, visible previews and protected derivative p95 missed their targets in the ambient repeat.

[Stage 8.4.2](PHASE_REPORTS/PHASE_08_4_2.md) reproduced a missing last frame per publisher in MediaMTX v1.21.3 fMP4. Graceful FastAPI shutdown clears its snapshots, while hard stops can leave scratch. One warm search probe returned 503 and protected timeline preview latency exceeded the provisional target. Strict host isolation and an active-render comparison remain pending.

[Stage 8.4](PHASE_REPORTS/PHASE_08_4.md) recorded a growing backlog, 3.23 s warm-search p95, protected preview targets exceeded, and one missing final frame per camera. Forced shutdown left scratch artifacts. The isolated sustained baseline and authorized active-render comparison remain pending.

Stage 8.3 still misses the 300 ms warm p95 gate for some protected image requests. Source Range snapshots and some legacy demand decodes remain. A keyboard seek in Firefox presented an early frame on both the baseline and candidate. Sustained throughput, physical mobile latency, and broader small-object visual validation await later review. See [the measurements](PHASE_REPORTS/PHASE_08_3.md).

Opt-in model prewarming still leaves a visual readiness interval. Overlapping optical pointer targets, larger media and preview optimization, and sustained performance remain open. See [Stage 8.2](PHASE_REPORTS/PHASE_08_2.md).

Stage 8.1 previews and normal startup settings are preserved. Cold model initialization, spool notification loss before durable publication, orphan derivative cleanup and sustained worker/recorder capacity remain open. See [the Phase 8 backlog](PHASE_REPORTS/PHASE_08_PLAN.md).

Stage 7.3 playback can exit fullscreen when the browser replaces its video element. Existing preview contention and long-file/concurrent load measurements remain Phase 8 work. See [Stage 7.3](PHASE_REPORTS/PHASE_07_3.md).

Stage 7.2 uses a recording-local preview cache with bounded entries and one decoder per API process. Cold recordings still need one digest-bound source copy. Native callback support is required for the presented-time cursor. Playback across clip boundaries and sustained long-GOP or multi-user verification remain open. See [Stage 7.2](PHASE_REPORTS/PHASE_07_2.md).

- Managed originals have operator-run expiry. Automated scheduling, persisted evidence holds and expiry of index derivatives remain open.
- Control and media listeners trust the local workstation. Hardware-camera commissioning and automatic recovery of closed files after all hook retries fail remain unverified.
- A configuration change in the app does not stop an independently running publisher or MediaMTX upstream. Operators manage the transport separately.
- Recorder-clock timestamps and probed duration support per-camera playback. Upstream clock alignment and frame-accurate cross-camera continuity require calibrated fixtures.

Phase 3 lacks frame-level ground truth for detector and tracker accuracy. CFR inputs are required. Continuous tracking under concurrent playback and multi-camera recording remains unverified.

The Phase 3.1 workstation required launching the per-user Docker Desktop installation before the database was reachable. The manual pilot covers three categories and does not establish track continuity through occlusion.


Phase 3.2 has 180 pending review frames. Dense identity labels, persistence recovery and retention automation, and the sustained full combined workload remain open.

Phase 4 still needs adjudicated positive and absent-object benchmark queries, shared-workload validation and a coordinated derivative retention policy.

All Phase 4.1 profiles surfaced both verified negative descriptions without acceptance thresholds. Any new profile cutoff requires a separate calibration set and fresh validation.

Phase 4.2 needs paired attribute distractors and independent labeled sources. Physical cleanup of shared crops and detached tracking artifacts remains open. Sustained deployment validation is deferred to Phase 8.

Phase 5 missed relocations where object IDs fragmented or observations began after the event. Movement estimates require a verified fixed view. Posters require an available source recording and matching indexed full-frame evidence.

## Stage 6.5.1

Stage 6.5.1 covers the shared shell and search controls. The full camera-to-appearance production browser journey, time-zone controls and formative human testing remain open. A schema-only database copy needs the default workspace search settings row normally created by migration 0006. See the [Stage 6.5.1 report](PHASE_REPORTS/PHASE_06_5_1.md).

## Stage 6.5.3

- In the isolated Stage 6.5.3 fixture, the four representative queries all returned the same three Reception windows. Ranking and threshold defaults are unchanged. Formal retrieval accuracy remains Phase 9 work.
- Cross-recording capture-date search requires a broader server-side scope contract. The current interface filters the recording picker by date and submits one recording.
- The camera directory and detailed camera route poll the full authorized catalogue every six seconds. Search itself performs no catalogue polling. Large catalogues and simultaneous investigator sessions require load testing.
- Stage 6.5.2 observed 3.8–12.9 seconds for loopback live startup and MediaMTX recorder clock-drift resets. Both remain Phase 8 measurement and reliability requirements.

## Stage 6.5.4
Overlay alignment requires both a browser-presented frame and stored detection evidence. Sparse samples and unsupported callbacks leave footage playable without targets. On-demand representative crops verify the source before decoding. Dense history workloads and physical phone performance remain unmeasured.

## Stage 6.5.4.1
Phase 7 should address exact representative crop verification for variable-frame-rate recordings. Phase 8 should measure source hashing, temporary recording copies, repeat crop generation and large history responses under sustained load. The current 12-sample pages bound visible controls; the full recording-local response still loads into memory. Physical mobile verification remains outstanding.

## Stage 6.5.5

Administration has no web API for camera removal, account editing or deleting, recording retention, playback quality or starting offline detection. Short-GOP H.264 loopback playback passed, and one stream-copy segment failed the CFR guard. Physical CCTV and sustained concurrent workloads remain unverified.

## Phase 7.1

VFR upload and MediaMTX import remain unsupported. Legacy evidence is rejected when stored times disagree with actual source PTS. Complex edit lists and physical browser devices remain unverified. Large history payloads, verified source copies and on-demand decode costs are Phase 8 work.

## Gate B · isolated R&D · 12 December 2026

M-02 has bounded native evidence. Full Linux Compose, prompted detector dependencies, full mixed-load reranking, retention, cross-process GPU admission and B1 physical sessions remain open. No unconditional Level 5. [Handover](../rd/GATE_B_HANDOVER.md).


### Isolated Gate B review · 12 December 2026

Background GPU pressure prevents an idle baseline. Counterbalanced mixed runs completed. Admission cannot reclaim resident memory. Busy requests may need retry. Full Compose and sealed human review outstanding. [Evidence](../rd/GATE_B_REVIEW.md)


### Gate D research checkpoint

The isolated candidate can accept a similar wrong book, erase nested stickers or miss a worn object with low motion. No physical results yet. [Gate D report](../rd/GATE_D_REPORT.md)


### [ECHO V2 stages 0–2](PHASE_REPORTS/ECHO_V2_0_2.md) · 2026-12-25

Chromium protected preview took up to 23.08 s in a short run. Ranking quality remains independent. Existing login and secondary pages retain their prior styling.


[2026-12-25 · ECHO V2 Stage 3](PHASE_REPORTS/ECHO_V2_3.md) — Snapshot lacks live connections and stored Tapo histories. Preview removal follows catalogue refresh (7.94 s observed). Archive pagination resets on return.

## [ECHO V2 Stage 4](PHASE_REPORTS/ECHO_V2_4.md)

A saved reference can outlive its recording. Open Collections refreshes permissions every six seconds after each response. Browser pause at the reference end is approximate. Large collections have no pagination yet.

## [ECHO V2 Stage 5](PHASE_REPORTS/ECHO_V2_5.md)

A new database requires the original prototype schema before Alembic adoption. Setup cannot configure storage, test RTSP or change existing account grants. Resume after tab loss through normal sign-in.


## [ECHO V2 Stage 6](PHASE_REPORTS/ECHO_V2_6.md)

ECHO first frame and post-response rendering exceeded the proposed 10% comparison trigger. A nonuniform stream copy was rejected. Capture overlap, one transient object-preview 503, true browser zoom, physical devices and visual acceptance remain review items.

Two busy legacy evidence image responses and late Firefox setup and teardown failures keep release pending.

## [Stage 6 Firefox and image follow-up](PHASE_REPORTS/ECHO_V2_6_FIXES.md)

Concurrent browser launches can stall on Windows. Run supervisor and browser tests sequentially. Rapid switches can still encounter the separate optional detector busy response. The final supervised image and production checks had no 5xx responses. Favicon requests still return 404.


## ECHO V2 default build

An existing frontend .env override of 0 will still select legacy. A running server may still serve a previous bundle until redeployment. Vite warns about future native config loader compatibility and the existing large HLS chunk. See the [release check](PHASE_REPORTS/ECHO_V2_DEFAULT.md).
