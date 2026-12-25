# JarvisTrace project status

[Stage 8.4.4](PHASE_REPORTS/PHASE_08_4_4.md) found enough indexing capacity for one tested 1080p24 feed on the shared workstation. Protected timeline latency and repeat optical click timeouts bound the supported use to controlled testing. Two simultaneous feeds exceeded one worker's capacity. Continuous processing stays opt-in, with Stage 8.5 and Phase 9 subject to separate approval.

[Stage 8.4.3](PHASE_REPORTS/PHASE_08_4_3.md) verified frame-complete 20-minute dual-camera capture and scoped recovery. The sustained gate failed on queue growth and processing, indexing, search and media latency.

[Stage 8.4.2.2](PHASE_REPORTS/PHASE_08_4_2_2.md) verified frame-complete MPEG-TS finalization and bounded search admission across a five-minute dual-camera test. Protected derivative latency remains above the short release gate.

[Stage 8.4.2.1](PHASE_REPORTS/PHASE_08_4_2_1.md) adds owned scratch recovery and confirms search admission contention. A two-camera retest reproduced MediaMTX fMP4 tail loss and exceeded warm search and protected media latency targets. Stage 8.4 remains failed.

[Stage 8.4.2](PHASE_REPORTS/PHASE_08_4_2.md) reduced mean 1080p segment service time to 19.51 s during short dual-camera capture. All 12 finalized recordings became searchable. Recorder-tail loss and forced shutdown scratch keep the short integration gate and Stage 8.4 release gate failed.

[Stage 8.4](PHASE_REPORTS/PHASE_08_4.md) failed the sustained processing gate. [Stage 8.4.1](PHASE_REPORTS/PHASE_08_4_1.md) profiled the existing worker and ranks the next corrections. Normal continuous processing remains disabled.

Stage 8.2 is approved at `f1a407a`. [Stage 8.3](PHASE_REPORTS/PHASE_08_3.md) adds protected WebP derivatives and overlap selection as a controlled candidate. The warm API p95 target remains open and continuous startup stays disabled.

[Stage 8.2](PHASE_REPORTS/PHASE_08_2.md) verifies opt-in visual prewarming, guarded reviewed-text search, recording-local tracker initialization and commit-time lease fencing. Stage 8.1 is approved at `7dbcd6c`. Stage 8.3 awaits explicit review.

[Stage 8.1](PHASE_REPORTS/PHASE_08_1.md) verifies opt-in continuous processing in a bounded local lab. Phase 7 closed at `24a8b49`. The normal startup default remains off and Stage 8.2 awaits user review.

[Stage 7.3](PHASE_REPORTS/PHASE_07_3.md) connects search, the camera clock and recording-local appearance history across authorized recording boundaries. The candidate is in review. Stage 7.2 received a bounded functional pass. Continuous processing and Phase 8 remain gated.

[Stage 7.1](PHASE_REPORTS/PHASE_07_1.md) is approved and closed at `b9c7968`. [Stage 7.2](PHASE_REPORTS/PHASE_07_2.md) adds the absolute camera timeline and protected previews in the existing workspace. User approval is pending. Stage 7.3 and Phase 8 remain gated.

Stage 6.5.3 integrates the approved footage search workspace on the checkpoint branch. Review the [search integration report](PHASE_REPORTS/PHASE_06_5_3.md) for the acceptance evidence and relevance limits. Stage 6.5.4 and Phase 7 remain gated for review.

Phase 2 extends the existing upload, MediaMTX and recording pipeline. See the [Phase 2 report](PHASE_REPORTS/PHASE_02.md) for the release gate and [operations guide](../JARVISTRACE_FRONTEND_AND_OPERATIONS.md) for startup. The [project audit](../PROJECT_AUDIT.md) describes the original baseline. Crop relevance remains tracked separately in the [evaluation notes](../evaluation/FRESH_SOURCE_CROP_ROLLOUT_2026-11-25.md).

Phase 2 rollout received a **conditional pass**. The live database is on `0007_camera_configuration`, and 42 of 42 segments reached Ready in the two-stream 1080p soak. Isolated Phase 3 development can begin when authorized. Playback latency and combined-workload memory headroom remain gates for adding a continuous workload to the demo. Physical CCTV commissioning remains an operational follow-up.

Phase 3 is conditionally verified for offline use. See [Phase 3 report](PHASE_REPORTS/PHASE_03.md). Continuous tracking and Phase 4 remain gated.

Phase 3.1 adds a labeled offline pilot. Phase 4 and continuous tracking remain gated on a representative held-out evaluation and verified infrastructure and workload checks.

Phase 3.2 allows bounded offline Phase 4 development subject to source-bound inputs and optional tracks. Continuous tracking deployment failed its verification gate. See [Phase 3.2](PHASE_REPORTS/PHASE_03_FINAL_VALIDATION.md).

Phase 4 conditionally passed bounded offline indexing and scoped search. See [Phase 4](PHASE_REPORTS/PHASE_04.md). Existing search remains the default.

Phase 4.1 held-out comparison retained the workspace search default. Context crops improved positive ranking on seven reviewed G507 clips, and both verified absent queries still returned candidates in every profile.

Phase 4.2 keeps the workspace search default. Offline Phase 5 development can proceed once authorized, with experimental relevance floors and the reported validation limits.

Phase 5 adds recording-local appearance history and opt-in movement diagnostics. Movement did not detect either reviewed relocation. The authenticated API also supports stills from verified indexed frame evidence. See [the Phase 5 report](PHASE_REPORTS/PHASE_05.md).

## Stage 6.5.1

Stage 6.5.1 integrates the approved shell and shared controls on an isolated branch. The production Search footage review is ready for user review. Stage 6.5.2 and Phase 7 remain gated. See the [Stage 6.5.1 report](PHASE_REPORTS/PHASE_06_5_1.md).

## Stage 6.5.4
Production search, recorded optical analysis and recording-local appearance history were tested together on isolated services. Visual approval is pending. See the [Stage 6.5.4 report](PHASE_REPORTS/PHASE_06_5_4.md).

## Stage 6.5.4.1
Focused appearance history has been implemented and verified on the production bundle. At 1440 × 900, footage starts at y=217 against the earlier y=390 and reference y≈223. Visual approval is pending. Stage 6.5.5 and Phase 7 remain paused. See the [refinement report](PHASE_REPORTS/PHASE_06_5_4_1.md).

## Stage 6.5.5

Administration and settings integration passed bounded production verification for camera administration, assigned accounts, upload, MediaMTX, offline indexing and protected investigation. Visual approval is pending. Phase 7 remains paused. See the [stage report](PHASE_REPORTS/PHASE_06_5_5.md).

## Phase 7.1

The user approved Stage 6.5.5 and Phase 6 is closed at 80ebb87. Stage 7.1 verified recorded versus indexed coverage, seek correlation and source-bound optical evidence. The user approved Stage 7.1 at b9c7968. See the [report](PHASE_REPORTS/PHASE_07_1.md).

## Gate B · isolated R&D · 12 December 2026

Level 4 retained. The native automatic smoke passed. Gate B remains incomplete. No Level 5, 6, 7 or external deployment approval. [Handover](../rd/GATE_B_HANDOVER.md).


### Isolated Gate B review · 12 December 2026

Native interrupted-job recovery and authenticated playback verified with Compose PostgreSQL. Full container deployment and physical evaluation remain open. [Evidence](../rd/GATE_B_REVIEW.md)


### Gate D research checkpoint

Research worktree only. Gate D isolated object evaluation completed on controlled data. Physical review and release are pending. [Gate D report](../rd/GATE_D_REPORT.md)


### [ECHO V2 stages 0–2](PHASE_REPORTS/ECHO_V2_0_2.md) · 2026-12-25

Opt-in ECHO V2 Search Home and Results ready for local review on feature/echo-v2. Stage 3 awaits owner feedback.


[2026-12-25 · ECHO V2 Stage 3](PHASE_REPORTS/ECHO_V2_3.md) — Opt-in camera directory, investigation and Archive ready for local visual review. Stage 4 paused.

## [ECHO V2 Stage 4](PHASE_REPORTS/ECHO_V2_4.md)

ECHO V2 Stage 4 is in local review on feature/echo-v2. Saved clips from Search and Cameras use private PostgreSQL collections. Stage 5 awaits approval.

## [ECHO V2 Stage 5](PHASE_REPORTS/ECHO_V2_5.md)

Stage 5 is available for local review on feature/echo-v2. Sign-in, first run and administration use ECHO V2 when opted in. Stage 6 is paused.


## [ECHO V2 Stage 6](PHASE_REPORTS/ECHO_V2_6.md)

Stage 6 is under review on feature/echo-v2. Local ECHO is opt-in. No merge, release or default switch.

## [Stage 6 Firefox and image follow-up](PHASE_REPORTS/ECHO_V2_6_FIXES.md)

Stage 6 follow-up verified on the isolated ECHO branch. Awaiting release approval. No default switch.


## ECHO V2 default build

The local release branch selects ECHO V2 by default. Existing installed bundles require a rebuild. See the [release check](PHASE_REPORTS/ECHO_V2_DEFAULT.md).
