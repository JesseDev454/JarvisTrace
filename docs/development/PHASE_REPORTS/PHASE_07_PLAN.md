# Phase 7 implementation plan

Stage 6.5.5 closed with the user's explicit approval. Use checkpoint 80ebb87 as the Phase 7 baseline. The complete JarvisTrace interface and Balanced motion specification remain the visual references. Preserve existing authorization, search defaults, processing settings, and recording-local scope.

## Stage 7.1 — Playback correctness and temporal foundations

1. Audit the Stage 12 catalogue, MediaMTX segment hook, worker coverage metadata, search preview, optical player and Phase 5 reports. Re-run the baseline build and both test suites. Use authorized capture and an irregular-timestamp derivative to reproduce nominal-FPS evidence mismatch.
2. Define absolute capture intervals and local clip intervals. Centralize the frontend coverage and interval calculations and keep the existing views. Assert that overlaps merge, consecutive endpoints leave no gap, missing capture metadata cannot establish coverage, and the indexed extent cannot replace the recorded extent.
3. Verify stored frame ordinals against the decoded source presentation clock. Hash-bind the source before verification. Return a representative crop only when the exact decoded frame agrees with the stored observation. Reject unsupported timing explicitly. Keep existing VFR ingest policy and validate it with real MP4 files.
4. Track a pending seek target separately from the browser playhead and the accepted presented frame. Keep stale overlays hidden through rapid seeking, retry, resizing and camera changes. Test the unsupported callback path and compare browser-captured pixels with independently decoded source frames. Keep cross-recording playback and the current timeline controls as separate work.
5. Run the backend suite with PostgreSQL and MediaMTX enabled, the production build, Chromium and Firefox tests, and scoped axe checks. Report first frame, seek, preview and manual segment-change timings, callback cleanup, and the covered scope. Save the review ZIP and checkpoint. Stop for approval.

## Stage 7.2 — Advanced timeline

Approval of Stage 7.1 is required. Use the approved Temporal Intelligence reference inside the current workspace. Add a camera-scoped interval feed with explicit known coverage and unknown areas. Add aligned lanes for index coverage, selected search window, recording-local observations and gaps. Use an absolute viewport bound to authorized recordings. The playhead consumes real presentation events and each overlay remains bound to a single recording. Add zoom/pan and keyboard controls on the same data. Add protected previews through a recording-bound, timestamp-verified server contract.

Independent gate. Test interval rendering and hit targets at the five established sizes. Test gap navigation, pan and zoom limits, keyboard and reduced motion, access revocation, seek-to-preview alignment and real preview latency. Review the rendered interaction before moving on.

## Stage 7.3 — Connected investigation

Approval of Stage 7.2 is required. Add explicit boundary transitions between authorized playable recordings when the user requests a move. Treat overlapping recordings as distinct choices and show known gaps without jumping silently. Preserve query, filters, selection, scroll, recording ID and the last verified playhead on return. Appearance navigation stays recording-local. Build camera-scoped investigation around existing authorization.

Independent gate. Test consecutive and overlapping segments, missing timestamps, unavailable media, revoked scope, camera switching, search-return restoration and five-size walkthroughs. Measure boundary latency and verify frame identity on both sides. Phase 8 owns sustained load, long recording analysis throughput and any continuous processing rollout.
