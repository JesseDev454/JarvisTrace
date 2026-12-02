# Phase 4.2 — Relevance calibration and retention

| Gate | Decision |
| --- | --- |
| Offline semantic retrieval | PASS for the existing bounded workflow |
| Relevance rejection reliability | FAIL validation for default rollout |
| Phase 5 readiness | CONDITIONAL PASS for offline development with experimental floors |
| Continuous deployment readiness | Deferred to Phase 8, with tracking disabled on the shared demo |

## Dataset and strategy

The [calibration manifest](../phase42/calibration-manifest.json) identifies six Round 2 clips and seven first-round held-out clips. Original source hashes are disjoint. Calibration used two verified positives and three negatives. Held-out scoring used four verified positives and two negatives. The data had previous Stage 13 exposure and remains a small local benchmark. Unreviewed annotations were excluded. Some query texts recur across the splits. This tests source generalization and gives limited evidence about new phrasings.

Retained the Phase 4.1 settings of 640-pixel YOLO11n, 5 FPS ByteTrack, two-second embedding sampling and four-second recording-local windows. Fit only on the calibration candidates and froze the exact configuration before evaluating held-out footage. Frozen file SHA-256 was 1b5071f9b04810a0014ca3706d5c770c1421cb41b4c140a71da44445b0de4a57. Compared no floor, a fixed cosine floor selected on calibration context crops, a common floor fitted separately per profile and per-channel floors derived from calibration score normalization. The fit prioritized rejecting calibration negatives while preserving baseline Hit@5 cases. Its object-crop choice lost one calibration positive that was already outside the top five. Category-specific and adaptive thresholds lacked sufficient disjoint labels and were not fitted. The documented vendor workflow informed the distinction between retrieval ranking and result acceptance. No private vendor threshold was inferred.

## Scores and held-out trade-offs

For context crops, calibration overlapping-window scores ran from 0.194 to 0.260, with nonoverlap up to 0.315. The verified absent blue-handled-case query reached 0.315 on calibration footage. Its exact description is positive in held-out footage. This is a useful hard-negative query across settings, without proof that a particular candidate depicts a visually similar item. In held-out footage, the highest context score for the absent laptop query was 0.358, above the maximum context score of 0.353 for any labeled overlapping window. CLIP cosine values are ranking scores.

| Held-out profile or rule | Hit@5 | P@5 | R@5 | MRR | Absent rejection | False acceptance | Positive empty rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full frames, no floor | 2/4 | .30 | .040 | .324 | 0/2 | 2/2 | 0/4 |
| Object crops, no floor | 3/4 | .70 | .113 | .781 | 0/2 | 2/2 | 0/4 |
| Object crops, fitted .28 | 3/4 | .70 | .113 | .781 | 1/2 | 1/2 | 0/4 |
| Context crops, no floor or fitted floor | 4/4 | .75 | .206 | .875 | 0/2 | 2/2 | 0/4 |
| Frame + object + context, no floor or fitted floor | 3/4 | .70 | .113 | .778 | 0/2 | 2/2 | 0/4 |
| Track hybrid, no floor | 3/4 | .70 | .113 | .786 | 0/2 | 2/2 | 0/4 |
| Track hybrid, fitted .22 or normalized floors | 4/4 | .75 | .163 | .675 | 0/2 | 2/2 | 0/4 |

The fitted object floor rejected the red suitcase query and still returned nine candidates for the absent laptop query. On calibration it rejected two of three absent queries and left one of two positive queries empty. False rejection here means a positive query returned no windows. Missed positives in the ranked list are reported separately by Hit@5. Precision uses a requested denominator of five and recall counts overlap with reviewed four-second windows. Held-out median unfiltered search wall time was 103–301 ms across the five modern profiles. Thresholds were replayed offline against bounded candidate streams with per-channel rank reassignment, so that wall time does not benchmark a separate API threshold request.

Keep the workspace default. Keep context crops available for positive ranking experiments. The held-out results provide no basis to promote a relevance floor. A new collection needs paired, human-verified near misses with a wrong colour, category or spatial relation while the distractor is visible, alongside small, distant and occluded positives with explicit attributes. Include more than one source for each supported category and untouched frozen-threshold test sources.

[Calibration sweep](../phase42/calibration-sweep.json) · [Frozen policy and grouped score distributions](../phase42/frozen-policy-results.json) · [Held-out results](../phase42/held-out-results.json).

## Opt-in search contract

For POST /api/search, explicitly supply semantic_sources, threshold_version set to cosine-floor-v1, and semantic_thresholds mapping selected source names to cosine floors. The effective floor cannot weaken the configured server-side minimum. Qualified results can be fewer than the requested limit. Existing evidence scores remain available on returned windows. No strong match, no indexed candidates and unavailable source footage have separate empty states. Recording metadata exposes indexed and playback status independently. Empty results cannot establish absence.

## Derivative retention

Managed apply-mode expiry rechecks the registered path, source digest and Ready state, respects holds, and removes the original and matching visual vectors for all embedding profiles. It preserves recording/job metadata for history. A subsequent apply retries vector cleanup when an eligible file is already missing, which covers interruption between unlink and database commit. Missing originals are suppressed in the app's ranked response even when an old row survives. Existing thumbnail URLs recheck original availability before serving image bytes.

Physical thumbnails and detached detection/track reports are not automatically deleted. Content-addressed images may be shared and local analysis folders are independent artifacts. They are not served by search without a valid source. Automatic physical derivative reclamation and holds for external artifacts remain open. No valuable footage was touched in the verification.

## Reproduction

```powershell
python -m tools.phase41_evaluate --labels datasets/mevid/G507/evaluation/validation_round2/annotations.confirmed.json --name calibration
python -m tools.phase42_calibrate outputs/phase41/calibration.json outputs/phase42/frozen.json
python -m tools.phase41_evaluate --name held-out
python -m tools.phase42_calibrate outputs/phase41/held-out.json outputs/phase42/held-out.json --frozen outputs/phase42/frozen.json
```

Phase 5 has not started. Sustained integrated testing remains deferred to Phase 8.

## Verification

The full backend suite with PostgreSQL and real MediaMTX enabled passed 263 tests and 93 subtests with no skips. It used a disposable database and python -m pytest --import-mode=importlib -q -rs. The real disposable segment test confirmed hold left all four profiles intact, expiry removed all four vectors, and a repeat removed zero. Scoped API regression checked that an existing thumbnail link stopped serving after source deletion. The final focused threshold, playback and retention checks passed 15 tests. The production typecheck/build passed and Playwright passed 26 tests with two expected Firefox skips.
