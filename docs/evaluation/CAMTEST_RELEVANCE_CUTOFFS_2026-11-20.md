# Search relevance cutoff calibration (2026-11-20)

## Result

No **full-frame** visual similarity cutoff improved the verified negative-query
return rate while preserving the calibration set's baseline positive Hit@5.
The full-frame baseline therefore remains at no cutoff. The hybrid and text
arms could not be scored because none of the calibration clips has
source-validated reviewed caption coverage. No production threshold was enabled.

The full machine-readable sweep is in
[`CAMTEST_RELEVANCE_CUTOFFS_2026-11-20.json`](CAMTEST_RELEVANCE_CUTOFFS_2026-11-20.json).

## Data split and coverage

- Calibration used six 30-second clips from six G507 source files in
  `validation_round2/annotations.confirmed.json`. Five queries are verified:
  two positive and three negative. The shoulder-bag query remains unresolved.
- The fixed held-out comparison uses seven 40-second clips from four other
  G507 source files in
  `frame_aligned/interval_review_v1/annotations.verified.json`. Four positive
  queries and two negative queries (q07 red wheeled suitcase, q08 laptop on a
  bench) are verified. Original source-file hashes are disjoint from the six
  calibration sources.
- The split covers 13 distinct excerpt hashes across ten distinct source files
  from one G507 camera. The held-out positive cases were previously inspected;
  they are not a fresh blind test.
- The Stage 13 provenance probe found zero reviewed text candidates for all six
  calibration clips. Hybrid/text metrics are marked not comparable rather than
  inferred from visual-only results.

## Visual cutoff sweep

Settings stayed fixed at 4-second windows, RRF `k=60`, candidate pool 100, and
result limit 100. Candidate floors were all 240 distinct visual similarities
observed in the calibration rankings, plus no cutoff. For this single-channel
visual comparison, filtering the scored windows and reranking them gives the
same order as gating visual evidence before fusion.

| Metric | No cutoff | Best eligible cutoff |
| --- | ---: | ---: |
| Calibration positive Hit@1 | 0.50 | 0.50 |
| Calibration positive Hit@5 | 0.50 | 0.50 |
| Calibration negative return rate | 1.00 (3/3) | 1.00 (3/3) |
| Negative candidate counts | 48, 48, 48 | 48, 48, 48 |

143 of the 240 observed-score floors preserved baseline positive Hit@5. None
reduced the negative return rate. The tie-break therefore selects no cutoff as
the simpler configuration.

The held-out full-frame baseline was Hit@1 **0.25** and Hit@5 **0.50** across
four positives. Both verified negatives returned candidates. The full-frame
cutoff sweep above remains the baseline-only result; crop scores were examined
in the follow-up below.

## Object-crop cutoff follow-up (2026-11-20)

The crop comparison reuses the Stage 13 object-crop index and the same frozen
four-second windows, visual model, candidate pool of 100, result limit of 100,
and temporal overlap coefficient. The detector uses YOLO11n at 1280 pixels,
confidence 0.25 and IoU 0.7; only the configured COCO classes are proposed.
The report freezes the model identifiers, detector weights hash, settings,
annotation hashes, and all input artifact hashes. Caption drafts were excluded.

The source split was checked by original recording hash: six calibration clips
from six source files and seven fixed-comparison clips from four other source
files, with no overlap. Calibration swept the 105 distinct crop similarities
observed in its top-100 window lists, plus the no-cutoff run. The selected floor
was **0.2320111256**. It preserved all baseline full-frame positive Hit@5 cases
and reduced calibration negative returns from **3/3** to **2/3** (q04: 3
windows, q07: 0, q08: 10, after 21 crop-ranked windows per query before the
floor). Calibration crop-only Hit@1/Hit@5 was 1.00/1.00;
baseline full-frame was 0.50/0.50. Median warm retrieval times from the saved
comparison were 0.162s full-frame and 0.168s crop-only.

On the fixed seven-clip comparison, the cutoff preserved both positives that
the full-frame baseline already found in its top five (q01 and q03) and newly
found q02 and q04 in the top five. It did **not** reject either verified
negative: q07 returned **3** of 25 crop-ranked windows (22 removed by the
floor), and q08 returned **2** of 25 (23 removed), so the negative return rate
remained **2/2**. The held-out cutoff crop Hit@1/Hit@5
was 1.00/1.00 across four positives; median warm retrieval was 0.095s
full-frame and 0.086s crop-only. These timings are copied from the saved warm
retrieval reports; they do not measure online crop indexing or production
search latency.

Detector coverage is reported separately from cutoff filtering. No calibration
positive interval lacked a target-class crop proposal. Three held-out positive
intervals (q02, q03, q04) had no target-class proposal at the two-second
sampled frames. This is a proposal-coverage observation, not proof that an
object was absent. It does not change the retrieval evaluation or explain the
remaining q07/q08 false candidates by itself.

**Decision: do not enable crop ranking or this cutoff by default.** The fixed
held-out gate requires fewer than two negative queries to return candidates;
both negatives still returned candidates. Keep investigator search and worker
behavior unchanged. The seven clips are a known comparison, not a fresh blind
validation set. A fresh original-source-disjoint set with at least two verified
positives and two verified negatives is still required before any default
change. Physical CCTV commissioning and text/hybrid comparison remain separate.

The production MediaMTX investigator acceptance was not run: no passing crop
configuration was available to connect to the application. The MediaMTX
v1.21.3 binary and loopback configuration validate, but that is not evidence
that recording, indexing, playback, or the weak-result screen passed an end-to-
end live-capture check. No backend, worker or frontend behavior was changed.

The deterministic sweep implementation is `src/stage13_crop_cutoff.py`; unit
coverage is in `tests/test_stage13_crop_cutoff.py`. The hash-bound machine
report is
[`CROP_CUTOFF_VALIDATION_2026-11-20.json`](CROP_CUTOFF_VALIDATION_2026-11-20.json).

## Code and release decision

When thresholds are supplied, Stage 11 now filters low-scoring evidence in
each channel before assigning RRF ranks. Windows can qualify through a
threshold-clearing channel, and eligible evidence from the other channel can
contribute to the ranking. With thresholds unset, the existing ranking path is
unchanged. The regression test confirms that weak visual and text evidence
cannot create a second RRF vote, while a qualifying single-channel match can
still rank on its own.

The existing Stage 11 threshold path is tested, but neither full-frame nor
object-crop results support enabling a cutoff for production. The first-round
q07/q08 labels are now confirmed; a fresh source-disjoint validation set is
still needed. Hybrid cutoff tuning also needs reviewed, source-bound captions
for the calibration clips.
