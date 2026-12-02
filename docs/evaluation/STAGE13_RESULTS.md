# Stage 13 first confirmed positive-subset results

This page preserves the original full-frame baseline. The subsequent
[object-crop experiment](STAGE13_OBJECT_CROPS.md) compares that exact baseline
with separate crop-only and combined indices; no baseline result is overwritten.

Goodluck Kassa confirmed the displayed AI-assisted interval draft after earlier reviewing the clips and descriptions. Four queries with populated intervals were evaluated; four flagged queries stayed excluded. This is a preliminary, human-confirmed AI-assisted reference set, not a blinded independently authored benchmark. Prior uncertainty notes and source samples remain preserved.

Collection: seven frame-aligned 40-second clips from four morning G507 source recordings, 140 full-frame CLIP embeddings at two-second sampling. Four positive queries, zero verified negatives. No new labels were inserted into retrieval tables.

| Measure | Visual-only result |
|---|---:|
| Hit@1 | 25% (1/4 queries) |
| Hit@5 | 50% (2/4 queries) |
| Mean Precision@5 | 30% |
| Bounded candidate MRR | 0.3242 |
| Median warm visual query time | 0.136s |

Relevance uses temporal overlap coefficient >= 0.5, not IoU. Precision@5 divides by five. MRR is limited to 100 raw candidates per channel before window collapse; returned counts varied from 53 to 59 windows. Cold model warm-up is excluded from warm latency. See STAGE13_PROTOCOL.md for definitions.

| Query | First relevant rank | Hit@1 | Hit@5 | Precision@5 |
|---|---:|---:|---:|---:|
| q01: A person carrying a dark backpack. | 1 | 1 | 1 | 1.00 |
| q02: A dark bag resting on a bench. | 15 | 0 | 0 | 0.00 |
| q03: A person carrying a shoulder bag. | 5 | 0 | 1 | 0.20 |
| q04: A person carrying a blue handled case. | 33 | 0 | 0 | 0.00 |

## Verified-negative follow-up (2026-11-20)

After the original positive-only run, Goodluck Kassa reported reviewing all
seven first-round 40-second clips and seeing neither a red wheeled suitcase
(q07) nor a laptop on a bench (q08). The separate verified manifest and
confirmation record preserve this scope. The assistant's detector summary had
been shared before review, so this was not blind to detector assistance; no
JarvisTrace retrieval predictions were shown.

The frozen visual retrieval was re-evaluated on the same seven-video schema with
four verified positives and these two verified negatives. The four positive
metrics above were unchanged. Both negative queries returned candidates:

| Negative query | Returned visual windows | Candidate return |
|---|---:|---:|
| q07: red wheeled suitcase | 58 | 1 |
| q08: laptop placed on a bench | 59 | 1 |
| **Negative return rate** | **2/2** | **100%** |

The q07 and q08 ranked lists share 52 exact video/time windows. Their top result
is in the same control clip (`g507_07_control`), at 20–24s for q07 and 28–32s
for q08. This supports the observed scene-driven retrieval problem: absent
objects still receive ranked suggestions from visually similar waiting-room
scenes. The evaluator has no calibrated rejection threshold, so candidate
return rate is not a calibrated false-alarm or accuracy measure.

## Object-crop cutoff follow-up (2026-11-20)

The separate crop-only ranking was tested against the same verified labels.
The calibration set comprised six clips from six original recordings; the
fixed seven-clip comparison comprised clips from four other recordings. The
source hashes did not overlap. Settings, model hashes and input manifest/report
hashes are recorded in
[CROP_CUTOFF_VALIDATION_2026-11-20.json](CROP_CUTOFF_VALIDATION_2026-11-20.json).

The selected crop similarity floor was **0.2320111256**. It preserved all
calibration positives already found by full-frame search in the top five and
reduced calibration negative returns from 3/3 to 2/3. On the seven-clip
comparison it preserved baseline top-five positives q01 and q03 and newly
placed q02 and q04 in the top five. However, verified negatives still returned
candidate windows: q07 returned **3 of 25** crop-ranked windows and q08 returned
**2 of 25** (22 and 23 windows were filtered, respectively). Both negatives
therefore continued to receive ranked suggestions. The held-out gate failed,
so crop ranking and its cutoff stay disabled; search and worker behavior are
unchanged. Three positive intervals (q02–q04) did not have target-class crop
proposals among the detector's two-second samples. This is a coverage gap, not
evidence that those objects were absent.

The experiment is a fixed known comparison set, not fresh blind validation.
Collect a new source-disjoint set with at least two verified positives and two
verified negatives before reconsidering a default change. Physical CCTV
commissioning and text/hybrid comparison remain separate milestones.

Text coverage remains 0/7. Text search is unavailable and hybrid results are
not comparable; no text/hybrid effectiveness score is reported. The evaluation
was read-only and did not insert captions or labels into PostgreSQL.

## Scope and exclusions

- Text coverage is 0/7. Text-only is unavailable and hybrid is not comparable; no text/hybrid effectiveness aggregates are reported.
- q05 remains unresolved because dark bag ON bench and blue handled case BESIDE bench need different wording/category handling. q06 pickup was not established. The q07/q08 follow-up above is limited to the seven selected clips and is not a claim about other footage. The review was not blind to the assistant detector summary.
- AI drafts were derived from source samples and the user confirmed the displayed positive intervals. The assistant previously built/tested retrieval; this process is not blinded. Sampled boundaries, occlusion and category/support ambiguity remain limits.
- Seven selected clips from one camera and four positives are too small and correlated to establish general accuracy, cross-camera performance or production readiness.

## Observed failures and next experiments

- q02 ranked empty control-clip windows first, with its first relevant window at rank 15. This directly shows that scene/bench appearance can outrank the requested object/state under the present full-frame baseline.
- q03 ranked backpack scenes above shoulder-bag intervals; first relevant rank was 5. Bag subtype/state discrimination needs improvement.
- q04 ranked unrelated backpack windows above carried blue-case intervals; first relevant rank was 33. The small/right-side target, center-crop preprocessing and frame-only action representation are plausible causes, not isolated causal proof.
- The separately versioned object-crop baseline and cutoff were tested; the
  fixed negative gate failed, so neither is enabled. Next collect a fresh
  source-disjoint set with verified positives and negatives. Use separate
  reviewed scene descriptions before comparing text/hybrid; never embed
  ground-truth answers as search descriptions.
- MediaMTX capture does not address these retrieval errors. Its loopback
  configuration validates, but the production investigator acceptance remains
  unrun because the crop cutoff did not pass the fixed negative gate.

## Artifacts

- Historical positive-subset manifest: `datasets/mevid/G507/evaluation/frame_aligned/interval_review_v1/annotations.confirmed_positive_subset.json` (unchanged). Extended verified manifest: `datasets/mevid/G507/evaluation/frame_aligned/interval_review_v1/annotations.verified.json`, with full-scope q07/q08 confirmation in `review_confirmation.negatives.goodluck.json`. The original AI draft and proposed template remain unchanged.
- Raw evaluation: `outputs/stage13/human_confirmed_positive_evaluation.json`.
- Verified-negative follow-up: `outputs/stage13/human_confirmed_positive_and_negative_evaluation_20261120.json`.
- Independent consistency check: frozen pre-confirmation top-ten prediction windows exactly match the live top ten; stored in `confirmed_evaluation_consistency.json`. The frozen top-ten MRR lower bound was 0.3000; live bounded MRR includes ranks 15 and 33.
- During the original verified-negative follow-up, existing application table content and the seven indexed source hashes were checked unchanged; no labels or source frames were written. The crop cutoff follow-up also evaluates saved reports read-only and does not modify retrieval tables.

**Stage 13 evaluation remains incomplete:** unsupported/ambiguous action queries, broader independent negative examples, reviewed text coverage and cross-camera testing are still outstanding.
