# Retrieval research backlog before Phase 9

Stage 6.5.3.2 is closed for preliminary diagnosis. Retrieval pipeline diagnosis passed. The reserved run completed. Frozen policy promotion and absent-object rejection failed. Broader generalization remains inconclusive.

## Frozen evidence

The untouched Stage 6.5.3.2 run used the reviewed Backpack label and the three exact negatives the reviewer attested across the three clips in chat after reviewing the clips and rechecking sampled frames. The negatives were **Red wheeled suitcase**, **Yellow laptop** and **Acoustic guitar**. Each had zero relevant intervals and zero linked observation rows. Separate AI-assisted candidates and observations without confirmed query labels were excluded. The locked manifest, score trace, policy and original-source digests are retained in the [reserved validation report](../development/PHASE_REPORTS/PHASE_06_5_3_2_RESERVED_VALIDATION.md) and its local evidence bundle.

Both the baseline and the frozen policy placed the reviewed backpack at rank one and returned ten candidates for each absent query. Leave the production retrieval settings unchanged. The exposed clips may support error analysis and regression only.

## Research backlog

1. Gather new original recordings, with disjoint calibration and untouched validation partitions. Use multiple environments per category, including small or occluded objects and true detector misses.
2. Label exact appearances and separately review absent categories, same-category distractors, wrong colour and wrong placement. Link paired positive and negative descriptions to independently reviewed intervals.
3. Test recording-local detector coverage fallback for compatible and unmapped queries. Document where the detector limits recall and where incompatible crops still look similar.
4. Investigate a candidate-acceptance rule with the new calibration data. Preserve baseline top-five positives and avoid new empty positive responses. Freeze the implementation, score configuration and thresholds before scoring new held-out clips.
5. Evaluate negative-query false acceptance, positive recall and playback overlap alongside model readiness, retrieval latency and thumbnail delivery. Keep experimental behavior opt-in unless a separate rollout gate passes.
