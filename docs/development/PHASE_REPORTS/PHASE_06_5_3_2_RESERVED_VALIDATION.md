# Stage 6.5.3.2 — Reserved footage validation

**FAIL for frozen-policy promotion.** The production ranking remains unchanged. The fixed +0.01 compatible-object boost used no score floor or margin. No parameter was fitted on these clips.

## Ground truth

The reviewed export records continuous review on all three clips. This test used the explicitly confirmed Backpack query and the three negatives the reviewer selected in chat after a sampled-frame recheck. Uncertain detector observations, unconfirmed query labels and the separate assisted review candidates were excluded. The three negative labels have empty row IDs and empty interval lists. No other queries were scored.

All original hashes were absent from the Stage 6.5.3.2 calibration and historical replay manifests. The experiment source, OpenCLIP identity and calibration YOLO11n weights were checked. Semantic candidates used two-second sampling and four-second recording-local windows. All indexing and scoring ran in an isolated schema with the standard offline analysis pipeline.

| Profile | Hit@1 | Hit@5 | MRR | Negative queries returning candidates | Empty positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| production-hybrid | 1/1 | 1/1 | 1.000 | 3/3 | 0/1 |
| frame | 1/1 | 1/1 | 1.000 | 3/3 | 0/1 |
| object | 1/1 | 1/1 | 1.000 | 3/3 | 0/1 |
| context | 1/1 | 1/1 | 1.000 | 3/3 | 0/1 |
| track | 1/1 | 1/1 | 1.000 | 3/3 | 0/1 |
| fusion | 1/1 | 1/1 | 1.000 | 3/3 | 0/1 |
| frozen | 1/1 | 1/1 | 1.000 | 3/3 | 0/1 |

## Per-query comparison

| Query | Baseline windows | Frozen windows | Baseline first relevant rank | Frozen first relevant rank |
| --- | ---: | ---: | ---: | ---: |
| Backpack | 10 | 10 | 1 | 1 |
| Red wheeled suitcase | 10 | 10 | — | — |
| Yellow laptop | 10 | 10 | — | — |
| Acoustic guitar | 10 | 10 | — | — |

The first relevant Backpack window overlapped the human label by 0.25 s in the baseline and 4.00 s under the frozen policy. The guitar description is outside the detector category mapping. It used ordinary semantic scoring without a class boost.

This is one positive query and three negatives on three recordings. It cannot establish broad category, colour, spatial or camera generalization. The positive evaluation does not score the other manual observations as query labels. Production behavior and rollout gates remain unchanged.

Frozen policy SHA-256: `1dcfa6142ea5e6d587fdce69c9d6be6d0c53141b59744a210b2e0f2e25a14b9f`.
