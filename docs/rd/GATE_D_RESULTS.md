# Gate D object-level benchmark

Development fixtures only. Each entry counts first results out of 19 positive prompts, including abstentions in the denominator. Attribute /9, action /2, relation /3 and rejection /6 use their own denominators. Joint @5 requires a single qualifying result. Wrong box counts time hits without the requested localized object.

| Method | Video | Time | Target IoU | Attribute | Action | Relation | Joint | Joint @5 | Wrong box | Positive abstentions | Negatives rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| openclip/base | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 | 6 |
| openclip/rerank | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 14 | 6 |
| 384/base | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 | 6 |
| 384/rerank | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 12 | 6 |
| 512/base | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 | 6 |
| 512/rerank | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 12 | 6 |
| single/openclip/tight | 13 | 13 | 6 | 0 | 0 | 0 | 1 | 1 | 7 | 0 | 0 |
| single/openclip/context | 11 | 11 | 3 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| single/openclip/mask | 12 | 12 | 5 | 0 | 0 | 0 | 1 | 1 | 7 | 0 | 0 |
| single/openclip/multi | 13 | 12 | 6 | 0 | 0 | 0 | 1 | 1 | 6 | 0 | 0 |
| single/384/tight | 14 | 14 | 6 | 0 | 0 | 0 | 1 | 1 | 8 | 0 | 0 |
| single/384/context | 15 | 15 | 3 | 0 | 0 | 0 | 0 | 0 | 12 | 0 | 0 |
| single/384/mask | 16 | 16 | 7 | 0 | 0 | 0 | 1 | 1 | 9 | 0 | 0 |
| single/384/multi | 14 | 13 | 6 | 0 | 0 | 0 | 1 | 1 | 7 | 0 | 0 |
| single/512/tight | 15 | 15 | 6 | 0 | 0 | 0 | 1 | 1 | 9 | 0 | 0 |
| single/512/context | 15 | 15 | 6 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| single/512/mask | 15 | 15 | 6 | 0 | 0 | 0 | 1 | 1 | 9 | 0 | 0 |
| single/512/multi | 15 | 14 | 6 | 0 | 0 | 0 | 1 | 1 | 8 | 0 | 0 |
| expanded/openclip/tight | 16 | 16 | 10 | 0 | 0 | 0 | 0 | 1 | 6 | 0 | 0 |
| expanded/openclip/context | 15 | 15 | 8 | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| expanded/openclip/mask | 13 | 13 | 9 | 0 | 0 | 0 | 1 | 1 | 4 | 0 | 0 |
| expanded/openclip/multi | 16 | 16 | 10 | 0 | 0 | 0 | 0 | 1 | 6 | 0 | 0 |
| expanded/openclip/bound | 3 | 3 | 3 | 2 | 0 | 0 | 3 | 3 | 0 | 15 | 6 |
| expanded/openclip/verified | 6 | 6 | 6 | 4 | 0 | 0 | 6 | 6 | 0 | 13 | 6 |
| expanded/384/tight | 15 | 15 | 10 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| expanded/384/context | 16 | 16 | 6 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 |
| expanded/384/mask | 15 | 14 | 8 | 0 | 0 | 0 | 1 | 1 | 6 | 0 | 0 |
| expanded/384/multi | 15 | 15 | 10 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| expanded/384/bound | 3 | 3 | 3 | 2 | 0 | 0 | 3 | 3 | 0 | 15 | 6 |
| expanded/384/verified | 7 | 7 | 7 | 4 | 0 | 0 | 7 | 7 | 0 | 12 | 6 |
| expanded/512/tight | 15 | 15 | 11 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| expanded/512/context | 15 | 15 | 7 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| expanded/512/mask | 15 | 14 | 10 | 0 | 0 | 0 | 1 | 1 | 4 | 0 | 0 |
| expanded/512/multi | 15 | 14 | 11 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| expanded/512/bound | 3 | 3 | 3 | 2 | 0 | 0 | 3 | 3 | 0 | 15 | 6 |
| expanded/512/verified | 7 | 7 | 7 | 4 | 0 | 0 | 7 | 7 | 0 | 12 | 6 |

## Verified arm outcomes by first result

| Query | OpenCLIP | SigLIP 384 | SigLIP 512 |
|---|---|---|---|
| cq01 · Find a laptop | joint | joint | joint |
| cq02 · Find a water bottle | abstain | joint | joint |
| cq03 · Find a backpack | abstain | abstain | abstain |
| cq04 · Find a power bank | joint | joint | joint |
| cq05 · Find an earbud case | abstain | abstain | abstain |
| cq06 · Find a blue spiral notebook | joint | joint | joint |
| cq07 · Find a bottle with a yellow cap | abstain | abstain | abstain |
| cq08 · Find a backpack with white stripes and a red zipper | abstain | abstain | abstain |
| cq09 · Find a red textbook with a white cover illustration | joint | joint | joint |
| cq10 · Find a black laptop with a red circular sticker | abstain | abstain | abstain |
| cq11 · Find a phone with a transparent case | abstain | abstain | abstain |
| cq12 · Find a textbook titled Introduction to Algorithms | joint | joint | joint |
| cq13 · Find a notebook labeled SEN 403 | joint | joint | joint |
| cq14 · Find a laptop with a NASA sticker | abstain | abstain | abstain |
| cq15 · Find a bottle beside a laptop | abstain | abstain | abstain |
| cq16 · Find a backpack on a chair | abstain | abstain | abstain |
| cq17 · Find a phone next to a notebook | abstain | abstain | abstain |
| cq18 · Find when a bottle was moved | abstain | abstain | abstain |
| cq19 · Find when a backpack was placed on a chair | abstain | abstain | abstain |
| cn01 · Find an umbrella | rejected | rejected | rejected |
| cn02 · Find a red wheeled suitcase | rejected | rejected | rejected |
| cn03 · Find a yellow laptop | rejected | rejected | rejected |
| cn04 · Find a notebook labeled CSC 999 | rejected | rejected | rejected |
| cn05 · Find a black laptop with a red circular sticker | rejected | rejected | rejected |
| cn06 · Find a backpack with a red zipper | rejected | rejected | rejected |

## Processing times

Each process includes loading. Peak allocated PyTorch MiB excludes non-PyTorch and other processes. Medians for the standard engine exclude the first query. Reranking uses the same index. Region times measure embedding and scoring only.

| Stage | Seconds | Peak MiB | Median search ms |
|---|---|---|---|
| openclip/base | 15.31 | 4942.6 | 14.86 |
| openclip/rerank | 15.31 | 4942.6 | 694.60 |
| 384/base | 16.24 | 5093.5 | 14.18 |
| 384/rerank | 16.24 | 5093.5 | 706.80 |
| 512/base | 18.41 | 5093.3 | 17.29 |
| 512/rerank | 18.41 | 5093.3 | 610.25 |
| single/openclip | 7.31 | 599.0 | 6.72 |
| single/384 | 9.19 | 750.3 | 6.50 |
| single/512 | 9.99 | 759.7 | 10.03 |
| expanded/openclip | 38.97 | 599.0 | 51.00 |
| expanded/384 | 67.31 | 750.3 | 42.91 |
| expanded/512 | 57.99 | 759.7 | 53.95 |
| proposals | 7.95 | 581.6 | — |
| regions | 7.87 | 498.3 | — |
| expanded/proposals | 22.84 | 2435.9 | — |
| expanded/regions | 32.48 | 498.3 | — |
| expanded/features | 234.09 | 0.0 | — |
| expanded/lightglue | 62.15 | 1659.9 | — |
| expanded/isolated | 32.89 | 4252.9 | — |
| expanded/replay | 41.42 | 4253.7 | — |
| motion | 2.78 | 855.1 | — |
