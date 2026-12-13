# JARVIS Trace — Gate D.1 Benchmark Results

**Branch:** `rd/jarvistrace-fine-grained-retrieval` · **Immutable Gate D Parent:** `50256fe` · **Reports:** [Executive Report](GATE_D1_REPORT.md) · [12-Query Failure Matrix](GATE_D1_FAILURE_MATRIX.md) · [Architecture](EVIDENCE_ASSOCIATION_ARCHITECTURE.md) · [Independent QA](INDEPENDENT_VERIFICATION_REPORT.md)

> **Evaluation Scope:** Development (`dev`, 4 synthetic videos: 19 positive + 6 negative queries) and Disjoint Unseen Generalization (`gen`, 3 newly generated synthetic videos with new item appearances, layouts, text labels, and hard perspective/stationary traps: 12 positive + 6 negative queries) are reported **strictly separately**. Zero thresholds, prompts, or rules were tuned on `gen`. No physical CCTV data was fabricated, and the sealed physical CCTV evaluation split remains untouched.

---

## 1. Development Recovery Results (`dev`: 19 Positive, 6 Negative)

Every positive metric uses all 19 positive prompts in the denominator (abstentions count as misses). Attribute (`/9`), Spatial (`/3`), Action (`/2`), and Negative Rejection (`/6`) use their respective capability denominators. `Joint @1` and `Joint @5` require a single observation to pass recording, time interval, unique ground-truth `IoU >= 0.50`, category/alias, and all applicable attribute/spatial/action checks. `Wrong Box` counts time hits on the wrong physical object. All 8 Gate D.1 arms passed the upgraded independent standard-library audit (`outputs/GateD1/audit_dev.json`: `PASS`, `119` observations, `208` returned candidates, `0` duplicate observations, `24/24` bit-exact reverse-order VLM replay with `max_abs_diff = 0.0`, `0` violations).

| Method / Arm | Loc Cov | Joint @1 | Joint @5 | Attr (/9) | Spatial (/3) | Action (/2) | Pos Abstain | Neg Rej (/6) | Neg FAR | Wrong Box | Ret Joint / Inc | Exact VLM Calls | Est. Uncached (ms/q) | Warm/Cached Med (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Gate D Baseline* `expanded/openclip/verified` | 19/19 | 6/19 (31.6%) | 6/19 | 4/9 | 0/3 | 0/2 | 13/19 (68.4%) | 6/6 | 0.0% | 0 | — | — | — | — |
| *Gate D Baseline* `expanded/384/verified` | 19/19 | 7/19 (36.8%) | 7/19 | 4/9 | 0/3 | 0/2 | 12/19 (63.2%) | 6/6 | 0.0% | 0 | 18 / 1 | — | — | — |
| *Gate D Baseline* `expanded/512/verified` | 19/19 | 7/19 (36.8%) | 7/19 | 4/9 | 0/3 | 0/2 | 12/19 (63.2%) | 6/6 | 0.0% | 0 | — | — | — | — |
| `d1/openclip/fixed4_raw` | 19/19 | 15/19 (78.9%) | 15/19 | 7/9 | 3/3 | 2/2 | 4/19 (21.1%) | 6/6 | 0.0% | 0 | 37 / 2 | 207 | 2,527.2 | 2,577.2 |
| `d1/openclip/fixed4_diverse` | 19/19 | 15/19 (78.9%) | 15/19 | 7/9 | 3/3 | 2/2 | 4/19 (21.1%) | 6/6 | 0.0% | 0 | 17 / 2 | 168 | 2,051.1 | 636.2 |
| `d1/openclip/adaptive_d1` | 19/19 | **16/19 (84.2%)** | **16/19** | **7/9** | **3/3** | **2/2** | **3/19 (15.8%)** | **6/6** | **0.0%** | **0** | 18 / 2 | 323 | 3,943.4 | 11.2 |
| `d1/openclip/adaptive_d1_single_obs` | 19/19 | 16/19 (84.2%) | 16/19 | 7/9 | 3/3 | 2/2 | 3/19 (15.8%) | 6/6 | 0.0% | 0 | 18 / 2 | 285 | 3,479.5 | 15.2 |
| `d1/384/fixed4_raw` | 19/19 | 17/19 (89.5%) | 17/19 | 8/9 | 3/3 | 2/2 | 2/19 (10.5%) | 6/6 | 0.0% | 0 | 43 / 1 | 206 | 2,515.0 | 303.3 |
| `d1/384/fixed4_diverse` | 19/19 | 17/19 (89.5%) | 17/19 | 8/9 | 3/3 | 2/2 | 2/19 (10.5%) | 6/6 | 0.0% | 0 | 20 / 2 | 167 | 2,038.9 | 62.8 |
| **`d1/384/adaptive_d1`** *(shortlist)* | **19/19** | **17/19 (89.5%)** | **17/19** | **8/9** | **3/3** | **2/2** | **2/19 (10.5%)** | **6/6** | **0.0%** | **0** | **20 / 2** | **301** | **3,674.8** | **12.6** |
| `d1/384/adaptive_d1_single_obs` | 19/19 | 17/19 (89.5%) | 17/19 | 8/9 | 3/3 | 2/2 | 2/19 (10.5%) | 6/6 | 0.0% | 0 | 20 / 2 | 269 | 3,284.2 | 11.8 |

**Notes on Exact VLM Call Accounting, Latency & Secondary Rank Rows (`dev`):**
- Every logical VLM inference (including lazy `tight` fallback when `comp_mask > 0.50` and `soft_mask <= 0.50`, plus the cover-illustration check) is counted directly inside `score_vlm()`. Spatial and temporal branches evaluate `comp_mask` and `soft_mask` only (no wasted `tight` calls). Across all 8 arms, `519` unique VLM inferences executed with median `305.22 ms/call` (cold model load `26.85 s`, peak PyTorch VRAM `4,190.09 MiB`, reverse-order replay `24/24` exact matches at `0.0` max diff). `Est. Uncached (ms/q) = (Exact VLM Calls / 25 queries) × 305.22 ms` reports the conservative uncached latency; warm-cache medians are reported separately.
- **SigLIP 2 Base 384 strictly outperforms OpenCLIP on `dev` (`17/19` vs `16/19`, `Attr 8/9` vs `7/9`):** `SigLIP 2 384` retrieves `cq07` (*Find a bottle with a yellow cap*) via the high-resolution `ctrl_01` bottle + temporally corroborated attached yellow cap (`obs#1`, `IoU = 0.8864`, `vlm_comp = 1.0`, `vlm_soft = 1.0`), whereas `OpenCLIP` missed `cq07` under the color-agnostic eligibility rule. Adaptive escalation (`4 -> 12` tracks) recovered `cq01` for OpenCLIP (`15/19 -> 16/19`) while `fixed4_diverse` cut VLM compute by **19%** (`206 -> 167` on 384; `207 -> 168` on OpenCLIP).
- The two `Ret Inc` rows on `d1/384/adaptive_d1` are both secondary (`rank = 2`) hits AFTER a valid rank-1 joint match: `cq04` rank 2 returned `obs#107` (`plain_black_backpack` in `ctrl_04`, mistaken visually for a dark power bank) and `cq10` rank 2 returned `obs#73` (`distant_laptop_red_sticker` in `ctrl_03_lowlight_distant_blur`, `IoU = 0.8233`, outside `cq10`'s `ctrl_01` target list). Meanwhile, Gate D's `cq09` rank-4 distractor (`obs#38` *Operating Systems*, `IoU = 0.9588` to wrong book) was **completely eliminated**.
- **Multi-observation vs single-observation (`adaptive_d1` vs `adaptive_d1_single_obs`):** With symmetric early-break conditions, both arms achieved identical aggregate scores (`17/19`, `20 / 2` on 384; `16/19`, `18 / 2` on OpenCLIP). Multi-observation tracking provided corroborated OCR provenance for `cq13` (`notebook_sen403` at `t = 8.0s` confirmed via `ocr_source_obs_ids = [4, 12]` on its verified stationary track `ctrl_01::tr005`) and temporally corroborated attached/interior components across frames `[0, 16, 32]` for `cq07`, `cq09`, and `cq14`.

---

## 2. Disjoint Unseen Generalization Results (`gen`: 12 Positive, 6 Negative — Zero Tuning)

Generated by [`tools/gate_d1_generate_generalization.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/tools/gate_d1_generate_generalization.py) across 3 completely unseen scenes (`gen_01_office_stickers_motion`, `gen_02_lounge_placement_books`, `gen_03_pickup_and_negatives`, 12.0 s each) with new object colors, labels (`MIT`, `CSC 301`, `Deep Learning`, `Compiler Design`), sticker geometry (green triangle), all three temporal actions (`moved`, `placed`, `picked_up`), and two hard structural negative controls (`gn05` stationary backpack already on chair, `gn06` wall-shelf bottle vertically above a desk textbook to test perspective abstention). Audited independently (`outputs/GateD1/audit_gen.json`: `PASS`, `91` observations, `100` returned candidates, `0` duplicate observations, `24/24` bit-exact reverse-order VLM replay with `max_abs_diff = 0.0`, `0` violations).

| Method / Arm | Loc Cov | Joint @1 | Joint @5 | Attr (/7) | Spatial (/2) | Action (/3) | Pos Abstain | Neg Rej (/6) | Neg FAR | Wrong Box | Ret Joint / Inc | Exact VLM Calls | Est. Uncached (ms/q) | Warm/Cached Med (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d1/openclip/fixed4_raw` | 12/12 | 10/12 (83.3%) | 10/12 | 6/7 | 1/2 | 3/3 | 2/12 (16.7%) | 6/6 | 0.0% | 0 | 16 / 0 | 114 | 1,792.8 | 1,807.8 |
| `d1/openclip/fixed4_diverse` | 12/12 | 10/12 (83.3%) | 10/12 | 6/7 | 1/2 | 3/3 | 2/12 (16.7%) | 6/6 | 0.0% | 0 | 10 / 0 | 98 | 1,541.2 | 5.8 |
| `d1/openclip/adaptive_d1` | 12/12 | **11/12 (91.7%)** | **11/12** | **6/7** | **2/2** | **3/3** | **1/12 (8.3%)** | **6/6** | **0.0%** | **0** | **11 / 0** | 181 | 2,846.5 | 13.6 |
| `d1/openclip/adaptive_d1_single_obs` | 12/12 | 11/12 (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | 1/12 (8.3%) | 6/6 | 0.0% | 0 | 11 / 0 | 163 | 2,563.4 | 8.1 |
| `d1/384/fixed4_raw` | 12/12 | 11/12 (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | 1/12 (8.3%) | 6/6 | 0.0% | 0 | 19 / 0 | 121 | 1,902.9 | 10.5 |
| `d1/384/fixed4_diverse` | 12/12 | 11/12 (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | 1/12 (8.3%) | 6/6 | 0.0% | 0 | 11 / 0 | 102 | 1,604.1 | 10.6 |
| **`d1/384/adaptive_d1`** *(shortlist)* | **12/12** | **11/12 (91.7%)** | **11/12** | **6/7** | **2/2** | **3/3** | **1/12 (8.3%)** | **6/6** | **0.0%** | **0** | **11 / 0** | **182** | **2,862.3** | **8.7** |
| `d1/384/adaptive_d1_single_obs` | 12/12 | 11/12 (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | 1/12 (8.3%) | 6/6 | 0.0% | 0 | 11 / 0 | 166 | 2,610.6 | 5.6 |

**Key Generalization Observations:**
- Across all 8 arms on `gen`, **`0` incomplete results, `0` duplicate observations, and `0` wrong boxes** were returned (`11 / 0` on both `adaptive_d1` arms, `253` unique VLM inferences at `283.08 ms` median, `22.57 s` load, `4,194.59 MiB` peak PyTorch VRAM).
- Adaptive escalation (`4 -> 12` tracks) recovered **`gq08`** (*Find a bottle beside a laptop*) for OpenCLIP (`10/12 -> 11/12`, `Spatial 1/2 -> 2/2`), confirming adaptive candidate diversity helps beyond `dev`, while `SigLIP 2 Base 384` reached `11/12` immediately in Stage 1 (`102` VLM calls with `fixed4_diverse`).
- All three temporal action classes passed on first run (`gq10` bottle moved with RAFT `51.162 px/frame`, `gq11` backpack placed on chair, `gq12` bottle picked up) while rejecting `gn05` (stationary backpack already present at `t = 0.0 s`) and `gn06` (wall-mounted bottle vs desk book flagged `ambiguous_perspective`).
- The single abstained unseen positive (`gq02`, *Find a black laptop with a green sticker*) surfaced the true ground-truth laptop (`obs#17`, `gen_01`, `t = 8.0 s`) at rank 1 of **Review Mode** (`possible_match_review_only`, VLM `comp = 0.0003`, `soft = 0.0001`). Left untouched without tuning.

---

## 3. Six-Way Masking & Component-Association Ablation (`dev`, Section 3)

Direct measurement on the four documented Gate D masking/splitting failures plus two hard distractors (`outputs/GateD1/dev/benchmark_d1.json` -> `masking_ablation`):

| Case & Obs | Child Assoc (Int / Att) | Dest. Mask Frac | Comp. Mask Frac | Tight Raw VLM | Extended Tight VLM | Gate D Dest. Mask VLM | D.1 Comp. Mask VLM | D.1 Soft Halo VLM | OCR (Dest. / Comp. / Corrob.) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cq14` `obs#8` — Laptop w/ NASA sticker *(target)* | `1 / 0` | `0.826` | **`0.982`** | `0.99974` | `0.99974` | **`0.00012`** | `0.18243`* | `0.43782`* | `""` → **`"NASA"`** / `"nasa"` |
| `cq10` `obs#2` — Black laptop + red circular sticker *(target)* | `1 / 0` | `0.847` | **`0.925`** | `0.99995` | `0.99995` | **`0.00006`** | **`1.00000`** | `0.75491` | `""` / `""` / `"o"` |
| `cq07` `obs#1` — Bottle + attached yellow cap (`#5`) *(target)* | `0 / 1` | `0.898` | `0.789` | **`0.00000`** | **`1.00000`** | **`0.00000`** | **`1.00000`** | **`1.00000`** | `"HYDRO"` / `"HYDRO"` / `"hydro"` |
| `cq08` `obs#46` — Striped backpack on chair *(target)* | `1 / 0` | **`0.000`** | **`0.917`** | `0.00020` | `0.00020` | `0.00001` | `0.00001` | **`0.99999`** | `""` / `""` / `—` |
| `cn06` `obs#97` — Plain black backpack *(distractor)* | `1 / 1` | `0.000` | `0.612` | `0.00000` | `0.00001` | `0.00007` | **`0.00000`** | **`0.00001`** | `""` / `""` / `—` |
| `cn05` `obs#91` — Plain silver laptop *(distractor)* | `0 / 0` | `0.945` | `0.945` | `0.00000` | `0.00000` | `0.00000` | **`0.00000`** | **`0.00000`** | `""` / `""` / `—` |

*\*Note on `cq14`:* Component-preserving masking restored OCR `"NASA"` on `obs#8` immediately, while track sibling `obs#18` (`t = 8.0 s`, `IoU = 0.9525`) achieved persisted `vlm_comp_mask = 0.88080` and `vlm_tight = 0.98409` + exact corroborated OCR `"NASA"` (`ocr_source_obs_ids = [18]`), delivering the confirmed joint rank-1 match. On `cn06` and `cn05`, the same non-destructive masking and soft halo produced **near-zero distractor scores (`<= 0.00001`)**.

---

## 4. Per-Query Outcomes & Review Mode Breakdown

### 4.1 Development Queries (`dev`: Gate D `384/verified` vs Gate D.1 `d1/384/adaptive_d1` & `d1/openclip/adaptive_d1`)

| Query | Capability | Prompt | Gate D (384) | Gate D.1 (384 Adaptive) | Gate D.1 (CLIP Adaptive) | Top-1 Object, Time & IoU (384) | Product Outcome & Review Count |
|---|---|---|---|---|---|---|---|
| `cq01` | category | Find a laptop | joint | **joint** | **joint** *(esc)* | `laptop_red_sticker` @ `8.0s` (`0.953`) | `confirmed_match` (rev: 3) |
| `cq02` | category | Find a water bottle | joint | **joint** | **joint** | `bottle_yellow_cap` @ `0.0s` (`0.886`) | `confirmed_match` (rev: 2) |
| `cq03` | category | Find a backpack | abstain | **joint** (+rec) | **joint** | `backpack_stripes_redzip` @ `4.0s` (`0.898`) | `confirmed_match` (rev: 3) |
| `cq04` | open_vocab | Find a power bank | joint | **joint** | **joint** | `power_bank_black` @ `4.0s` (`0.927`) | `confirmed_match` (rev: 2) |
| `cq05` | open_vocab | Find an earbud case | abstain | abstain *(review)* | abstain *(review)* | — *(GT `obs#29` #1 in review)* | `possible_match_review_only` (rev: 3) |
| `cq06` | attribute | Find a blue spiral notebook | joint | **joint** | **joint** | `distant_notebook_sen403` @ `0.0s` (`0.782`) | `confirmed_match` (rev: 2) |
| `cq07` | attribute | Find a bottle with a yellow cap | abstain | **joint** (+rec) | abstain *(review)* | `bottle_yellow_cap` @ `0.0s` (`0.886`, `obs#1+#5`) | `confirmed_match` (rev: 3) |
| `cq08` | feature | Find a backpack with white stripes and a red zipper | abstain | **joint** (+rec) | **joint** | `backpack_stripes_redzip` @ `4.0s` (`0.898`) | `confirmed_match` (rev: 3) |
| `cq09` | feature | Find a red textbook with a white cover illustration | joint *(+rank4 err)* | **joint** *(0 dist)* | **joint** | `textbook_algorithms` @ `0.0s` (`0.958`, `illus=1.0`) | `confirmed_match` (rev: 1) |
| `cq10` | feature | Find a black laptop with a red circular sticker | abstain | **joint** (+rec) | **joint** | `laptop_red_sticker` @ `8.0s` (`0.953`) | `confirmed_match` (rev: 2) |
| `cq11` | feature | Find a phone with a transparent case | abstain | abstain *(review)* | abstain *(review)* | — *(GT `obs#11` #1 in review)* | `possible_match_review_only` (rev: 3) |
| `cq12` | ocr | Find a textbook titled Introduction to Algorithms | joint | **joint** | **joint** | `textbook_algorithms` @ `0.0s` (`0.958`) | `confirmed_match` (rev: 0) |
| `cq13` | ocr | Find a notebook labeled SEN 403 | joint | **joint** | **joint** | `notebook_sen403` @ `8.0s` (`0.923`, src `[4,12]`) | `confirmed_match` (rev: 0) |
| `cq14` | ocr | Find a laptop with a NASA sticker | abstain | **joint** (+rec) | **joint** | `laptop_nasa_sticker` @ `8.0s` (`0.953`, `obs#18`) | `confirmed_match` (rev: 0) |
| `cq15` | spatial | Find a bottle beside a laptop | abstain | **joint** (+rec) | **joint** | `bottle_yellow_cap` @ `4.0s` (`0.891`) | `confirmed_match` (rev: 0) |
| `cq16` | spatial | Find a backpack on a chair | abstain | **joint** (+rec) | **joint** | `backpack_stripes_redzip` @ `4.0s` (`0.898`) | `confirmed_match` (rev: 0) |
| `cq17` | spatial | Find a phone next to a notebook | abstain | **joint** (+rec) | **joint** | `phone_transparent` @ `0.0s` (`0.911`) | `confirmed_match` (rev: 0) |
| `cq18` | temporal | Find when a bottle was moved | abstain | **joint** (+rec) | **joint** | `bottle_yellow_cap` @ `4.0s` (`0.891`, RAFT `60.99 px/f`) | `confirmed_match` (rev: 0) |
| `cq19` | temporal | Find when a backpack was placed on a chair | abstain | **joint** (+rec) | **joint** | `backpack_stripes_redzip` @ `4.0s` (`0.898`) | `confirmed_match` (rev: 0) |
| `cn01` | neg_cat | Find an umbrella | rejected | **rejected** | **rejected** | — | `possible_match_review_only` (rev: 3) |
| `cn02` | neg_cat | Find a red wheeled suitcase | rejected | **rejected** | **rejected** | — | `possible_match_review_only` (rev: 3) |
| `cn03` | neg_color | Find a yellow laptop | rejected | **rejected** | **rejected** | — | `possible_match_review_only` (rev: 2) |
| `cn04` | neg_ocr | Find a notebook labeled CSC 999 | rejected | **rejected** | **rejected** | — | `insufficient_evidence` (rev: 0) |
| `cn05` | neg_dist | Find a black laptop with a red circular sticker *(ctrl_04)* | rejected | **rejected** | **rejected** | — | `possible_match_review_only` (rev: 2) |
| `cn06` | neg_dist | Find a backpack with a red zipper *(ctrl_04)* | rejected | **rejected** | **rejected** | — | `possible_match_review_only` (rev: 3) |

### 4.2 Disjoint Unseen Generalization Queries (`gen`)

| Query | Capability | Prompt | Gate D.1 (384 Adaptive) | Gate D.1 (CLIP Adaptive) | Top-1 Object, Time & IoU (384) | Product Outcome |
|---|---|---|---|---|---|---|
| `gq01` | ocr | Find a laptop with a MIT sticker | **joint** | **joint** | `gen_laptop_mit` @ `8.0s` (`0.962`) | `confirmed_match` |
| `gq02` | feature | Find a black laptop with a green sticker | abstain *(review)* | abstain *(review)* | — *(GT `obs#17` #1 in review)* | `possible_match_review_only` |
| `gq03` | attribute | Find a red bottle with a yellow cap | **joint** | **joint** | `gen_bottle_red_ycap` @ `4.0s` (`0.685`) | `confirmed_match` |
| `gq04` | ocr | Find a notebook labeled CSC 301 | **joint** | **joint** | `gen_notebook_csc301` @ `4.0s` (`0.928`) | `confirmed_match` |
| `gq05` | ocr | Find a textbook titled Deep Learning | **joint** | **joint** | `gen_textbook_dl` @ `8.0s` (`0.964`) | `confirmed_match` |
| `gq06` | feature | Find a blue textbook with a white cover illustration | **joint** | **joint** | `gen_textbook_dl` @ `0.0s` (`0.960`, `illus=1.0`) | `confirmed_match` |
| `gq07` | feature | Find a backpack with a red zipper | **joint** | **joint** | `gen_backpack_navy_redzip` @ `4.0s` (`0.932`) | `confirmed_match` |
| `gq08` | spatial | Find a bottle beside a laptop | **joint** | **joint** *(esc)* | `gen_bottle_red_ycap` @ `4.0s` (`0.685`) | `confirmed_match` |
| `gq09` | spatial | Find a backpack on a chair | **joint** | **joint** | `gen_backpack_navy_redzip` @ `8.0s` (`0.932`) | `confirmed_match` |
| `gq10` | temporal | Find when a bottle was moved | **joint** | **joint** | `gen_bottle_red_ycap` @ `4.0s` (`0.685`, RAFT `51.16 px/f`) | `confirmed_match` |
| `gq11` | temporal | Find when a backpack was placed on a chair | **joint** | **joint** | `gen_backpack_navy_redzip` @ `4.0s` (`0.932`) | `confirmed_match` |
| `gq12` | temporal | Find when a bottle was picked up | **joint** | **joint** | `gen_bottle_picked_up` @ `4.0s` (`0.916`) | `confirmed_match` |
| `gn01` | neg_cat | Find an umbrella | **rejected** | **rejected** | — | `possible_match_review_only` |
| `gn02` | neg_ocr | Find a notebook labeled BIO 999 | **rejected** | **rejected** | — | `insufficient_evidence` |
| `gn03` | neg_dist | Find a backpack with a red zipper *(gen_03)* | **rejected** | **rejected** | — | `possible_match_review_only` |
| `gn04` | neg_dist | Find a black laptop with a green sticker *(gen_03)* | **rejected** | **rejected** | — | `possible_match_review_only` |
| `gn05` | neg_stat | Find when a backpack was placed on a chair *(stationary)* | **rejected** | **rejected** | — | `insufficient_evidence` |
| `gn06` | neg_persp | Find a bottle beside a textbook *(wall vs desk)* | **rejected** | **rejected** | — | `insufficient_evidence` |

---

## 5. Real Authorized CCTV Motion Controls (`G507` Clips 01, 05, 06)

Executed via [`tools/gate_d1_real_probes.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/tools/gate_d1_real_probes.py) strictly on existing authorized Gate C `G507` recordings (`outputs/GateD1/real_cctv_motion_probes.json`, runtime `12.25 s`, peak PyTorch VRAM `855.08 MiB`). These 15 probes test stationary and track-jump controls (zero active `co_motion_only` carrying episodes existed in these three clips; real active carrying probes await physical capture `B1`):

| Control Group | Clip | Probes | Person Overlap | Decisions | False Carry Claims |
|---|---|---:|---:|---|---:|
| Stationary floor suitcase & bag near person | `g507_v2_01_d78d8764e5fd_f2` | 4 | 4/4 | `low_motion: 4` (max obj flow `0.123 px`) | **0** |
| Carrying track & bench transition | `g507_v2_05_941e0bdd49f3_f2` | 6 | 5/6 | `low_motion: 5`, `track_discontinuity: 1` (track 12 jump at `t = 2s`) | **0** |
| Stationary bench handbag & backpack | `g507_v2_06_5b6d7c83c973_f2` | 5 | 0/5 | `low_motion: 5` (max obj flow `0.147 px`) | **0** |
| **Total** | **3 authorized real CCTV clips** | **15** | **9/15** | **`low_motion: 14`, `track_discontinuity: 1`** | **0** |

---

## 6. Stage Processing Times & Peak GPU VRAM (RTX 4060 Laptop, 8 GB VRAM)

All GPU stages executed serially inside `.venv-vision` with `HF_HUB_OFFLINE=1` and `YOLO_AUTOINSTALL=false`. Peak VRAM reflects `torch.cuda.max_memory_allocated()` (PyTorch process memory, distinct from total workstation display/background board memory).

| Pipeline Stage | `dev` Seconds | `dev` Peak PyTorch MiB | `gen` Seconds | `gen` Peak PyTorch MiB | Notes |
|---|---:|---:|---:|---:|---|
| Multi-detector proposals (OmDet + GDINO Tiny) | 22.84* | 2,435.9 | 119.01 | 2,435.9 | *`dev` reuses immutable Gate D proposals (`119` obs); `gen` freshly detects (`91` obs) |
| Hierarchical association + SAM 2.1 + 4 views | 46.02 | 498.3 | 50.98 | 546.3 | Writes SHA-256 verified tight, dest, comp, soft views |
| CPU OCR (PP-OCRv6 Small) + Deterministic Attrs | 240.10 | 0.0 | 404.60 | 0.0 | Runs on both comp/dest masks + child components (`OMP_NUM_THREADS=3`) |
| Multi-obs tracks + RAFT Small single-frame flow | 2.88 | 255.3 | 3.42 | 302.9 | `40` dev tracks / `38` gen tracks; `f -> f+1` RAFT flow |
| OpenCLIP ViT-B/32 region embeddings | 21.56 | 662.8 | 15.07 | 711.6 | Includes model load + all observation views |
| SigLIP 2 Base 384 region embeddings | 27.70 | 810.6 | 20.58 | 858.3 | Includes model load + all observation views |
| Qwen3-VL-2B-Instruct verification + reverse replay | 26.85 load | **4,190.1** | 22.57 load | **4,194.6** | `519` unique calls (`305.2 ms` med) on `dev`; `253` (`283.1 ms` med) on `gen`; `24/24` bit-exact replay |
| Real G507 CCTV RAFT motion controls (15 probes) | 12.25 | 855.1 | — | — | Strictly authorized Gate C recordings |
