# JARVIS Trace — Gate D.1: Retrieval Recovery and Evidence Association Report

**Branch:** `rd/jarvistrace-fine-grained-retrieval` · **Immutable Gate D Parent:** `50256fe` · **Links:** [Benchmark Tables](GATE_D1_RESULTS.md) · [12-Query Failure Matrix](GATE_D1_FAILURE_MATRIX.md) · [Architecture](EVIDENCE_ASSOCIATION_ARCHITECTURE.md) · [Independent QA](INDEPENDENT_VERIFICATION_REPORT.md)

---

## 1. Executive Summary & Decision

Gate D (`50256fe`) established strict single-observation object-level scoring and eliminated false attributions, but left complete positive retrieval at **7/19 (36.8%)** on the shortlisted `SigLIP 2 Base 384` verifier arm (12 legitimate positive queries declined; `6/6` negative queries rejected).

Gate D.1 diagnosed all 12 declined positive queries to their earliest failing stage and implemented a principled **Hierarchical Evidence Association, Non-Destructive Masking, Adaptive Track-Diverse Verification, and Grounded Spatial/Temporal Reasoning** pipeline in [`src/fine_grained/evidence_association.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/evidence_association.py) without relaxing verification thresholds indiscriminately, downloading new model families, or touching production.

### Headline Measured Recovery

| Evaluation Split | Pipeline Arm | Joint @1 | Joint @5 | Attr | Spatial | Action | Neg Rej (FAR) | Wrong Box | Independent Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Development (`dev`, 19+6)** | Gate D `expanded/384/verified` *(baseline)* | 7/19 (36.8%) | 7/19 | 4/9 | 0/3 | 0/2 | 6/6 (0.0%) | 0 | `PASS` (immutable) |
| **Development (`dev`, 19+6)** | **Gate D.1 `d1/384/adaptive_d1`** | **17/19 (89.5%)** | **17/19** | **8/9** | **3/3** | **2/2** | **6/6 (0.0%)** | **0** | **`PASS` (24/24 replay)** |
| **Development (`dev`, 19+6)** | Gate D.1 `d1/openclip/adaptive_d1` | 16/19 (84.2%) | 16/19 | 7/9 | 3/3 | 2/2 | 6/6 (0.0%) | 0 | `PASS` (24/24 replay) |
| **Disjoint Unseen (`gen`, 12+6)** | **Gate D.1 `d1/384/adaptive_d1`** *(zero tuning)* | **11/12 (91.7%)** | **11/12** | **6/7** | **2/2** | **3/3** | **6/6 (0.0%)** | **0** | **`PASS` (24/24 replay)** |
| **Disjoint Unseen (`gen`, 12+6)** | Gate D.1 `d1/openclip/adaptive_d1` *(zero tuning)* | 11/12 (91.7%) | 11/12 | 6/7 | 2/2 | 3/3 | 6/6 (0.0%) | 0 | `PASS` (24/24 replay) |

### Governance Decision

- **Exceeds the Gate D.1 development research target (`>= 15/19`):** Recovered **+10 complete positive matches** (`7/19 -> 17/19`) on `dev` while maintaining **`6/6` negative rejection (`0%` FAR)**, **`0` wrong-box attributions**, and eliminating Gate D's rank-4 *Operating Systems* book distractor.
- **Demonstrates out-of-sample generalization without tuning:** Achieved **`11/12` (`91.7%`) complete positive accuracy, `6/6` negative rejection (including stationary non-placement and 2D perspective-trap controls), `0` wrong boxes, `0` duplicate observations, and `0` incomplete secondary results** on a freshly synthesized disjoint suite (`gen`).
- **Shortlist clearly differentiated (`SigLIP 2 Base 384 > OpenCLIP`):** Retain `OpenCLIP ViT-B/32` as the frozen control and `SigLIP 2 Base 384` as the shortlisted candidate. `SigLIP 2 Base 384` outperformed `OpenCLIP` on `dev` (`17/19` vs `16/19`, retrieving `cq07` via the attached-cap bottle `obs#1+#5`) and hit `11/12` on `gen` in Stage 1 (`102` VLM calls with `fixed4_diverse`), whereas `OpenCLIP` required adaptive Stage 2 escalation (`181` VLM calls) to close `gq08`.
- **Readiness remains strictly Level 4 (NOT Level 5):** Production (`1e3c821` in `group8-visual-asset-retrieval`), approved UI layouts, deployment files, and the immutable Gate D artifacts (`outputs/GateD/`) are completely untouched. Physical CCTV acquisition (`B1`: 21 original takes across 6 sessions + independent dual annotation) remains the mandatory external gate before authorized physical evaluation or any Level 5 claim.

---

## 2. Root-Cause Recovery Breakdown (12 Declined Gate D Positives)

Every one of the 19 Gate D positives had a localized candidate (`IoU >= 0.50`) in the expanded proposal pool (`19/19` coverage). None failed at candidate generation. The complete frame-by-frame evidence trace is recorded in [`GATE_D1_FAILURE_MATRIX.md`](GATE_D1_FAILURE_MATRIX.md) and [`outputs/GateD1/failure_matrix.json`](../../outputs/GateD1/failure_matrix.json):

1. **Destructive Masking of Surface Child Components (`cq10`, `cq14` — Recovered):**
   - *Cause:* Naive rectangle subtraction punched gray holes over separately detected sticker boxes (`obs#6/14/21` NASA sticker, `obs#7/15/23` red circular sticker), erasing `"NASA"` OCR (`"NASA" -> ""`) and collapsing `cq10` VLM mask scores (`0.9999 -> 0.0001`).
   - *Fix:* SAM-corroborated `interior_component` classification (`cov_Q >= 0.78`, `area_ratio <= 0.48`, non-furniture parent, non-null SAM silhouette overlap `>= 0.40`, temporally upgraded across track frames and downgraded on parent-relocation detachment) preserves child pixels inside `component_preserving_mask` and binds explicit `[parent_obs_id, child_obs_id]` provenance.
   - *Measured Result:* `cq14` mask OCR restored (`"" -> "NASA"`, rank-1 `obs#18` `IoU = 0.953`, persisted `vlm_comp_mask = 0.88080`, `vlm_tight = 0.98409`); `cq10` mask VLM jumped `0.00006 -> 1.0000` (rank-1 `IoU = 0.953`).
2. **Destructive Masking by Supporting Furniture & Whole-Frame Scene Boxes (`cq03`, `cq08`, `cq16`, `cq19` — Recovered):**
   - *Cause:* Enclosing `office_chair` (`obs#36/50`), larger backrest proposals (`obs#39/53`), and whole-frame boxes (`obs#69` `[3, 4, 1277, 716]`) erased 100% of enclosed portable objects (`fraction = 0.00`), and `obs#46` clipped the backpack's top carry handle.
   - *Fix:* Explicit `scene_background_box` filtering, `supporting_container` non-erasure (plus forbidding `FURNITURE_ANCHOR_LABELS` from owning portable interior children so chairs never steal backpack queries), and a narrow non-neighbor top halo (`+11%` top, `soft_mask`) with all independent/disjoint neighbors forced to exact neutral gray `128`.
   - *Measured Result:* `obs#46` mask retention jumped `0.000 -> 0.917`, `cq08` soft-halo VLM jumped `0.00001 -> 0.99999`, while plain backpack distractor `cn06` (`obs#97`) stayed at `0.00001` (`0` wrong boxes across every arm).
3. **Split Attached Object Components (`cq07` — Recovered):**
   - *Cause:* `ctrl_01` detector split `bottle_yellow_cap` into body (`obs#1`) and rim-touching yellow cap (`obs#5`, `y2 = 389` touching `y1 = 387`), dropping body VLM to `0.0000`, while `ctrl_03` bottles were wiped to `fraction = 0.00` by scene boxes.
   - *Fix:* `attached_top_component` rim-contact association constructs an extended union box (`obs#1` `IoU 0.6967 -> 0.8864`, `obs#20` `0.7115 -> 0.9107`) and preserves the temporally corroborated attached cap (`frames [0, 16, 32]`) inside `component_preserving_mask`.
   - *Measured Result:* `obs#1` VLM jumped `0.0000 -> 1.0000` on extended tight, component mask, and soft mask simultaneously; `cq07` confirmed at rank 1 on `d1/384/adaptive_d1` (`obs#1`, `IoU = 0.8864`).
4. **Grounded Spatial Relationship Reasoning (`cq15`, `cq16`, `cq17` — 3/3 Recovered on `dev`, 2/2 on `gen`):**
   - *Cause:* Gate D hard-skipped all `spatial` queries (`0/3`).
   - *Fix:* `evaluate_grounded_spatial_relation()` enforces geometric support/adjacency, intervening-object blocking, co-planar baseline alignment (`|y2_s - y2_a| <= 0.42·max(h)` or vertical overlap `>= 0.35`), scale plausibility, and explicit **`ambiguous_perspective`** abstention BEFORE verifying subject, anchor, and third-object-masked pair-union views (deduplicated per `subject_track`).
   - *Measured Result:* `cq15`, `cq16`, `cq17` (`3/3`) and unseen `gq08`, `gq09` (`2/2`) confirmed with independently audited subject AND anchor GT localization; wall-shelf vs desk trap `gn06` cleanly abstained as `ambiguous_perspective`.
5. **Grounded Temporal & RAFT Optical-Flow Reasoning (`cq18`, `cq19` — 2/2 Recovered on `dev`, 3/3 on `gen`):**
   - *Cause:* Gate D hard-skipped all `temporal` queries (`0/2`).
   - *Fix:* Multi-observation track linking + pixel occupancy L1 transition checks + consecutive single-frame (`f -> f+1`) **RAFT Small** optical flow (fixing 4-frame receptive-field loss on fast motion: measured `60.989 px/frame` on `cq18` vs `62.80 px/frame` Euclidean / `62.0 px/frame` horizontal speed, and `51.162 px/frame` on unseen `gq10`). Unsampled gaps explicitly emit `gap_warnings`.
   - *Measured Result:* `cq18` (`moved`), `cq19` (`placed on chair`), and unseen `gq10` (`moved`), `gq11` (`placed`), `gq12` (`picked_up`) all confirmed at rank 1 (`5/5` combined), while stationary backpack control `gn05` rejected (`insufficient_evidence`) and **15/15 real authorized G507 CCTV probes produced zero false carry claims**.
6. **Adaptive Track-Diverse Candidate Verification (`Section 4`) & Distractor Rejection (`cq09`):**
   - Deduplicating Stage 1 to 4 distinct tracks cut VLM calls by ~19% (`206 -> 167` on `dev`, `121 -> 102` on `gen` for 384). Bounded Stage 2 escalation (`4 -> 12` tracks, triggered ONLY when Stage 1 yields 0 confirmations) recovered `cq01` on `dev` (`15/19 -> 16/19`) and `gq08` on `gen` (`10/12 -> 11/12`) for OpenCLIP with zero false accepts.
   - Adding a targeted graphic-illustration check (`illus_vlm > 0.50`) + `lower_white_ratio >= 0.015` eliminated Gate D's rank-4 *Operating Systems* false positive on `cq09` (`obs#38` rejected with `illus_vlm = 0.0000`) while passing unseen illustrated textbook `gq06` (*Deep Learning* vs *Compiler Design*, `illus_vlm = 0.99999`).

---

## 3. Honest Remaining Limitations & Separated Review Mode (`Section 9`)

Gate D.1 explicitly refuses to manufacture 100% synthetic recall by lowering verification thresholds:

- **Two Schematic Positive Abstentions on `dev` (`cq05`, `cq11`):** Both `cq05` (*Find an earbud case*, `obs#29` 67×57 flat white rectangle with green dot) and `cq11` (*Find a phone with a transparent case*, `obs#11` dark schematic rectangle) received VLM scores `<= 0.0007` on every view. Gate D.1 classifies both as **`possible_match_review_only`** and surfaces the exact ground-truth box as candidate #1 in separated **Review Mode**, without presenting them as confirmed matches.
- **One Unseen Positive Abstention on `gen` (`gq02`):** *Find a black laptop with a green sticker* abstained honestly (`comp = 0.0003`, `soft = 0.0001`) while placing the true laptop (`obs#17`) at #1 in Review Mode and rejecting the scoped negative control `gn04`. No post-hoc tuning was performed on `gen`.
- **Two Secondary Rank-2 Incomplete Rows on `dev`:** `cq04` rank 2 (`obs#107`, dark rectangular backpack mistaken by VLM for a power bank) and `cq10` rank 2 (`obs#73`, `distant_laptop_red_sticker` in `ctrl_03_lowlight_distant_blur`, outside `cq10`'s `ctrl_01` target scope). On `gen`, `0` incomplete rows were returned across all 8 arms.
- **Physical CCTV Validation Still Required (`B1`):** Synthetic scenes prove architectural mechanisms, non-destructive masking, and distractor/perspective safeguards, but **cannot** certify real-world camera blur, compression, lighting, or human-carrying recall (all 15 G507 real probes tested stationary/discontinuity controls, with no active carrying episode in those clips). The 21-take physical CCTV protocol (`CCTV_RECORDING_PROTOCOL.md`, `CCTV_SHOOT_SHEET.md`, `outputs/B4/JarvisTrace-Recording-Kit.zip`) remains pending human recording and independent dual annotation.

---

## 4. Verification, Regression & Deployment Integrity Summary

- **Independent Standard-Library Score Audits (`python -I tools/gate_d1_audit.py`):** Independently recomputes observation/feature key binding, unique GT IoU, time, category, OCR grounded in `features_d1.json`, dual-view VLM thresholds, spatial GT anchor localization, persisted temporal events in `tracks_and_events.json`, duplicate-observation absence, and `24/24` bit-exact reverse-order VLM replay (`max_abs_diff = 0.0`):
  - `dev`: **`PASS`** (`119` observations, `208` returned candidates, `8` arms, `24/24` replay exact, `0` violations).
  - `gen`: **`PASS`** (`91` observations, `100` returned candidates, `8` arms, `24/24` replay exact, `0` violations).
- **Independent QA Subagent Review & Remediation:** A read-only QA subagent audited all Gate D.1 code, raw artifacts, and reports, identifying 5 major findings (`M-01`–`M-05`) and 7 minor items (`m-01`–`m-07`), ALL of which were remediated and re-verified before final sign-off (full register in [`INDEPENDENT_VERIFICATION_REPORT.md`](INDEPENDENT_VERIFICATION_REPORT.md)).
- **Immutable Gate D Parity:** Re-running `python -I tools/gate_d_audit.py outputs/GateD datasets_rd/controlled_fine_grained/controlled_manifest.json` matched `outputs/GateD/audit.json` **100% identically (`True`)**.
- **Disposable PostgreSQL 17 (`pgvector 0.8.7`) + Security/RBAC + Retrieval Regression Suite:** **`114 passed, 10 subtests passed, 0 skipped, 0 failed in 31.44 s`** (`outputs/GateD1/postgres.log`), covering `test_gate_d1.py` (9 tests), `test_gate_d.py`, `test_gate_c.py`, `test_gate_b_{acquire,admission,wheels}.py`, `test_fine_grained_retrieval.py`, `test_stage12_workspace_{security,api}.py`, `test_stage12_worker.py`, `test_hybrid_search.py`, and `test_protected_derivatives.py`. Disposable container removed after run.
- **Deployment & Production Preservation:** `git diff 50256fe -- frontend/ src/stage12.py deploy/ migrations/` is **empty**; `docker compose -f deploy/docker-compose.yml config --quiet` validates cleanly with required secret env vars (exit `0`); frozen production repo `C:\Users\hp\Documents\group8-visual-asset-retrieval` remains untouched at `1e3c821`; prior archives `outputs/GateD/JarvisTrace-Gate-D-Review.zip` and `outputs/B6/Gate-B-Review-4.zip` are preserved untouched.

---

## 5. Exact Reproduction Commands

All commands run offline inside `C:\Users\hp\Documents\ChatGPT\jarvistrace-rd` using the existing `.venv-vision` environment and cached models (zero downloads):

```powershell
$py = (Resolve-Path .\.venv-vision\Scripts\python.exe).Path
$env:PYTHONPATH = "$PWD/outputs/GateC/deps;$PWD;$PWD/scene-search-prototype;$PWD/outputs/gateB/deps"
$env:HF_HUB_OFFLINE = "1"
$env:YOLO_AUTOINSTALL = "false"
$env:OMP_NUM_THREADS = "3"

# 1. Regenerate 12-query failure matrix from immutable Gate D outputs
& $py -m tools.gate_d1_diagnose

# 2. Generate disjoint generalization dataset (3 unseen clips, 12+6 queries)
& $py -m tools.gate_d1_generate_generalization

# 3. Run full Gate D.1 pipeline on dev and disjoint gen (GPU stages run serially)
& $py -m tools.gate_d1_pipeline --split dev --stage all
& $py -m tools.gate_d1_pipeline --split gen --stage all

# 4. Run real authorized G507 CCTV motion controls (15 probes)
& $py -m tools.gate_d1_real_probes

# 5. Run independent stdlib audits (zero project imports)
& $py -I tools/gate_d1_audit.py outputs/GateD1/dev datasets_rd/controlled_fine_grained/controlled_manifest.json
& $py -I tools/gate_d1_audit.py outputs/GateD1/gen datasets_rd/gate_d1_generalization/generalization_manifest.json

# 6. Render before-and-after visuals and package verified review ZIP
& $py -m tools.gate_d1_visuals
& $py -m tools.gate_d1_visuals --package

# 7. Run unit tests (and full PostgreSQL regression suite with GROUP8_TEST_POSTGRES=1)
& $py -m pytest -q -rs tests/test_gate_d1.py tests/test_gate_d.py tests/test_gate_c.py
```
