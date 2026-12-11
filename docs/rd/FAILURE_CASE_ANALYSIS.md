# JARVIS Trace — Failure Case Analysis & Corrective Engineering Log (Milestones R3–R9)

> **12 December 2026 · current status** A broad category match, secondary colour leakage, a 407.89 px association jump and unverified candidates beyond rank five explain the reconstructed carrying error. See the paired source-frame analysis and no-VLM regression below. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Every genuine failure mode observed during benchmarking is documented candidly below alongside root cause, visual/quantitative evidence, implemented mitigations, and remaining fundamental boundaries.

## 1. Real Authorized CCTV Failure Modes

### 1.1 Resolved During R9 Iteration — Carrier Clothing Color Misattribution (`G507_ABC_q09`)
- **Query:** `"A person in an orange shirt carrying a shoulder bag."` (`present = true`)
- **Observed Failure (Pre-Fix `r8_r9_hybrid_e2e.json`):** Returned `overall_outcome = "insufficient_visual_detail"` (`0` accepted hits).
- **Root Cause:** [`query_parser.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/query_parser.py) extracted `"orange"` into `primary_colors = ["orange"]`, applying a hard color contradiction penalty to the **shoulder bag** (which is dark/brown) rather than recognizing `"orange"` modified `"shirt"` (carrier clothing context).
- **Corrective Fix:** Added `CARRIER_CLOTHING_PATTERN` in `query_parser.py` so color tokens modifying clothing nouns (`shirt`, `jacket`, `coat`, `hoodie`, `dress`, `pants`, etc.) are excluded from portable-object `primary_colors` while remaining in the full natural-language query verified by OpenCLIP + Qwen3-VL on the person+bag context crop. Added regression test in `tests/test_fine_grained_retrieval.py`.
- **Verified Post-Fix Result (`r9_real_cctv_postfix.json`):** Hit **Rank 1** (`possible_match`, `1,418 ms`), lifting Real Authorized CCTV Recall@1 and Recall@5 from **`0.80 -> 1.00` (`5/5`)**.

### 1.2 Resolved Between R4 and R8/R9 — Lookalike False Accept (`JT_VAL_q02`) & Stationary Dark Bag Recall (`G507_R2_q02`)
- **`JT_VAL_q02` ("Red wheeled suitcase", `present = false`):**
  - *R4 Failure:* Qwen3-VL scored a red cylindrical object `0.963` (`false accept`).
  - *Fix:* Hardened the single-pass forensic prompt in [`src/eval_lab/adapters/embeddings.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/eval_lab/adapters/embeddings.py) to explicitly require every queried component (`wheels`, `handle`, exact color, exact action) to be visibly confirmed before emitting `Yes`.
  - *Result:* Cleanly abstained (`insufficient_visual_detail`, `0` accepted).
- **`G507_R2_q02` ("A dark bag resting on a bench", `present = true`):**
  - *R4 Failure:* Missed (`R@5 = 0.0`, `vlm = 0.00002`) because top OpenCLIP crops focused on seated people rather than the dark bag on the bench.
  - *Fix:* Full object-centric `YOLO11s-960` indexing + grounded spatial indexing (`on`) surfaced the bag-on-bench observation directly to the reranker.
  - *Result:* Hit **Rank 1** (`strong_match`, `vlm = 0.9627`).

### 1.3 Unresolved Remaining Real CCTV Failure — Proximity vs Active Carrying (`G507_R2_q04`)
- **Query:** `"A person carrying a blue handled case."` (`present = false` in `G507_R2`)
- **Observed Failure (`r8_r9_hybrid_e2e.json` & `r9_real_cctv_postfix.json`):** False accept (`strong_match`, `vlm = 0.9770`, `g507_v2_01_d78d8764e5fd_f2` at `0.0s`). This is the **sole remaining negative false accept (`NegFAR = 0.125`, 1/8)**, exceeding the `<= 5%` target.
- **Root Cause:** Clip `g507_v2_01` genuinely contains a **blue handled case resting on the floor immediately beside a seated person**. On a single static keyframe crop, the 2B VLM conflates close hand/body proximity to a stationary case with the dynamic verb `"carrying"`.
- **Remediation Path (Not Hacked):** Action verbs (`carrying`, `picking up`, `holding`) require **temporal multi-frame verification** — confirming object centroid displacement (`spatial_temporal.py` `moved` event) coupled with person-box co-motion across `>= 3` consecutive frames rather than trusting a single-frame VLM logit.

### 1.4 Legacy Low-Resolution CCTV Detection Floor (`LeftBag.mpg` 384×288)
- **Observed Failure (`r7_tracking_seg.json`):** Both `ByteTrack` and `BoT-SORT` with `YOLO11s-960 (conf=0.12)` returned **`0` portable-object tracks** on legacy 288p CAVIAR `LeftBag` clips (bag size ~22×18 px), while achieving **`100%` (`90/90` frame) continuity** on 720p `JT-V03` and high-angle `CAP-03`.
- **Diagnosis:** Genuine physical pixel-floor limit (`< 32 px` compressed CIF objects lack recognizable portable-object texture). Documented as a mandatory `>= 720p` stream requirement in [`CAMERA_CAPABILITY_GUIDE.md`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/docs/rd/CAMERA_CAPABILITY_GUIDE.md).

---

## 2. Controlled Fine-Grained Suite Failure Modes (`r8_r9_hybrid_e2e.json` & `r5_attributes_ocr.json`)

### 2.1 Three Missed Positive Queries in Controlled 25q (`R@5 = 0.8421`, 16/19 positive, 0/6 NegFAR)
1. **`cq05` ("Find an earbud case"):** `no_reliable_match` (`0` accepted). The schematic white square drawn in the synthetic fixture lacked 3D specular/hinge cues, so `Qwen3-VL-2B` rightly refused to call a flat white rectangle an earbud case. Requires real physical CCTV footage (`B1`) plus open-vocab detection (`B2`) to evaluate authentically.
2. **`cq09` ("Find a red textbook with a white cover illustration"):** Returned **`partial_match`** (`0` accepted above strong/possible threshold). `OpenCV HSV` correctly confirmed `primary_color=red` and `secondary_colors=['white']`, but had no generic detector for the semantic phrase `"cover illustration"`, and `Qwen3-VL-2B` scored the schematic diagram below the strict forensic `Yes` bar. Notably, the system **did not hallucinate** — it honestly surfaced `partial_match`.
3. **`cq11` ("Find a phone with a transparent case"):** Returned **`insufficient_visual_detail`**. Translucent/specular clear plastic over a dark phone chassis produces subtle low-contrast edge reflections that fail both HSV color cues (`phone_transparent` misclassified as `blue` screen glare in R5) and 2B VLM verification. Even on real CCTV, transparent cases are a genuinely hard optical edge case unless captured close-up (`<= 2.5 m`, `4MP`).

### 2.2 Blind CLAHE OCR Degradation (Resolved in R5)
- **Observed Failure (`r5_attributes_ocr.json`):** Running `enhance_for_ocr_forensic` (CLAHE) unconditionally across all crops **worsened** `RapidOCR PP-OCRv4` CER from **`0.0612 -> 0.3265`** (e.g., `notebook_sen403` spiral binding rings were sharpened into spurious `"000000000000 SEN403"` characters!).
- **Fix:** Gated CLAHE strictly behind low-exposure / low-contrast checks (`exposure_mean < 70` or `dynamic_range < 45`) and preserved raw original-resolution crops as the default OCR input.

### 2.3 False Geometric Merges on Shared Object Templates (Mitigated in R6)
- **Observed Failure (`r6_instance_matching.json`):** `LightGlue+ALIKED` achieved `100%` Top-1 (`7/7`) and `100%` hard-distractor discrimination (`7/7`), but triggered `3` geometric verification flags (`>= 12` RANSAC inliers) between *different* objects that shared identical structural outlines (e.g., `textbook_algorithms` vs `textbook_os`: `183` true inliers vs `18` distractor border inliers; `notebook_sen403` vs `green_notebook_bio101`: `80` true vs `23` spiral-ring inliers).
- **Architectural Safeguard:** Local feature matching (`SIFT` / `LightGlue+ALIKED`) is strictly used as a **relative hypothesis ranking signal** combined with global appearance embeddings and OCR/color consistency — **never** as an automatic object-identity merge gate.

### 2.4 Synthetic-to-Real Detector Domain Gap (R3)
- COCO-trained `YOLO11n-640` scored `0.000` on flat 2D schematic synthetic clips (`r3_detectors.json`), proving synthetic 2D fixtures must NEVER be used to benchmark neural object detectors. All neural detector selection (`YOLO11s-960` vs `YOLO11n-640` vs `YOLO11m-640` vs `SAHI_512`) was therefore performed exclusively on **real authorized CCTV frames** (`r3_detectors.json` & `r3_detector_comparison_jt_v03.png`).

---

## 3. Acceptance Target Gap Summary (Section 10 Audit)

| Section 10 Engineering Target | Measured Outcome | Status | Remaining Gap / Cause |
| --- | --- | :---: | --- |
| Category Recall@5 `>= 95%` | **100% (5/5)** Real CCTV *(post-fix)*; **100% (3/3)** Controlled COCO | **MET** *(small real N=5)* | Needs larger physical fine-grained CCTV test set (`B1`) for tight CIs |
| Fine-grained Recall@5 `>= 85%` | **84.21% (16/19)** Controlled all-query (`100%` attr/OCR/spatial/temporal; `50%` distinctive schematic) | **NEAR (-0.8%)** | 3 schematic edge cases (`earbud case`, `cover illustration`, `transparent case`) + pending real physical CCTV (`B1`) |
| Negative-query FAR `<= 5%` | **`0.0%` (0/6)** Controlled; **`12.5%` (1/8)** Real CCTV (`0.0%` on `G507_ABC` & `JT_VAL`) | **GAP on Real CCTV (+7.5%)** | Single false accept `G507_R2_q04` (seated proximity vs active `"carrying"`); requires temporal co-motion gating |
| Indexed search P95 `<= 5.0 s` | **`1,003 ms`** Controlled; **`1,763–2,279 ms`** Real CCTV warm *(cold 1st VLM load `12.6–32.8 s`)* | **MET (Warm)** | Keep reranker warm on `>= 16 GB` commercial GPU or pre-warm on interactive search session |
| Accurate playback & timestamps | Verified via `pytest` (`280/280`) + Playwright (`64/64`) + original clip SHA-256 provenance | **MET** | — |
| Zero fabricated visual details / no AI recording interruption / no OOM / restart recovery | Verified via `r13_fault_injection.json` (`9/9`) & `r10_optimization.json` (`4` clean LRU evictions) | **MET** | 7-day sustained soak test still pending (`B4`) |
