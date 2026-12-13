# JARVIS Trace — Evidence Association Architecture (Gate D.1)

**Branch:** `rd/jarvistrace-fine-grained-retrieval` · **Parent Baseline:** `50256fe` (Gate D, preserved immutable) · **Core Implementation:** [`src/fine_grained/evidence_association.py`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/evidence_association.py)

> **Scope & Safety Boundary:** This architecture operates strictly inside the isolated R&D branch. Production APIs, approved frontend layouts, deployment configurations, and the sealed physical CCTV evaluation split remain untouched. Containment, proximity, or co-motion never establish legal ownership, personal identity, or guaranteed carrying.

---

## 1. Architectural Motivation

Gate D (`50256fe`) proved that frame-level retrieval can return the right clip and timestamp while still localizing the **wrong physical object**, and that naive overlap-rectangle subtraction (`isolate()`) causes severe false abstentions (7/19 complete positive matches on SigLIP 2 Base 384; 12 legitimate positives declined) via four distinct structural defects:

1. **Destructive Masking of Child Features:** Separately proposed surface markings (`NASA` sticker, red circular sticker, backpack pocket/zipper) were punched out as neutral-gray holes inside their parent's mask, dropping VLM scores from `1.0000` to `0.0001` and erasing OCR strings (`"NASA"` → `""`).
2. **Destructive Masking by Supporting Surfaces & Scene Boxes:** Larger furniture containers (`office_chair` under `backpack`) and whole-frame/desk false-positive boxes (`[3, 4, 1277, 716]` covering 99% of `ctrl_03`) subtracted 100% of every enclosed portable object (`fraction = 0.00 < 0.50`).
3. **Split Attached Components & Clipped Protrusions:** Open-vocabulary detectors frequently separated attached top components (`bottle` body vs `yellow cap`) or clipped narrow carry handles right above a bag's top border.
4. **Unimplemented Grounded Spatial & Temporal Channels + Non-Diverse Fixed Budget:** All five spatial/temporal queries (`cq15`–`cq19`) were hard-skipped, and repeated frames of the same distractor consumed multiple slots of the fixed 4-candidate verifier budget.

---

## 2. System Pipeline Overview

```mermaid
flowchart TD
    A["Multi-Detector Proposals (OmDet-Turbo + Grounding DINO Tiny)"] --> B["SAM 2.1 Full-Frame Masks per Proposal"]
    B --> C["Hierarchical Pairwise Association (associate_frame_observations)"]
    C --> C1["scene_background_box -> Exclude & Ignore"]
    C --> C2["supporting_container -> Ignore Mask Subtraction + Spatial Support Candidate"]
    C --> C3["interior_component (SAM silhouette + temporal co-motion) -> Preserve & Bind Child Provenance"]
    C --> C4["attached_top_component (rim contact + horizontal centering) -> Extended Union Box + Child Provenance"]
    C --> C5["independent_neighbor -> Strictly Subtract SAM Mask (Gray 128)"]
    C3 & C4 & C5 --> D["Auditable Views: Tight | Component-Preserving Mask | Soft Halo Mask | Child Regions"]
    D --> E["PP-OCRv6 Small + Deterministic Attributes (Color, Markings, Lower-Cover Graphic)"]
    D --> F["OpenCLIP / SigLIP 2 384 Embeddings + Multi-Observation Tracks"]
    F --> G["RAFT Small Optical Flow + Grounded Temporal Transitions (moved / placed / picked_up)"]
    E & F & G --> H{"Query Router (ParsedQuery)"}
    H -->|Category / Attr / Feature / OCR| I["Adaptive Track-Diverse Staged Verifier (Stage 1: 4 tracks -> Stage 2: up to 12)"]
    H -->|Spatial| J["Grounded Geometry + Perspective Abstention + Subject/Anchor/Pair Verification"]
    H -->|Temporal| K["Grounded State Transition + RAFT Flow + Category/Anchor Verification"]
    I & J & K --> L["Product Outcome Splitter: Confirmed Match | Possible Match (Review Mode) | Insufficient Evidence"]
```

---

## 3. Hierarchical Object-Feature Association (`Section 2`)

Every overlapping pair `(P, Q)` in frame `(video_id, frame_idx)` is classified deterministically by [`classify_box_relationship()`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/evidence_association.py#L79-L207):

| Class | Geometric & Segmentation Criteria | Mask Action on `P` | Ownership / Provenance Contract |
|---|---|---|---|
| `scene_background_box` | `area(Q) / frame_area > 0.35` touching ≥ 3 frame edges, OR `> 0.50` non-furniture | **Ignore** (never subtracted) | Excluded from portable-object retrieval |
| `duplicate_fragment` | `IoU(P, Q) ≥ 0.55` | **Ignore** | Deduplicated at same frame |
| `supporting_container` | `cov_P ≥ 0.72` AND `area(Q) / area(P) ≥ 1.25` | **Ignore** (never erases foreground `P`) | Recorded as `spatial_support_candidate` for `on` reasoning |
| `interior_component` | `cov_Q ≥ 0.78`, `area(Q)/area(P) ≤ 0.48`, `P` is NOT a furniture anchor (`FURNITURE_ANCHOR_LABELS`), `Q` is non-furniture, AND **SAM silhouette agreement ≥ 0.40** (`(mask_P & box_Q).mean()`, requiring a non-null SAM mask!) | **Preserve** inside `P`'s mask | Tagged `candidate_surface_feature`; upgraded to `temporally_corroborated_component` ONLY when relative offset `(dx/w, dy/h)` persists within `0.14` across ≥ 2 track frames; downgraded to `detached_coincidental_overlap` (`temporal_detached = True`) if `P` relocates `> 35 px` while `Q` stays behind at the old scene coordinates |
| `attached_top_component` | `area_ratio ≤ 0.32`, `width(Q) ≤ 0.85·width(P)`, horizontal containment ≥ 0.72, `Q.y1 < P.y1`, vertical rim contact within `[-0.14·h, +0.05·h]`, `Q` not a major independent category | **Union** into `extended_box` & `component_preserving_mask` | Recorded with explicit `[parent_obs_id, child_obs_id, top_gap_px, temporal_corroborated]` provenance |
| `independent_neighbor` | Any remaining overlap (including boxes inside `P`'s bounding rectangle but **outside** `P`'s SAM foreground silhouette!) | **Strictly Subtract** `Q`'s SAM mask → neutral gray `128` | Prevents neighbor colors, stickers, or text from contaminating `P` |

**Safeguard Against Naive Containment:** A box inside `P`'s bounding rectangle whose pixels lie outside `P`'s SAM 2.1 silhouette (`sam_silhouette_agreement < 0.40`) — or when no SAM mask is provided — is automatically downgraded to `independent_neighbor` and excluded. Containment alone never establishes attachment or ownership.

---

## 4. Non-Destructive Masking & Six-Strategy Comparison (`Section 3`)

[`build_observation_views()`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/evidence_association.py#L335-L457) writes SHA-256 verified views for every observation:

1. **Original Tight Crop (`tight_raw` / `tight`):** Unmasked crop (extended to include verified `attached_top_component` when present).
2. **Gate D Destructive Mask (`dest_mask`):** Retained strictly for before/after ablation.
3. **Component-Preserving Mask (`comp_mask`):** SAM mask of `P` unioned with verified attached/interior component masks, minus ONLY `independent_neighbor` masks (withheld pixels = exact `128`, verified before attribute extraction).
4. **Soft Halo Mask (`soft_mask`):** Keeps `comp_mask` pixels at `alpha = 1.0`, adds a narrow non-neighbor boundary halo (`+11%` top for slightly clipped carry handles/caps, `+4%` sides, `+3%` bottom, Gaussian blend `sigma = 1.2` over `[0.88, 1.0]`), while **strictly forcing every `independent_neighbor` and nearby disjoint object intersecting the halo to `alpha = 0.0` (exact neutral gray `128`)**.
5. **Feature-Specific Child Regions:** Child component crops run OCR and deterministic attribute detectors independently and link confirmed readings back to `parent_obs_id` with full `[source_sha256, frame, parent_obs_id, child_obs_id, relation, mask_hash]` keys.
6. **Multi-Observation Track Corroboration:** High-confidence same-object tracks corroborate OCR/features across frames while preserving the exact list of `ocr_source_obs_ids`.

---

## 5. Adaptive Staged Verification & Distractor Safeguards (`Section 4 & Section 9`)

- **Track-Diverse Stage 1 (`budget = 4`):** Selects the highest-ranked eligible representative from **up to 4 distinct object tracks** (preventing repeated frames of one distractor from exhausting the budget).
- **Bounded Adaptive Stage 2 (`budget_max = 12`):** Executes **only when Stage 1 yields zero confirmed matches**, stepping through up to 8 additional distinct tracks with immediate early exit upon confirmation.
- **Dual-View Confirmation Policy & Pre-VLM Eligibility:**
  - Pre-VLM eligibility requires `can_resolve_category == True`, `sam >= 0.50`, and `component_fraction >= 0.50`. When a query requests fine detail (`requires_fine_detail`), `can_resolve_small_marking == True` is required unless the observation has an `attached_top_component` OR the query requests strictly a color-resolvable attribute (`can_resolve_color == True`, `primary_colors` non-empty, zero tiny markings or OCR terms). Primary-color pre-filtering admits observations where the requested color occupies `>= 14%` of foreground pixels (`_color_eligible`) before VLM confirmation.
  - Confirmation evaluates `comp_mask` and `soft_mask` first (lazy-evaluating `tight` ONLY when `comp_mask > 0.50` and `soft_mask <= 0.50`), requiring `component_preserving_mask > 0.50` AND (`soft_mask > 0.50` OR `tight > 0.50`), OR high-certainty soft-halo protrusion recovery (`soft_mask >= 0.90` on a quality-eligible observation with `component_fraction >= 0.50` and zero neighbor bleed).
- **Distinctive-Feature Anti-Distractor Guard:** When a query specifies a cover illustration, a targeted visual graphic check (`illus_vlm > 0.50`) plus lower-half non-text white density (`lower_white_ratio >= 0.015`) rejects title-only distractors (e.g., *Operating Systems* vs *Introduction to Algorithms*).
- **Separated Product Review Mode (`Section 9`):** [`classify_product_outcome()`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/evidence_association.py#L1015-L1037) partitions outputs into `confirmed_match`, `possible_match_review_only` (uncertain candidates inspected separately by humans, never counted as confirmed), and `insufficient_evidence`.

---

## 6. Grounded Spatial Reasoning (`Section 5`)

[`evaluate_grounded_spatial_relation()`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/src/fine_grained/evidence_association.py#L589-L707) evaluates geometric & scene-plane constraints BEFORE visual pair verification:

- **`beside` / `next_to`:** Rejects nested pairs (`IoU >= 0.30`), enforces horizontal gap ≤ `0.75 × max(w_s, w_a)`, checks for **intervening independent objects** along the connecting band, and enforces **co-planar baseline alignment** (`|y2_s - y2_a| <= 0.42 × max(h_s, h_a)` OR vertical overlap ≥ `0.35`) plus scale plausibility (`0.12 <= scale_ratio <= 8.5`). Pairs failing baseline/scale alignment abstain explicitly as **`ambiguous_perspective`** (distinguishing 2D image-plane proximity from physical adjacency!).
- **`on`:** Requires horizontal containment `>= 0.55`, vertical support/seat contact, and plausible scale; grazing edges abstain as `ambiguous_perspective`.
- **Visual Verification:** Confirms anchor identity (`max(comp_mask, soft_mask) > 0.50` OR exact detector alias match with `conf >= 0.30`), subject identity (same rule), and a soft-masked pair-union crop (masking unrelated third objects; passes when `pair_vlm > 0.50` OR when `subject_vlm >= 0.90`, `anchor_ok`, and grounded geometry `score >= 0.85`), deduplicated per `subject_track` so spatial reasoning never relies solely on unconstrained language-model assertions or returns duplicate subject observations.

---

## 7. Grounded Temporal & RAFT Optical-Flow Reasoning (`Section 6 & Section 7`)

- **Intra-Video Track Linking (`build_multi_observation_tracks`):** Mutual nearest-neighbor stationary linking (`IoU >= 0.65` AND `cos >= 0.82`) plus relocation linking ONLY between unmatched departed and unmatched newly appeared observations (`cos >= 0.88`, compatible size) so two co-existing similar objects are never merged. Unsampled intervals always emit `gap_warnings`.
- **State Transition Verification (`evaluate_temporal_state_transition`):**
  - **`moved`:** Requires displacement above jitter floor (`max(35px, 0.35 × obj_scale)`), verified pixel occupancy change at the vacated origin (`L1 >= 15`), AND background-subtracted **RAFT Small consecutive single-frame optical flow** (`f -> f+1`, `max_object_flow_px >= 3.0 px/frame`), attributing the event to the active motion onset frame.
  - **`placed`:** Requires first appearance strictly after clip start, verified empty-origin pixel change (`L1 >= 18`) against the preceding frame, and optional grounded spatial anchor check (`on chair`). Already-present stationary objects produce zero placement events.
  - **`picked_up`:** Requires presence earlier in the clip followed by verified departure occupancy change (`L1 >= 18`) while the supporting surface remains visible.
  - **`carrying` vs `stationary_near_person`:** Reuses Gate D's RAFT central-mask object flow vs torso flow + track continuity (`tools/gate_d1_real_probes.py`). Co-motion alone is tagged strictly as `co_motion_only` — **never** upgraded to proof of physical carrying or ownership.
