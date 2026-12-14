"""Hierarchical Object-Feature Association, Non-Destructive Masking, Grounded Spatial & Temporal Reasoning.

Implements Gate D.1 core retrieval recovery mechanisms with strict evidence provenance:
1. Hierarchical parent-child & supporting-surface association (Section 2).
   - Containment alone NEVER establishes ownership or attachment; temporal co-motion,
     SAM silhouette containment, and contact geometry are explicitly evaluated and logged.
2. Six auditable view/masking strategies (Section 3):
   - tight, gate_d_destructive_mask, component_preserving_mask, soft_mask, feature_regions,
     and multi_observation corroboration.
3. Adaptive track-diverse staged verification & separated review mode (Sections 4 & 9).
4. Grounded geometric + segmentation spatial reasoning with perspective abstention (Section 5).
5. Grounded temporal + RAFT optical-flow reasoning distinguishing motion, placement, pick-up,
   carrying co-motion, stationary distractors, and track discontinuity (Section 6).
6. Multi-observation track corroboration preserving per-feature observation provenance (Section 7).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import cv2
import numpy as np

FURNITURE_ANCHOR_LABELS: frozenset[str] = frozenset({
    "chair", "bench", "couch", "sofa", "table", "desk", "bed", "stool", "seat",
})

# Independent portable categories that should not be merged as small top caps/handles onto another object
MAJOR_INDEPENDENT_LABELS: frozenset[str] = frozenset({
    "laptop", "backpack", "suitcase", "chair", "bench", "desk", "table", "person",
})


def box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_intersection(a: Sequence[float], b: Sequence[float]) -> float:
    x = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    y = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    return x * y


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = box_intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def box_union(boxes: Sequence[Sequence[float]], frame_w: int, frame_h: int) -> list[int]:
    x1 = max(0, int(round(min(float(b[0]) for b in boxes))))
    y1 = max(0, int(round(min(float(b[1]) for b in boxes))))
    x2 = min(frame_w, int(round(max(float(b[2]) for b in boxes))))
    y2 = min(frame_h, int(round(max(float(b[3]) for b in boxes))))
    return [x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)]


def is_scene_background_box(box: Sequence[float], label: str, frame_w: int, frame_h: int) -> bool:
    """Detect spurious whole-scene / full-desk background proposals that must never erase portable objects."""
    frame_area = max(1.0, float(frame_w * frame_h))
    frac = box_area(box) / frame_area
    if frac <= 0.35:
        return False
    # Touching >=3 frame borders at >35% area is always a wall/desk/full-frame proposal, not a portable item
    edges_touched = sum([
        float(box[0]) <= 12.0,
        float(box[1]) <= 12.0,
        float(box[2]) >= frame_w - 12.0,
        float(box[3]) >= frame_h - 12.0,
    ])
    if edges_touched >= 3:
        return True
    if frac > 0.50 and label.lower() not in FURNITURE_ANCHOR_LABELS:
        return True
    return False


def classify_box_relationship(
    parent_box: Sequence[float],
    other_box: Sequence[float],
    *,
    parent_label: str = "",
    other_label: str = "",
    parent_mask_full: np.ndarray | None = None,
    frame_w: int = 1280,
    frame_h: int = 720,
) -> dict[str, Any]:
    """Classify the geometric & segmentation relationship between ``parent_box`` and ``other_box``.

    Returns a structured record with ``relation`` in:
      - ``scene_background_box``: giant scene-scale proposal; ignore during masking
      - ``duplicate_fragment``: near-duplicate proposal of the same object (IoU >= 0.55)
      - ``supporting_container``: larger container/furniture box encompassing ``parent_box``
      - ``interior_component``: small candidate component strictly/substantially inside ``parent_box``
        and corroborated by ``parent_mask_full`` silhouette containment
      - ``attached_top_component``: small cap/handle directly contacting the upper rim of ``parent_box``
      - ``independent_neighbor``: separate abutting/partially overlapping object; MUST be masked out
      - ``disjoint``: non-overlapping, non-contacting separate object
    """
    p_area = max(1.0, box_area(parent_box))
    o_area = max(1.0, box_area(other_box))
    area_ratio = o_area / p_area
    inter = box_intersection(parent_box, other_box)
    cov_parent = inter / p_area
    cov_other = inter / o_area
    iou_val = box_iou(parent_box, other_box)
    other_lbl = other_label.lower().strip()
    parent_lbl = parent_label.lower().strip()

    base: dict[str, Any] = {
        "cov_parent": round(cov_parent, 4),
        "cov_other": round(cov_other, 4),
        "area_ratio": round(area_ratio, 4),
        "iou": round(iou_val, 4),
        "sam_silhouette_agreement": None,
        "temporal_corroborated": False,
        "ownership_claim": "unverified_hypothesis",
    }

    if is_scene_background_box(other_box, other_lbl, frame_w, frame_h):
        return {**base, "relation": "scene_background_box", "mask_action": "ignore"}

    if iou_val >= 0.55:
        return {**base, "relation": "duplicate_fragment", "mask_action": "ignore"}

    # Supporting furniture / larger containing proposal (e.g. chair behind backpack)
    if cov_parent >= 0.72 and area_ratio >= 1.25:
        return {
            **base,
            "relation": "supporting_container",
            "mask_action": "ignore_container",
            "ownership_claim": "spatial_support_candidate",
        }

    # Candidate interior component (sticker, logo, zipper/pocket panel, notebook label, cover graphic)
    # Furniture anchors (chair, table, desk) NEVER own portable objects sitting on them as surface components!
    if (
        cov_other >= 0.78
        and area_ratio <= 0.48
        and other_lbl not in FURNITURE_ANCHOR_LABELS
        and parent_lbl not in FURNITURE_ANCHOR_LABELS
    ):
        sam_agree: float | None = None
        if parent_mask_full is not None:
            ox1, oy1, ox2, oy2 = [int(round(v)) for v in other_box]
            ox1, oy1 = max(0, ox1), max(0, oy1)
            ox2, oy2 = min(parent_mask_full.shape[1], ox2), min(parent_mask_full.shape[0], oy2)
            patch = parent_mask_full[oy1:oy2, ox1:ox2]
            sam_agree = float(patch.mean()) if patch.size > 0 else 0.0
            base["sam_silhouette_agreement"] = round(sam_agree, 4)
        # Containment alone must NOT establish ownership; require verified SAM silhouette agreement!
        if sam_agree is not None and sam_agree >= 0.40:
            return {
                **base,
                "relation": "interior_component",
                "mask_action": "preserve_component",
                "ownership_claim": "candidate_surface_feature",
            }
        # Contained in box corner outside parent's SAM mask (or without mask verification) -> independent neighbor
        return {
            **base,
            "relation": "independent_neighbor",
            "mask_action": "exclude_neighbor",
            "ownership_claim": (
                "rejected_no_sam_mask" if sam_agree is None else "rejected_outside_parent_silhouette"
            ),
        }

    # Candidate attached top component (bottle -> cap, backpack -> top carry handle)
    px1, py1, px2, py2 = [float(v) for v in parent_box]
    ox1, oy1, ox2, oy2 = [float(v) for v in other_box]
    pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
    ow, oh = max(1.0, ox2 - ox1), max(1.0, oy2 - oy1)
    horiz_ov = max(0.0, min(px2, ox2) - max(px1, ox1))
    horiz_containment = horiz_ov / ow
    top_gap = py1 - oy2  # positive if gap above parent, <=0 if touching/overlapping top rim
    top_rim_overlap = oy2 - py1
    if (
        area_ratio <= 0.32
        and ow <= 0.85 * pw
        and oh <= 0.55 * ph
        and horiz_containment >= 0.72
        and oy1 < py1
        and -max(12.0, 0.14 * ph) <= top_gap <= max(6.0, 0.05 * ph)
        and top_rim_overlap <= 0.25 * ph
        and other_lbl not in MAJOR_INDEPENDENT_LABELS
        and parent_lbl not in FURNITURE_ANCHOR_LABELS
    ):
        return {
            **base,
            "relation": "attached_top_component",
            "mask_action": "attach_top_component",
            "horiz_containment": round(horiz_containment, 4),
            "top_gap_px": round(top_gap, 2),
            "ownership_claim": "candidate_attached_component",
        }

    if inter > 0.0:
        return {
            **base,
            "relation": "independent_neighbor",
            "mask_action": "exclude_neighbor",
            "ownership_claim": "independent_object",
        }

    return {**base, "relation": "disjoint", "mask_action": "none", "ownership_claim": "independent_object"}


def associate_frame_observations(
    frame_obs: Sequence[dict[str, Any]],
    sam_masks_full: dict[int, np.ndarray],
    frame_w: int,
    frame_h: int,
) -> dict[int, dict[str, Any]]:
    """Build hierarchical association graph for all observations in a single frame."""
    graph: dict[int, dict[str, Any]] = {}
    for o in frame_obs:
        oid = int(o["id"])
        is_bg = is_scene_background_box(o["box"], o.get("label", ""), frame_w, frame_h)
        rec: dict[str, Any] = {
            "obs_id": oid,
            "is_scene_background": is_bg,
            "interior_components": [],
            "attached_top_components": [],
            "supporting_containers": [],
            "independent_neighbors": [],
            "duplicate_fragments": [],
        }
        pmask = sam_masks_full.get(oid)
        for other in frame_obs:
            other_id = int(other["id"])
            if other_id == oid:
                continue
            rel = classify_box_relationship(
                o["box"],
                other["box"],
                parent_label=o.get("label", ""),
                other_label=other.get("label", ""),
                parent_mask_full=pmask,
                frame_w=frame_w,
                frame_h=frame_h,
            )
            entry = {"other_id": other_id, "other_box": list(other["box"]), "other_label": other.get("label", ""), **rel}
            rtype = rel["relation"]
            if rtype == "interior_component":
                rec["interior_components"].append(entry)
            elif rtype == "attached_top_component":
                rec["attached_top_components"].append(entry)
            elif rtype == "supporting_container":
                rec["supporting_containers"].append(entry)
            elif rtype == "independent_neighbor":
                rec["independent_neighbors"].append(entry)
            elif rtype == "duplicate_fragment":
                rec["duplicate_fragments"].append(entry)
        graph[oid] = rec
    return graph


def corroborate_temporal_components(
    all_obs: Sequence[dict[str, Any]],
    assoc_by_id: dict[int, dict[str, Any]],
    tracks: Sequence[dict[str, Any]],
) -> None:
    """Strengthen or downgrade parent-child associations using temporal co-motion across frames.

    If a parent moves or persists across frames and a matching child component maintains the
    same relative normalized offset ``(dx/w, dy/h)`` on the parent, upgrade ``temporal_corroborated``
    to True. If the parent moves away and a previously contained box remains fixed at the old
    scene coordinates, flag it as detached rather than an attached component.
    """
    obs_by_id = {int(o["id"]): o for o in all_obs}
    for tr in tracks:
        members = [obs_by_id[mid] for mid in tr["member_ids"] if mid in obs_by_id]
        if len(members) < 2:
            continue
        # Record normalized child offsets per member frame
        member_rel_children: list[tuple[dict[str, Any], list[tuple[dict[str, Any], float, float]]]] = []
        for m in members:
            px1, py1, px2, py2 = [float(v) for v in m["box"]]
            pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
            a = assoc_by_id.get(int(m["id"]))
            if not a:
                continue
            children = a["interior_components"] + a["attached_top_components"]
            rel_list = []
            for ch in children:
                cx = 0.5 * (ch["other_box"][0] + ch["other_box"][2])
                cy = 0.5 * (ch["other_box"][1] + ch["other_box"][3])
                rel_list.append((ch, (cx - px1) / pw, (cy - py1) / ph))
            member_rel_children.append((m, rel_list))

        for i, (m1, chs1) in enumerate(member_rel_children):
            p1x = 0.5 * (float(m1["box"][0]) + float(m1["box"][2]))
            p1y = 0.5 * (float(m1["box"][1]) + float(m1["box"][3]))
            for ch1, rx1, ry1 in chs1:
                c1x = 0.5 * (float(ch1["other_box"][0]) + float(ch1["other_box"][2]))
                c1y = 0.5 * (float(ch1["other_box"][1]) + float(ch1["other_box"][3]))
                corroborating_frames: list[int] = [int(m1["frame"])]
                detached_evidence = False
                for j, (m2, chs2) in enumerate(member_rel_children):
                    if i == j:
                        continue
                    if any(math.hypot(rx1 - rx2, ry1 - ry2) <= 0.14 for _, rx2, ry2 in chs2):
                        corroborating_frames.append(int(m2["frame"]))
                    else:
                        # Check if parent relocated (> 35 px) while an observation remains at the child's old absolute position
                        p2x = 0.5 * (float(m2["box"][0]) + float(m2["box"][2]))
                        p2y = 0.5 * (float(m2["box"][1]) + float(m2["box"][3]))
                        if math.hypot(p2x - p1x, p2y - p1y) > 35.0:
                            f2 = int(m2["frame"])
                            vid2 = m2.get("vid")
                            left_behind = any(
                                o.get("vid") == vid2
                                and int(o["frame"]) == f2
                                and int(o["id"]) != int(m2["id"])
                                and math.hypot(
                                    0.5 * (float(o["box"][0]) + float(o["box"][2])) - c1x,
                                    0.5 * (float(o["box"][1]) + float(o["box"][3])) - c1y,
                                ) <= 22.0
                                for o in all_obs
                            )
                            if left_behind:
                                detached_evidence = True
                if len(set(corroborating_frames)) >= 2:
                    ch1["temporal_corroborated"] = True
                    ch1["corroborated_frames"] = sorted(set(corroborating_frames))
                    ch1["ownership_claim"] = "temporally_corroborated_component"
                elif detached_evidence:
                    ch1["temporal_corroborated"] = False
                    ch1["temporal_detached"] = True
                    ch1["ownership_claim"] = "detached_coincidental_overlap"


def build_observation_views(
    rgb: np.ndarray,
    obs_box: Sequence[int],
    sam_mask_full: np.ndarray,
    assoc_record: dict[str, Any],
    other_masks_full: dict[int, np.ndarray] | None = None,
    *,
    all_other_boxes_for_baseline: Sequence[Sequence[int]] | None = None,
    disjoint_neighbor_boxes: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Generate auditable masking strategies for one observation without leaking neighboring objects.

    Produces:
      1. ``tight``: original tight crop (or extended tight crop when attached top component exists)
      2. ``gate_d_destructive_mask``: Gate D baseline mask subtracting ALL overlapping boxes
      3. ``component_preserving_mask``: SAM foreground mask preserving interior/attached components
         and subtracting ONLY ``independent_neighbor`` masks/boxes
      4. ``soft_mask``: component-preserving foreground at 100% + narrow boundary halo (+10% top,
         +4% sides/bottom) with attenuated soft background (excluding all independent neighbors!)
         to recover slightly clipped handles/caps without leaking adjacent objects
      5. ``extended_box``: union of ``obs_box`` + verified ``attached_top_components``
    """
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [max(0, int(round(v))) for v in obs_box]
    x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))

    # 1. Baseline Gate D destructive mask (preserved strictly for before/after comparison)
    dest_keep = sam_mask_full[y1:y2, x1:x2].copy().astype(bool)
    for ob in (all_other_boxes_for_baseline or []):
        l, t, r, b = [int(round(v)) for v in ob]
        if min(r, x2) > max(l, x1) and min(b, y2) > max(t, y1):
            dest_keep[max(t - y1, 0) : min(y2, b) - y1, max(l - x1, 0) : min(x2, r) - x1] = False
    dest_img = rgb[y1:y2, x1:x2].copy()
    dest_img[~dest_keep] = 128

    # 2. Compute extended box incorporating verified attached top components (e.g., bottle -> cap)
    attached = assoc_record.get("attached_top_components", [])
    if attached:
        ext_box = box_union([obs_box] + [a["other_box"] for a in attached], w, h)
    else:
        ext_box = [x1, y1, x2, y2]
    ex1, ey1, ex2, ey2 = ext_box

    # Compute soft-halo ROI FIRST so all mask bitwise ops run strictly inside the local ROI
    # (100% bit-exact identical to full-frame ops while eliminating ~300x memory copy overhead!).
    bw, bh = max(1, ex2 - ex1), max(1, ey2 - ey1)
    pad_top = max(4, min(28, int(round(0.11 * bh))))
    pad_side = max(2, min(14, int(round(0.04 * bw))))
    pad_bot = max(2, min(10, int(round(0.03 * bh))))
    sx1 = max(0, ex1 - pad_side)
    sy1 = max(0, ey1 - pad_top)
    sx2 = min(w, ex2 + pad_side)
    sy2 = min(h, ey2 + pad_bot)
    sh, sw = sy2 - sy1, sx2 - sx1

    # Start from parent SAM mask slice unioned with attached & interior component masks inside [sy1:sy2, sx1:sx2]
    comp_keep_roi = sam_mask_full[sy1:sy2, sx1:sx2].astype(bool, copy=True)
    for ch in attached:
        cid = int(ch["other_id"])
        cmask = (other_masks_full or {}).get(cid)
        if cmask is not None:
            comp_keep_roi |= cmask[sy1:sy2, sx1:sx2].astype(bool, copy=False)
        else:
            cx1, cy1, cx2, cy2 = [int(round(v)) for v in ch["other_box"]]
            rx1, ry1 = max(sx1, max(0, cx1)) - sx1, max(sy1, max(0, cy1)) - sy1
            rx2, ry2 = min(sx2, min(w, cx2)) - sx1, min(sy2, min(h, cy2)) - sy1
            if rx2 > rx1 and ry2 > ry1:
                comp_keep_roi[ry1:ry2, rx1:rx2] = True

    # Preserve interior components inside parent's region (even if SAM had a hole on a high-contrast sticker)
    for ch in assoc_record.get("interior_components", []):
        cx1, cy1, cx2, cy2 = [int(round(v)) for v in ch["other_box"]]
        rx1, ry1 = max(ex1, cx1) - sx1, max(ey1, cy1) - sy1
        rx2, ry2 = min(ex2, cx2) - sx1, min(ey2, cy2) - sy1
        if rx2 > rx1 and ry2 > ry1:
            comp_keep_roi[ry1:ry2, rx1:rx2] = True

    # Strictly subtract ONLY independent neighbors (and disjoint neighbors entering padded halo!)
    neighbor_excl_roi = np.zeros((sh, sw), dtype=bool)
    for nb in assoc_record.get("independent_neighbors", []):
        nid = int(nb["other_id"])
        nmask = (other_masks_full or {}).get(nid)
        nx1, ny1, nx2, ny2 = [int(round(v)) for v in nb["other_box"]]
        if nmask is not None and nmask[max(0, ny1) : min(h, ny2), max(0, nx1) : min(w, nx2)].any():
            neighbor_excl_roi |= nmask[sy1:sy2, sx1:sx2].astype(bool, copy=False)
        else:
            rx1, ry1 = max(sx1, max(0, nx1)) - sx1, max(sy1, max(0, ny1)) - sy1
            rx2, ry2 = min(sx2, min(w, nx2)) - sx1, min(sy2, min(h, ny2)) - sy1
            if rx2 > rx1 and ry2 > ry1:
                neighbor_excl_roi[ry1:ry2, rx1:rx2] = True
    for dbox in (disjoint_neighbor_boxes or []):
        dx1, dy1, dx2, dy2 = [int(round(v)) for v in dbox]
        rx1, ry1 = max(sx1, max(0, dx1)) - sx1, max(sy1, max(0, dy1)) - sy1
        rx2, ry2 = min(sx2, min(w, dx2)) - sx1, min(sy2, min(h, dy2)) - sy1
        if rx2 > rx1 and ry2 > ry1:
            neighbor_excl_roi[ry1:ry2, rx1:rx2] = True

    comp_keep_roi &= ~neighbor_excl_roi
    comp_keep = comp_keep_roi[ey1 - sy1 : ey2 - sy1, ex1 - sx1 : ex2 - sx1].copy()
    comp_img = rgb[ey1:ey2, ex1:ex2].copy()
    comp_img[~comp_keep] = 128

    # 3. Soft mask with narrow boundary recovery halo (+11% top for handles/caps, +4% sides/bottom)
    #    Strictly keeps independent neighbors excluded at neutral gray 128!
    soft_roi = rgb[sy1:sy2, sx1:sx2].astype(np.float32)
    fg_sub = comp_keep_roi.astype(np.float32)
    blurred = cv2.GaussianBlur(fg_sub, (5, 5), 1.2)
    alpha = np.maximum(fg_sub, np.clip(0.12 * blurred + 0.88, 0.88, 1.0))
    alpha[neighbor_excl_roi] = 0.0
    soft_arr = np.clip(soft_roi * alpha[..., None] + 128.0 * (1.0 - alpha[..., None]), 0, 255).astype(np.uint8)

    tight_raw = rgb[y1:y2, x1:x2].copy()
    tight_ext = rgb[ey1:ey2, ex1:ex2].copy()

    return {
        "tight_raw": tight_raw,
        "tight": tight_ext,
        "gate_d_destructive_mask": dest_img,
        "gate_d_destructive_fraction": round(float(dest_keep.mean()), 4),
        "component_preserving_mask": comp_img,
        "component_keep": comp_keep,
        "component_fraction": round(float(comp_keep.mean()), 4),
        "soft_mask": soft_arr,
        "extended_box": ext_box,
        "soft_box": [sx1, sy1, sx2, sy2],
        "has_attached_component": bool(attached),
        "has_interior_component": bool(assoc_record.get("interior_components")),
        "hashes": {
            "tight": hashlib.sha256(tight_ext.tobytes()).hexdigest(),
            "component_mask": hashlib.sha256(comp_img.tobytes()).hexdigest(),
            "soft_mask": hashlib.sha256(soft_arr.tobytes()).hexdigest(),
            "destructive_mask": hashlib.sha256(dest_img.tobytes()).hexdigest(),
        },
    }


def extract_component_preserving_attributes(
    comp_mask_rgb: np.ndarray,
    comp_keep: np.ndarray,
    *,
    obs_id: int,
    source_sha256: str,
    frame: int,
    extended_box: Sequence[int],
    mask_hash: str,
    ocr_comp_text: str | None = None,
    ocr_tight_text: str | None = None,
    child_ocr_records: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Extract deterministic visual attributes & provenance-bound OCR from component-preserving mask."""
    if comp_keep.shape[:2] != comp_mask_rgb.shape[:2]:
        raise ValueError("component mask shape mismatch")
    if np.any(comp_mask_rgb[~comp_keep] != 128):
        raise ValueError("component mask background integrity failure")

    hsv = cv2.cvtColor(comp_mask_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    keep = comp_keep.astype(bool)
    n = max(int(keep.sum()), 1)

    red = ((h_ch < 10) | (h_ch > 170)) & (s_ch > 90) & (v_ch > 75) & keep
    black = (v_ch < 85) & keep
    white = (s_ch < 60) & (v_ch > 185) & keep
    blue = (h_ch >= 93) & (h_ch <= 132) & (s_ch > 65) & keep
    green = (h_ch >= 38) & (h_ch <= 86) & (s_ch > 60) & (v_ch > 55) & keep
    yellow = (h_ch >= 16) & (h_ch < 37) & (s_ch > 80) & (v_ch > 85) & keep
    gray_silver = (s_ch < 45) & (v_ch >= 115) & (v_ch <= 210) & keep

    # Detect red circular patch (e.g., red circular sticker) on preserved mask
    red_round_patch = False
    for c in cv2.findContours(red.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        rx, ry, rw, rh = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        circ = 4.0 * math.pi * area / max(cv2.arcLength(c, True) ** 2, 1.0)
        if min(rw, rh) >= 8 and 0.003 < area / n < 0.25 and circ > 0.70 and 0.78 < rw / max(rh, 1) < 1.28:
            if rx > 0 and ry > 0 and rx + rw < keep.shape[1] and ry + rh < keep.shape[0]:
                red_round_patch = True

    # Detect green triangular/polygonal sticker (generalization!)
    green_patch = False
    for c in cv2.findContours(green.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        rx, ry, rw, rh = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if min(rw, rh) >= 8 and 0.003 < area / n < 0.25:
            if rx > 0 and ry > 0 and rx + rw < keep.shape[1] and ry + rh < keep.shape[0]:
                green_patch = True

    # Horizontal red zipper bar vs vertical white stripes (useful deterministic signals)
    red_horiz_bar = False
    for c in cv2.findContours(red.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        _, _, rw, rh = cv2.boundingRect(c)
        if rw >= 20 and rw / max(rh, 1) >= 3.0:
            red_horiz_bar = True

    h_img = comp_keep.shape[0]
    yellow_top_ratio = float(yellow[: max(1, h_img // 3)].sum()) / max(int(keep[: max(1, h_img // 3)].sum()), 1)
    # Lower-half white graphic density distinguishes illustrated covers from title-only covers!
    lower_keep = keep[h_img // 2 :]
    lower_white = white[h_img // 2 :]
    lower_white_ratio = float(lower_white.sum()) / max(int(lower_keep.sum()), 1)
    # Also check vertical white stripe count in upper half
    upper_white = white[: max(1, h_img // 2)]
    white_vertical_stripes = 0
    for c in cv2.findContours(upper_white.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        _, _, rw, rh = cv2.boundingRect(c)
        if rh >= max(15, h_img // 6) and rh / max(rw, 1) >= 2.0:
            white_vertical_stripes += 1

    # Dominant color (strictly inside preserved foreground)
    color_fracs = {
        "red": round(float(red.sum()) / n, 4),
        "blue": round(float(blue.sum()) / n, 4),
        "black": round(float(black.sum()) / n, 4),
        "white": round(float(white.sum()) / n, 4),
        "green": round(float(green.sum()) / n, 4),
        "yellow": round(float(yellow.sum()) / n, 4),
        "silver": round(float(gray_silver.sum()) / n, 4),
    }
    dominant_color = None
    best_c, best_v = max(color_fracs.items(), key=lambda kv: kv[1])
    if best_v >= 0.42:
        dominant_color = best_c

    # OCR corroboration across component-preserving mask, tight crop, and associated interior child crops
    ocr_sources: list[dict[str, Any]] = []
    comp_clean = (ocr_comp_text or "").strip()
    tight_clean = (ocr_tight_text or "").strip()
    corroborated_text: str | None = None
    if comp_clean and tight_clean and comp_clean.casefold() == tight_clean.casefold():
        corroborated_text = comp_clean.casefold()
        ocr_sources.append({"source": "parent_comp_and_tight_agreement", "obs_id": obs_id, "text": comp_clean})
    else:
        # Check if an interior child component crop corroborated the tight crop text!
        for crec in child_ocr_records:
            ct = (crec.get("text") or "").strip()
            if not ct:
                continue
            if (comp_clean and ct.casefold() in comp_clean.casefold()) or (tight_clean and ct.casefold() in tight_clean.casefold()):
                corroborated_text = ct.casefold()
                ocr_sources.append({
                    "source": "interior_child_corroborated",
                    "parent_obs_id": obs_id,
                    "child_obs_id": crec["child_id"],
                    "relation": crec.get("relation", "interior_component"),
                    "text": ct,
                })
                break

    return {
        "key": [source_sha256, frame, obs_id, list(extended_box), mask_hash],
        "dominant_color": dominant_color,
        "color_fractions": color_fracs,
        "red_round_patch": red_round_patch,
        "green_patch": green_patch,
        "red_horiz_bar": red_horiz_bar,
        "white_vertical_stripes": white_vertical_stripes,
        "yellow_top_ratio": round(yellow_top_ratio, 4),
        "lower_white_ratio": round(lower_white_ratio, 4),
        "ocr_comp": comp_clean,
        "ocr_tight": tight_clean,
        "corroborated_text": corroborated_text,
        "ocr_sources": ocr_sources,
    }


def evaluate_grounded_spatial_relation(
    subject_box: Sequence[float],
    anchor_box: Sequence[float],
    relation: str,
    *,
    frame_w: int = 1280,
    frame_h: int = 720,
    other_boxes: Sequence[Sequence[float]] = (),
) -> dict[str, Any]:
    """Evaluate grounded geometric spatial relation, distinguishing image-plane proximity from physical layout.

    Returns ``{"status": "verified" | "ambiguous_perspective" | "rejected", "score": float, "diagnostics": dict}``.
    """
    sx1, sy1, sx2, sy2 = [float(v) for v in subject_box]
    ax1, ay1, ax2, ay2 = [float(v) for v in anchor_box]
    sw, sh = max(1.0, sx2 - sx1), max(1.0, sy2 - sy1)
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    scx, scy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    iou_val = box_iou(subject_box, anchor_box)
    horiz_ov = max(0.0, min(sx2, ax2) - max(sx1, ax1))
    vert_ov = max(0.0, min(sy2, ay2) - max(sy1, ay1))
    horiz_gap = max(0.0, max(sx1 - ax2, ax1 - sx2))
    vert_gap = max(0.0, max(sy1 - ay2, ay1 - sy2))
    rel = relation.lower().strip()

    diag: dict[str, Any] = {
        "relation": rel,
        "iou": round(iou_val, 4),
        "horiz_gap_px": round(horiz_gap, 2),
        "vert_gap_px": round(vert_gap, 2),
        "horiz_overlap_ratio": round(horiz_ov / min(sw, aw), 4),
        "vert_overlap_ratio": round(vert_ov / min(sh, ah), 4),
        "baseline_diff_px": round(abs(sy2 - ay2), 2),
    }

    if rel == "on":
        # Subject resting ON anchor (e.g. backpack on chair):
        # 1. Anchor must be support-sized or sit underneath subject
        horiz_on = horiz_ov / sw
        diag["subject_horiz_inside_anchor"] = round(horiz_on, 4)
        # Subject bottom sits on/inside anchor body (not floating far above or below anchor floor)
        within_vertical_support = (sy2 >= ay1 - 0.12 * ah) and (sy2 <= ay2 + 0.08 * ah)
        # Either resting on top rim (gap <= 12% anchor height) or seated inside chair/bench projection
        seated_inside = (scx >= ax1 and scx <= ax2) and (sy1 >= ay1 - 0.25 * sh) and (sy2 <= ay2)
        top_contact = (ay1 - sy2) <= max(14.0, 0.12 * ah) and sy2 <= ay1 + 0.35 * ah
        diag["seated_inside"] = seated_inside
        diag["top_contact"] = top_contact

        if horiz_on >= 0.55 and within_vertical_support and (seated_inside or top_contact):
            # Guard against extreme scale distortion (tiny background spec in front of huge foreground object)
            if box_area(subject_box) < 0.015 * box_area(anchor_box):
                return {"status": "ambiguous_perspective", "score": 0.0, "diagnostics": {**diag, "reason": "scale_too_small_for_support"}}
            score = min(1.0, 0.55 * horiz_on + 0.45 * (1.0 if (seated_inside or top_contact) else 0.0))
            return {"status": "verified", "score": round(score, 4), "diagnostics": diag}
        if horiz_on >= 0.25 and vert_gap <= 0.25 * max(sh, ah):
            return {"status": "ambiguous_perspective", "score": 0.0, "diagnostics": {**diag, "reason": "partial_edge_grazing_not_established_support"}}
        return {"status": "rejected", "score": 0.0, "diagnostics": diag}

    if rel in {"beside", "next_to", "near"}:
        # Must be distinct side-by-side objects (not nested inside one another!)
        if iou_val >= 0.30 or (horiz_ov / min(sw, aw) >= 0.70 and vert_ov / min(sh, ah) >= 0.70):
            return {"status": "rejected", "score": 0.0, "diagnostics": {**diag, "reason": "nested_not_beside"}}

        scale_ref = max(sw, aw, 1.0)
        max_gap = (0.75 if rel in {"beside", "next_to"} else 1.25) * scale_ref
        if horiz_gap > max_gap:
            return {"status": "rejected", "score": 0.0, "diagnostics": {**diag, "reason": f"horiz_gap_exceeds_limit({horiz_gap:.1f}>{max_gap:.1f})"}}

        # Co-planar resting-plane check: objects on same desk/floor share vertical baseline or strong vertical band overlap
        # Objects at drastically different image heights (e.g., high wall shelf vs low foreground desk) are perspective-ambiguous!
        baseline_tol = 0.42 * max(sh, ah)
        vert_ov_ratio = vert_ov / min(sh, ah)
        scale_ratio = max(sh, sw) / max(ah, aw)
        diag["scale_ratio"] = round(scale_ratio, 3)

        if abs(sy2 - ay2) > baseline_tol and vert_ov_ratio < 0.35:
            return {
                "status": "ambiguous_perspective",
                "score": 0.0,
                "diagnostics": {**diag, "reason": "vertical_plane_mismatch_image_proximity_only"},
            }
        if scale_ratio < 0.12 or scale_ratio > 8.5:
            return {
                "status": "ambiguous_perspective",
                "score": 0.0,
                "diagnostics": {**diag, "reason": "depth_scale_mismatch_ambiguous"},
            }

        # Check whether another independent object sits strictly between subject and anchor on the same band
        band_x1, band_x2 = min(sx2, ax2), max(sx1, ax1)
        band_y1, band_y2 = min(sy1, ay1), max(sy2, ay2)
        if band_x2 > band_x1 + 12:
            for ob in other_boxes:
                if box_iou(ob, subject_box) >= 0.45 or box_iou(ob, anchor_box) >= 0.45:
                    continue
                if is_scene_background_box(ob, "", frame_w, frame_h):
                    continue
                ocx = 0.5 * (float(ob[0]) + float(ob[2]))
                ocy = 0.5 * (float(ob[1]) + float(ob[3]))
                if band_x1 < ocx < band_x2 and band_y1 < ocy < band_y2 and box_area(ob) >= 0.25 * min(box_area(subject_box), box_area(anchor_box)):
                    return {
                        "status": "rejected",
                        "score": 0.0,
                        "diagnostics": {**diag, "reason": "intervening_object_between_pair"},
                    }

        gap_score = max(0.0, 1.0 - horiz_gap / max(max_gap, 1.0))
        plane_score = max(vert_ov_ratio, max(0.0, 1.0 - abs(sy2 - ay2) / max(baseline_tol, 1.0)))
        score = 0.55 * gap_score + 0.45 * min(1.0, plane_score)
        return {"status": "verified", "score": round(score, 4), "diagnostics": diag}

    if rel == "underneath":
        horiz_on = horiz_ov / min(sw, aw)
        if horiz_on >= 0.40 and sy1 >= ay1 and scy > acy and vert_gap <= 0.25 * max(sh, ah):
            return {"status": "verified", "score": round(0.6 * horiz_on + 0.4, 4), "diagnostics": diag}
        return {"status": "rejected", "score": 0.0, "diagnostics": diag}

    return {"status": "ambiguous_perspective", "score": 0.0, "diagnostics": {**diag, "reason": "unsupported_relation"}}


def build_multi_observation_tracks(
    obs_rows: Sequence[dict[str, Any]],
    embeddings: np.ndarray,
    *,
    iou_threshold: float = 0.65,
    appearance_cos_threshold: float = 0.82,
    sample_interval_frames: int = 16,
) -> list[dict[str, Any]]:
    """Link high-confidence same-object observations within each video without crossing objects.

    Uses mutual nearest-neighbor IoU + visual embedding consistency across adjacent frames,
    and secondary appearance-matched displacement linking ONLY when the old location becomes
    unoccupied and the new location has no prior occupant (to track relocated objects like
    a moved bottle without ever merging two co-existing similar objects!).
    """
    by_vid: dict[str, list[dict[str, Any]]] = {}
    for o in obs_rows:
        if o.get("is_scene_background"):
            continue
        by_vid.setdefault(o["vid"], []).append(o)

    tracks: list[dict[str, Any]] = []
    next_tid = 1

    for vid, vobs in sorted(by_vid.items()):
        frames = sorted({int(o["frame"]) for o in vobs})
        frame_map = {f: [o for o in vobs if int(o["frame"]) == f] for f in frames}
        obs_to_track: dict[int, dict[str, Any]] = {}

        for fi, f in enumerate(frames):
            cur = frame_map[f]
            if fi == 0:
                for o in cur:
                    tr = {
                        "track_id": f"{vid}::tr{next_tid:03d}",
                        "video_id": vid,
                        "source_sha256": o["source"],
                        "member_ids": [int(o["id"])],
                        "frames": [f],
                        "timestamps": [float(o["t"])],
                        "boxes": [list(o["extended_box"])],
                        "link_modes": ["initial"],
                        "gap_warnings": [],
                    }
                    next_tid += 1
                    tracks.append(tr)
                    obs_to_track[int(o["id"])] = tr
                continue

            prev_f = frames[fi - 1]
            prev_obs = frame_map[prev_f]
            used_prev: set[int] = set()
            used_cur: set[int] = set()

            # Pass 1: Mutual nearest-neighbor stationary/near-stationary overlap + appearance consistency
            for o in cur:
                oid = int(o["id"])
                best_p = None
                best_iou = 0.0
                for p in prev_obs:
                    pid = int(p["id"])
                    if pid in used_prev:
                        continue
                    ov = box_iou(o["extended_box"], p["extended_box"])
                    cos = float(np.dot(embeddings[oid], embeddings[pid]))
                    if ov >= iou_threshold and cos >= appearance_cos_threshold and ov > best_iou:
                        best_iou = ov
                        best_p = p
                if best_p is not None:
                    # Verify mutual uniqueness (no second current box overlaps best_p >= iou_threshold)
                    pid = int(best_p["id"])
                    competing = [
                        c for c in cur
                        if int(c["id"]) != oid and box_iou(c["extended_box"], best_p["extended_box"]) >= iou_threshold
                    ]
                    if not competing:
                        tr = obs_to_track[pid]
                        tr["member_ids"].append(oid)
                        tr["frames"].append(f)
                        tr["timestamps"].append(float(o["t"]))
                        tr["boxes"].append(list(o["extended_box"]))
                        tr["link_modes"].append(f"iou_mutual({best_iou:.2f})")
                        if f - prev_f > sample_interval_frames:
                            tr["gap_warnings"].append(f"unobserved_gap_frames({prev_f}->{f})")
                        obs_to_track[oid] = tr
                        used_prev.add(pid)
                        used_cur.add(oid)

            # Pass 2: Unmatched departed track -> unmatched newly appeared object with high visual + size match.
            # Supports both immediate transitions (fi - 1) and brief 1-sample carry/occlusion gaps (fi - 2),
            # while NEVER merging two simultaneously co-existing objects and always emitting an explicit gap warning!
            active_tracks_this_frame = {obs_to_track[uid]["track_id"] for uid in used_cur}
            departed_candidates: list[tuple[dict[str, Any], dict[str, Any], int]] = []
            # Map obs_id -> obs dict for quick lookup of last member of recently departed tracks
            obs_lookup_v = {int(x["id"]): x for x in vobs}
            frame_to_fi = {fr_val: idx_f for idx_f, fr_val in enumerate(frames)}
            for tr_prev in tracks:
                if tr_prev["video_id"] != vid or tr_prev["track_id"] in active_tracks_this_frame:
                    continue
                last_f_tr = int(tr_prev["frames"][-1])
                last_fi = frame_to_fi.get(last_f_tr, -999)
                if not (1 <= (fi - last_fi) <= 2):
                    continue
                last_oid = int(tr_prev["member_ids"][-1])
                if last_oid in used_prev:
                    continue
                last_obs = obs_lookup_v.get(last_oid)
                if last_obs is None:
                    continue
                # Anti-false-merge guard: old position must not still be occupied at current frame f
                if any(box_iou(c["extended_box"], tr_prev["boxes"][-1]) >= 0.45 for c in cur):
                    continue
                departed_candidates.append((tr_prev, last_obs, fi - last_fi))

            unmatched_cur = [o for o in cur if int(o["id"]) not in used_cur]
            for o in unmatched_cur:
                oid = int(o["id"])
                ow, oh = o["extended_box"][2] - o["extended_box"][0], o["extended_box"][3] - o["extended_box"][1]
                best_match: tuple[dict[str, Any], dict[str, Any], int] | None = None
                best_cos = 0.0
                for tr_prev, p, gap_steps in departed_candidates:
                    pid = int(p["id"])
                    if pid in used_prev or tr_prev["track_id"] in active_tracks_this_frame:
                        continue
                    pw, ph = p["extended_box"][2] - p["extended_box"][0], p["extended_box"][3] - p["extended_box"][1]
                    if not (0.72 <= (ow / max(pw, 1)) <= 1.38 and 0.72 <= (oh / max(ph, 1)) <= 1.38):
                        continue
                    cos = float(np.dot(embeddings[oid], embeddings[pid]))
                    if cos >= 0.88 and cos > best_cos:
                        best_cos = cos
                        best_match = (tr_prev, p, gap_steps)
                if best_match is not None:
                    tr, best_p, gap_steps = best_match
                    pid = int(best_p["id"])
                    prev_last_f = int(tr["frames"][-1])
                    tr["member_ids"].append(oid)
                    tr["frames"].append(f)
                    tr["timestamps"].append(float(o["t"]))
                    tr["boxes"].append(list(o["extended_box"]))
                    tr["link_modes"].append(f"appearance_relocated(cos={best_cos:.3f},gap={gap_steps})")
                    gap_tag = "displacement_across_sample_gap" if gap_steps == 1 else "displacement_across_occlusion_gap"
                    tr["gap_warnings"].append(f"{gap_tag}({prev_last_f}->{f})")
                    obs_to_track[oid] = tr
                    active_tracks_this_frame.add(tr["track_id"])
                    used_prev.add(pid)
                    used_cur.add(oid)

            # Remaining unmatched current observations start new tracks (e.g. newly placed backpack!)
            for o in cur:
                oid = int(o["id"])
                if oid in used_cur:
                    continue
                tr = {
                    "track_id": f"{vid}::tr{next_tid:03d}",
                    "video_id": vid,
                    "source_sha256": o["source"],
                    "member_ids": [oid],
                    "frames": [f],
                    "timestamps": [float(o["t"])],
                    "boxes": [list(o["extended_box"])],
                    "link_modes": ["appeared_mid_clip"],
                    "gap_warnings": [],
                }
                next_tid += 1
                tracks.append(tr)
                obs_to_track[oid] = tr

    # Compute summary displacement stats per track
    for tr in tracks:
        boxes = tr["boxes"]
        centers = [(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])) for b in boxes]
        step_disps = [math.hypot(centers[i][0] - centers[i - 1][0], centers[i][1] - centers[i - 1][1]) for i in range(1, len(centers))]
        net_disp = math.hypot(centers[-1][0] - centers[0][0], centers[-1][1] - centers[0][1]) if len(centers) >= 2 else 0.0
        tr["net_displacement_px"] = round(net_disp, 2)
        tr["max_step_displacement_px"] = round(max(step_disps, default=0.0), 2)
        tr["step_displacements_px"] = [round(d, 2) for d in step_disps]
    return tracks


def evaluate_temporal_state_transition(
    track: dict[str, Any],
    *,
    video_frames_rgb: dict[int, np.ndarray],
    all_video_frames_sorted: Sequence[int],
    raft_flow_fn: Any | None = None,
    fps: float = 4.0,
) -> list[dict[str, Any]]:
    """Detect grounded temporal events (moved, placed, picked_up) on one track using pixels + RAFT flow.

    Never fabricates events on stationary objects or unobserved gaps; explicitly separates
    detector jitter (< 20 px) from true object motion.
    """
    events: list[dict[str, Any]] = []
    members = track["member_ids"]
    frames = track["frames"]
    timestamps = track["timestamps"]
    boxes = track["boxes"]

    # 1. Placement / appearance transition: first observed strictly after clip start, AND prior frame
    #    shows the exact region was visibly different/unoccupied!
    first_f = frames[0]
    if first_f > all_video_frames_sorted[0]:
        prev_candidates = [fr for fr in all_video_frames_sorted if fr < first_f]
        if prev_candidates:
            prev_f = prev_candidates[-1]
            im_prev = video_frames_rgb.get(prev_f)
            im_curr = video_frames_rgb.get(first_f)
            appearance_diff = 0.0
            if im_prev is not None and im_curr is not None:
                x1, y1, x2, y2 = [int(round(v)) for v in boxes[0]]
                p_prev = im_prev[y1:y2, x1:x2].astype(np.float32)
                p_curr = im_curr[y1:y2, x1:x2].astype(np.float32)
                if p_prev.size > 0 and p_prev.shape == p_curr.shape:
                    appearance_diff = float(np.mean(np.abs(p_curr - p_prev)))
            if appearance_diff >= 18.0:
                persists = len(frames) >= 2 and track["max_step_displacement_px"] < 25.0
                events.append({
                    "event": "placed",
                    "obs_id": members[0],
                    "frame": first_f,
                    "timestamp_s": timestamps[0],
                    "window_start_s": prev_f / fps,
                    "window_end_s": timestamps[0] + 0.5,
                    "appearance_diff_l1": round(appearance_diff, 2),
                    "persists_stationary": persists,
                    "confidence_basis": "pixel_occupancy_transition_verified",
                })

    # 2. Movement transition: track displaced above jitter floor AND verified by resting-region change + RAFT flow
    for i in range(1, len(frames)):
        prev_b, curr_b = boxes[i - 1], boxes[i]
        pc = (0.5 * (prev_b[0] + prev_b[2]), 0.5 * (prev_b[1] + prev_b[3]))
        cc = (0.5 * (curr_b[0] + curr_b[2]), 0.5 * (curr_b[1] + curr_b[3]))
        disp = math.hypot(cc[0] - pc[0], cc[1] - pc[1])
        obj_scale = max(prev_b[2] - prev_b[0], prev_b[3] - prev_b[1], 1.0)
        if disp < max(35.0, 0.35 * obj_scale):
            continue

        # Verify old position actually emptied (anti-false-merge check!)
        im_prev = video_frames_rgb.get(frames[i - 1])
        im_curr = video_frames_rgb.get(frames[i])
        old_pos_diff = 0.0
        if im_prev is not None and im_curr is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in prev_b]
            old_pos_diff = float(np.mean(np.abs(im_curr[y1:y2, x1:x2].astype(np.float32) - im_prev[y1:y2, x1:x2].astype(np.float32))))

        raft_mag = None
        active_start_frame = frames[i - 1]
        if raft_flow_fn is not None:
            raft_info = raft_flow_fn(track["video_id"], frames[i - 1], frames[i], prev_b)
            raft_mag = raft_info.get("max_object_flow_px")
            if raft_info.get("motion_start_frame") is not None:
                active_start_frame = int(raft_info["motion_start_frame"])

        flow_ok = (raft_mag is None) or (raft_mag >= 3.0)
        if old_pos_diff >= 15.0 and flow_ok:
            # Attribute the movement event to the observation closest to active motion onset
            chosen_idx = i - 1 if abs(frames[i - 1] - active_start_frame) <= abs(frames[i] - active_start_frame) else i
            events.append({
                "event": "moved",
                "obs_id": members[chosen_idx],
                "frame": frames[chosen_idx],
                "timestamp_s": timestamps[chosen_idx],
                "window_start_s": timestamps[i - 1],
                "window_end_s": timestamps[i],
                "displacement_px": round(disp, 2),
                "old_position_diff_l1": round(old_pos_diff, 2),
                "raft_max_flow_px": round(raft_mag, 3) if raft_mag is not None else None,
                "motion_start_frame": active_start_frame,
                "confidence_basis": "displacement_plus_raft_optical_flow" if raft_mag is not None else "displacement_plus_occupancy_change",
            })

    # 3. Picked-up / departed transition: present & stationary earlier, then visibly gone at later frame
    last_f = frames[-1]
    if last_f < all_video_frames_sorted[-1]:
        next_candidates = [fr for fr in all_video_frames_sorted if fr > last_f]
        if next_candidates:
            next_f = next_candidates[0]
            im_last = video_frames_rgb.get(last_f)
            im_next = video_frames_rgb.get(next_f)
            dep_diff = 0.0
            if im_last is not None and im_next is not None:
                x1, y1, x2, y2 = [int(round(v)) for v in boxes[-1]]
                dep_diff = float(np.mean(np.abs(im_next[y1:y2, x1:x2].astype(np.float32) - im_last[y1:y2, x1:x2].astype(np.float32))))
            if dep_diff >= 18.0:
                events.append({
                    "event": "picked_up",
                    "obs_id": members[-1],
                    "frame": last_f,
                    "timestamp_s": timestamps[-1],
                    "window_start_s": timestamps[-1],
                    "window_end_s": next_f / fps,
                    "departure_diff_l1": round(dep_diff, 2),
                    "confidence_basis": "departure_occupancy_transition_verified",
                })

    return events


def select_adaptive_diverse_shortlist(
    ranked_obs_ids: Sequence[int],
    obs_to_track_id: dict[int, str],
    eligible_set: set[int],
    *,
    stage1_budget: int = 4,
    max_budget: int = 12,
    stage1_confirmed: bool = False,
) -> list[int]:
    """Select track-diverse eligible candidates in two bounded stages (Section 4).

    Guarantees that up to ``stage1_budget`` DISTINCT physical tracks are evaluated first
    (preventing 3 frames of the same distractor object from exhausting a 4-slot budget).
    Only escalates up to ``max_budget`` distinct tracks when Stage 1 finds zero confirmations.
    """
    limit = stage1_budget if stage1_confirmed else max_budget
    chosen: list[int] = []
    seen_tracks: set[str] = set()
    # First pass: 1 top-ranked representative per distinct track
    for oid in ranked_obs_ids:
        if oid not in eligible_set:
            continue
        tid = obs_to_track_id.get(oid, f"singleton::{oid}")
        if tid in seen_tracks:
            continue
        seen_tracks.add(tid)
        chosen.append(oid)
        if len(chosen) >= limit:
            break
    return chosen


def is_observation_eligible(
    quality: dict[str, Any],
    *,
    sam_score: float,
    component_fraction: float,
    has_attached_component: bool,
    requires_fine_detail: bool,
    requires_ocr: bool,
    primary_colors: Sequence[str],
    markings: Sequence[str],
) -> tuple[bool, str]:
    """General physics- and visibility-based pre-VLM eligibility check (Gate D.2).

    Enforces:
      - Category resolution + SAM confidence >= 0.50 + component mask retention >= 0.50.
      - Explicit ``can_resolve_color`` gate whenever the query requests primary color(s),
        preventing severely underexposed/low-illumination crops from bypassing into confirmed matches.
      - Explicit ``can_resolve_small_marking`` gate for fine markings/OCR, while allowing
        color-only attributes on color-resolvable crops or attached component unions.
    """
    if not quality.get("can_resolve_category", False):
        return False, "insufficient_category_visibility"
    if float(sam_score) < 0.50 or float(component_fraction) < 0.50:
        return False, f"insufficient_mask_retention(sam={sam_score:.2f},frac={component_fraction:.2f})"
    if primary_colors and not quality.get("can_resolve_color", True):
        return False, "insufficient_color_visibility"
    if requires_fine_detail and not quality.get("can_resolve_small_marking", False):
        color_only_attr = (
            bool(quality.get("can_resolve_color", False))
            and bool(primary_colors)
            and (not requires_ocr)
            and (not markings)
        )
        if not (has_attached_component or color_only_attr):
            return False, "insufficient_marking_resolution"
    return True, "eligible"


def evaluate_dual_view_confirmation(
    *,
    vlm_comp_mask: float,
    vlm_soft_mask: float,
    vlm_tight: float | None,
    can_resolve_category: bool,
    component_fraction: float,
) -> tuple[bool, str]:
    """General dual-view confirmation policy with boundary-halo contradiction guard (Gate D.2).

    - Case A (Agreeing masked views): ``comp_mask > 0.50`` AND ``soft_mask > 0.50`` -> Confirmed.
    - Case B (Boundary-halo contradiction guard): When ``comp_mask > 0.50`` but the narrow
      non-neighbor boundary halo contradicts it (``soft_mask <= 0.50``, e.g., revealing a clipped
      backpack handle on a dark rectangular crop), require strong interior agreement
      (``comp_mask >= 0.85`` AND ``tight >= 0.70``); borderline scores are routed to Review Mode.
    - Case C (Clipped protrusion recovery): ``soft_mask >= 0.90`` on a quality-eligible crop
      with ``component_fraction >= 0.50`` -> Confirmed.
    """
    sc_c = float(vlm_comp_mask)
    sc_s = float(vlm_soft_mask)
    if sc_c > 0.50 and sc_s > 0.50:
        return True, "comp_mask_and_soft_above_0.5"
    if sc_c > 0.50:
        if vlm_tight is None:
            return False, f"boundary_halo_contradiction_missing_tight(comp={sc_c:.4f},soft={sc_s:.4f})"
        sc_t = float(vlm_tight)
        if sc_c >= 0.85 and sc_t >= 0.70:
            return True, "strong_interior_comp_ge_0.85_and_tight_ge_0.70"
        return False, f"boundary_halo_contradiction(comp={sc_c:.4f},tight={sc_t:.4f},soft={sc_s:.4f})"
    if sc_s >= 0.90 and bool(can_resolve_category) and float(component_fraction) >= 0.50:
        return True, "soft_halo_protrusion_recovery_ge_0.90"
    return False, f"vlm_below_threshold(comp={sc_c:.4f},soft={sc_s:.4f})"


def classify_product_outcome(
    *,
    confirmed_candidates: Sequence[dict[str, Any]],
    review_candidates: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Separate confirmed matches, possible review-mode matches, and insufficient evidence (Section 9)."""
    if confirmed_candidates:
        status = "confirmed_match"
    elif review_candidates:
        status = "possible_match_review_only"
    else:
        status = "insufficient_evidence"
    return {
        "product_outcome": status,
        "confirmed_count": len(confirmed_candidates),
        "confirmed_results": list(confirmed_candidates),
        "review_mode_count": len(review_candidates),
        "review_mode_candidates": list(review_candidates),
        "review_mode_notice": (
            "Review-mode candidates did not pass strict confirmation and are shown separately "
            "for manual investigator inspection only."
        ),
    }
