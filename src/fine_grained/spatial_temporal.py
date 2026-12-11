"""Grounded geometric spatial relation evaluator and observable temporal/movement tracker."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from src.eval_lab.metrics import bbox_iou


def evaluate_spatial_relation(
    subj_xyxy: Sequence[float],
    anchor_xyxy: Sequence[float],
    relation: str,
    frame_width: int = 1280,
    frame_height: int = 720,
) -> tuple[bool, float, dict[str, float]]:
    """Evaluate a spatial relationship purely from grounded bounding-box geometry.

    Returns (satisfied, score_0_to_1, geometric_diagnostics).
    """
    sx1, sy1, sx2, sy2 = [float(v) for v in subj_xyxy]
    ax1, ay1, ax2, ay2 = [float(v) for v in anchor_xyxy]
    sw, sh = max(1.0, sx2 - sx1), max(1.0, sy2 - sy1)
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    scx, scy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)

    # Edge-to-edge horizontal and vertical gaps (0 if overlapping)
    dx_gap = max(0.0, max(sx1 - ax2, ax1 - sx2))
    dy_gap = max(0.0, max(sy1 - ay2, ay1 - sy2))
    euclid_gap = math.hypot(dx_gap, dy_gap)
    scale = max(sw, sh, aw, ah, 1.0)
    norm_gap = euclid_gap / scale
    iou = bbox_iou(subj_xyxy, anchor_xyxy)

    # Subject containment inside anchor box
    ix1, iy1 = max(sx1, ax1), max(sy1, ay1)
    ix2, iy2 = min(sx2, ax2), min(sy2, ay2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    subj_in_anchor = inter / max(1.0, sw * sh)

    # Horizontal & vertical overlap ratios
    x_ov = max(0.0, min(sx2, ax2) - max(sx1, ax1)) / max(1.0, min(sw, aw))
    y_ov = max(0.0, min(sy2, ay2) - max(sy1, ay1)) / max(1.0, min(sh, ah))

    diag = {
        "dx_gap_px": round(dx_gap, 1),
        "dy_gap_px": round(dy_gap, 1),
        "norm_gap": round(norm_gap, 3),
        "iou": round(iou, 3),
        "subj_in_anchor": round(subj_in_anchor, 3),
        "x_overlap": round(x_ov, 3),
        "y_overlap": round(y_ov, 3),
    }

    rel = relation.lower().strip()
    if rel in {"beside", "next_to"}:
        # Side-by-side: small horizontal gap, reasonable vertical alignment, not stacked/contained
        horiz_ok = dx_gap <= max(140.0, 0.95 * scale)
        vert_ok = y_ov >= 0.15 or abs(scy - acy) <= max(sh, ah) * 0.75
        not_contained = subj_in_anchor < 0.70
        if horiz_ok and vert_ok and not_contained:
            score = max(0.45, 1.0 - min(0.55, dx_gap / max(150.0, 1.1 * scale)))
            return True, round(score, 4), diag
        return False, round(max(0.0, 0.3 * (1.0 - min(1.0, norm_gap))), 4), diag

    if rel == "on":
        # Object resting on a chair/table/bench: either contained inside anchor's seat/upper footprint
        # or sitting directly atop anchor's top edge with horizontal overlap.
        resting_in_upper = subj_in_anchor >= 0.35 and scy <= ay1 + ah * 0.78
        atop_edge = x_ov >= 0.30 and (sy2 >= ay1 - 0.25 * sh) and (sy2 <= ay1 + 0.55 * ah) and (scy < acy + 0.15 * ah)
        if resting_in_upper or atop_edge:
            score = 0.85 if resting_in_upper else 0.78
            return True, round(score, 4), diag
        return False, 0.0, diag

    if rel == "underneath":
        below = x_ov >= 0.25 and sy1 >= ay2 - 0.35 * ah and dy_gap <= max(80.0, 0.6 * scale)
        if below:
            return True, round(max(0.55, 0.88 - 0.3 * norm_gap), 4), diag
        return False, 0.0, diag

    if rel == "inside":
        if subj_in_anchor >= 0.60:
            return True, round(min(1.0, subj_in_anchor), 4), diag
        return False, round(subj_in_anchor * 0.4, 4), diag

    # Default "near"
    if norm_gap <= 1.25:
        return True, round(max(0.4, 1.0 - 0.5 * norm_gap), 4), diag
    return False, 0.0, diag


def paired_motion_samples(rows):
    """Return observation IDs with aligned image displacement in adjacent samples.

    Compare the same two recording-local tracks at both endpoints. Reject ambiguous
    frame assignments, missing samples, stationary endpoints and opposite movement.
    This supports a motion cue only, never ownership or identity.
    """
    from collections import defaultdict
    frames = defaultdict(lambda: defaultdict(list))
    for row in rows:
        frames[row["video_id"]][row["frame_idx"]].append(row)
    supported = set()
    for by_frame in frames.values():
        last = {}
        for frame in sorted(by_frame):
            current = {}
            for row in by_frame[frame]:
                key = (row["category"].lower(), row["track_id"])
                current[key] = None if key in current else row
            shared = [k for k, v in current.items() if v and last.get(k)]
            def delta(k):
                a, b = last[k]["bbox_xyxy"], current[k]["bbox_xyxy"]
                return tuple((b[i]+b[i+2]-a[i]-a[i+2])/2 for i in (0,1))
            for obj in shared:
                if obj[0] == "person" or not 0 < current[obj]["timestamp_s"]-last[obj]["timestamp_s"] <= 2.5:
                    continue
                dx, dy = delta(obj)
                if math.hypot(dx, dy) < 20:
                    continue
                for person in shared:
                    if person[0] != "person":
                        continue
                    px, py = delta(person)
                    if (dx*px + dy*py <= 0 or math.hypot(px-dx,py-dy) > 0.5*math.hypot(dx,dy)):
                        continue
                    if all(bbox_iou(group[obj]["bbox_xyxy"],group[person]["bbox_xyxy"]) > 0
                           for group in (last, current)):
                        supported.update(group[obj]["observation_id"] for group in (last,current))
                        break
            last = current
    return supported


def evaluate_carrying_co_motion(
    obs_bbox_xyxy: Sequence[float],
    track_history: dict[str, Any] | None,
    frame_person_boxes: Sequence[Sequence[float]] = (),
    *,
    paired_motion: bool = False,
    stationary_min_obs: int = 3,
    stationary_min_span_s: float = 4.0,
    stationary_max_disp_px: float = 15.0,
) -> tuple[str, float, list[str], list[str]]:
    """Validate active carrying/transport queries against observable track trajectory & person proximity.

    Grounds dynamic carrying verbs in physical motion rather than single-frame VLM proximity:
    - If an object track is demonstrably stationary across multiple seconds (>=3 observations,
      >=4.0 s span, <15 px net displacement), active carrying is physically contradicted.
    - Require aligned displacement of the object and person at both sample endpoints.
    - For brief tracks (<3 observations or <4.0 s, e.g. rapid walk-through), motion cannot be
      disproved and the verdict stays neutral ('unobservable_brief_track') to preserve recall.
    """
    ox1, oy1, ox2, oy2 = [float(v) for v in obs_bbox_xyxy]
    obj_scale = max(ox2 - ox1, oy2 - oy1, 1.0)
    near_person = False
    for pbox in frame_person_boxes:
        px1, py1, px2, py2 = [float(v) for v in pbox]
        dx = max(0.0, max(ox1 - px2, px1 - ox2))
        dy = max(0.0, max(oy1 - py2, py1 - oy2))
        if bbox_iou(obs_bbox_xyxy, pbox) > 0.0 or math.hypot(dx, dy) <= max(80.0, 0.85 * obj_scale):
            near_person = True
            break

    if not track_history:
        return ("unobservable_no_track", 0.5, ["person_adjacent"] if near_person else [], [])

    obs_count = int(track_history.get("observation_count", 1))
    first_s = float(track_history.get("first_seen_s", 0.0))
    last_s = float(track_history.get("last_seen_s", first_s))
    span_s = max(0.0, last_s - first_s)
    net_disp = float(track_history.get("net_displacement_px", 0.0))
    status = str(track_history.get("status", "")).lower()

    if obs_count >= stationary_min_obs and span_s >= stationary_min_span_s and status == "stationary" and net_disp < stationary_max_disp_px:
        return (
            "contradicted_stationary",
            0.0,
            [],
            [f"stationary_object_contradicts_carrying(obs={obs_count}, span={span_s:.1f}s, disp={net_disp:.1f}px)"],
        )

    if paired_motion and near_person:
        return (
            "co_motion_verified",
            1.0,
            [f"co_motion_verified(disp={net_disp:.1f}px, person_adjacent=True)"],
            [],
        )

    return ("unobservable_brief_track", 0.5, ["person_adjacent"] if near_person else [], [])


def extract_frame_spatial_relations(
    observations: Sequence[dict[str, Any]],
    frame_width: int = 1280,
    frame_height: int = 720,
) -> list[dict[str, Any]]:
    """Compute all grounded pairwise spatial relations among detected objects in one frame."""
    rels: list[dict[str, Any]] = []
    n = len(observations)
    for i in range(n):
        oi = observations[i]
        for j in range(n):
            if i == j:
                continue
            oj = observations[j]
            for pred in ("on", "beside", "underneath"):
                ok, sc, diag = evaluate_spatial_relation(
                    oi["bbox_xyxy"], oj["bbox_xyxy"], pred, frame_width, frame_height
                )
                if ok:
                    rels.append({
                        "subject_obs_id": oi["observation_id"],
                        "subject_category": oi["category"],
                        "relation": pred,
                        "anchor_obs_id": oj["observation_id"],
                        "anchor_category": oj["category"],
                        "score": sc,
                        "geometry": diag,
                    })
    return rels


@dataclass
class TemporalEvent:
    video_id: str
    camera_id: str
    track_id: int
    category: str
    event_type: str  # appeared | placed | moved | picked_up | disappeared | stationary
    start_seconds: float
    end_seconds: float
    displacement_px: float
    confidence: float
    uncertainty_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "camera_id": self.camera_id,
            "track_id": self.track_id,
            "category": self.category,
            "event_type": self.event_type,
            "start_seconds": round(self.start_seconds, 3),
            "end_seconds": round(self.end_seconds, 3),
            "displacement_px": round(self.displacement_px, 2),
            "confidence": round(self.confidence, 4),
            "uncertainty_note": self.uncertainty_note,
        }


def analyze_track_history(
    track_observations: Sequence[dict[str, Any]],
    *,
    video_duration_s: float,
    video_id: str,
    camera_id: str,
    sample_interval_s: float = 1.0,
    move_threshold_px: float = 38.0,
) -> dict[str, Any]:
    """Reconstruct observable appearance history & movement events without inventing occluded motion."""
    if not track_observations:
        return {"events": [], "first_seen_s": None, "last_seen_s": None, "status": "empty"}

    ordered = sorted(track_observations, key=lambda o: float(o["timestamp_s"]))
    track_id = int(ordered[0]["track_id"])
    category = str(ordered[0]["category"])
    first_t = float(ordered[0]["timestamp_s"])
    last_t = float(ordered[-1]["timestamp_s"])

    events: list[TemporalEvent] = []

    # Appearance / placement event when object enters strictly after clip start
    if first_t >= max(0.75, sample_interval_s * 0.9):
        has_on_relation = any(
            r.get("relation") == "on" for r in ordered[0].get("spatial_relations", [])
        )
        ev_type = "placed" if has_on_relation else "appeared"
        events.append(
            TemporalEvent(
                video_id=video_id,
                camera_id=camera_id,
                track_id=track_id,
                category=category,
                event_type=ev_type,
                start_seconds=max(0.0, first_t - sample_interval_s),
                end_seconds=first_t,
                displacement_px=0.0,
                confidence=0.82,
                uncertainty_note="First observable frame after recording start; exact arrival bounded by sampling interval.",
            )
        )

    # Observable movement windows between consecutive observed frames (do not interpolate across long gaps!)
    max_gap_for_motion = max(3.5, sample_interval_s * 3.0)
    move_start: float | None = None
    move_end: float | None = None
    move_disp_total = 0.0
    gap_warnings: list[str] = []

    def _center(box: Sequence[float]) -> tuple[float, float]:
        return 0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3]))

    for prev, curr in zip(ordered[:-1], ordered[1:]):
        dt = float(curr["timestamp_s"]) - float(prev["timestamp_s"])
        if dt > max_gap_for_motion:
            gap_warnings.append(
                f"Observation gap from {prev['timestamp_s']:.2f}s to {curr['timestamp_s']:.2f}s; motion during gap is unobservable."
            )
            if move_start is not None and move_end is not None:
                events.append(
                    TemporalEvent(
                        video_id=video_id, camera_id=camera_id, track_id=track_id, category=category,
                        event_type="moved", start_seconds=move_start, end_seconds=move_end,
                        displacement_px=move_disp_total, confidence=0.86,
                        uncertainty_note="Directly observed frame-to-frame center displacement.",
                    )
                )
                move_start, move_end, move_disp_total = None, None, 0.0
            continue

        cx0, cy0 = _center(prev["bbox_xyxy"])
        cx1, cy1 = _center(curr["bbox_xyxy"])
        step_disp = math.hypot(cx1 - cx0, cy1 - cy0)
        if step_disp >= move_threshold_px:
            if move_start is None:
                move_start = float(prev["timestamp_s"])
            move_end = float(curr["timestamp_s"])
            move_disp_total += step_disp
        elif move_start is not None and move_end is not None:
            events.append(
                TemporalEvent(
                    video_id=video_id, camera_id=camera_id, track_id=track_id, category=category,
                    event_type="moved", start_seconds=move_start, end_seconds=move_end,
                    displacement_px=move_disp_total, confidence=0.88,
                    uncertainty_note="Directly observed frame-to-frame center displacement.",
                )
            )
            move_start, move_end, move_disp_total = None, None, 0.0

    if move_start is not None and move_end is not None:
        events.append(
            TemporalEvent(
                video_id=video_id, camera_id=camera_id, track_id=track_id, category=category,
                event_type="moved", start_seconds=move_start, end_seconds=move_end,
                displacement_px=move_disp_total, confidence=0.88,
                uncertainty_note="Directly observed frame-to-frame center displacement.",
            )
        )

    # Disappearance / pickup event if track ends clearly before recording end
    if last_t <= video_duration_s - max(1.25, sample_interval_s * 1.25):
        events.append(
            TemporalEvent(
                video_id=video_id, camera_id=camera_id, track_id=track_id, category=category,
                event_type="picked_up", start_seconds=last_t, end_seconds=min(video_duration_s, last_t + sample_interval_s),
                displacement_px=0.0, confidence=0.72,
                uncertainty_note="Object ceased to be observed before recording end; could be picked up or occluded.",
            )
        )

    c_start = _center(ordered[0]["bbox_xyxy"])
    c_end = _center(ordered[-1]["bbox_xyxy"])
    net_disp = math.hypot(c_end[0] - c_start[0], c_end[1] - c_start[1])
    status = "moved" if any(e.event_type == "moved" for e in events) else ("appeared_mid_clip" if first_t >= 0.75 else "stationary")

    return {
        "track_id": track_id,
        "category": category,
        "video_id": video_id,
        "camera_id": camera_id,
        "observation_count": len(ordered),
        "first_seen_s": round(first_t, 3),
        "last_seen_s": round(last_t, 3),
        "net_displacement_px": round(net_disp, 2),
        "status": status,
        "events": [e.to_dict() for e in events],
        "gap_warnings": gap_warnings,
    }
