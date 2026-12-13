"""Gate D.1 End-to-End Pipeline: Hierarchical Evidence Association, Non-Destructive Masking,
Adaptive Staged Verification, Grounded Spatial & Temporal (RAFT) Reasoning, and Multi-Observation Corroboration.

Runs identically on:
  - ``dev``: Gate D controlled development fixture (reusing immutable Gate D expanded proposals read-only!)
  - ``gen``: Disjoint Gate D.1 generalization fixture (new items, colors, OCR, perspective traps, pick-up)

Never modifies ``outputs/GateD``, production code, or the sealed physical CCTV evaluation split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from src.eval_lab.quality import assess_observation_quality
from src.fine_grained.evidence_association import (
    associate_frame_observations,
    box_iou,
    box_union,
    build_multi_observation_tracks,
    build_observation_views,
    classify_product_outcome,
    corroborate_temporal_components,
    evaluate_grounded_spatial_relation,
    evaluate_temporal_state_transition,
    extract_component_preserving_attributes,
    select_adaptive_diverse_shortlist,
)
from src.fine_grained.query_parser import CATEGORY_SYNONYMS, parse_query
from tools.gate_c_compare import CTRL_MANIFEST, model_for
from tools.gate_c_integrity import check, load as load_pinned_weights
from tools.gate_c_ocr import reader as ocr_reader
from tools.gate_d_joint import joint, localize
from tools.gate_d_regions import PROMPTS, detector as omdet_detector

GATE_D_EXPANDED = Path("outputs/GateD/expanded")
GEN_MANIFEST = Path("datasets_rd/gate_d1_generalization/generalization_manifest.json")
OUT_BASE = Path("outputs/GateD1")


def _dataset_paths(split: str) -> tuple[Path, Path]:
    if split == "dev":
        return CTRL_MANIFEST, OUT_BASE / "dev"
    if split == "gen":
        return GEN_MANIFEST, OUT_BASE / "gen"
    raise ValueError(f"Unknown split: {split}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _load_verified_manifest(split: str) -> dict[str, Any]:
    mpath, _ = _dataset_paths(split)
    manifest = json.loads(mpath.read_bytes())
    for c in manifest["clips"]:
        check(Path(c["clip_path"]), c["source_sha256"])
    return manifest


def _load_img_verified(root: Path, oid: int, kind: str, expected_hash: str) -> Image.Image:
    with Image.open(root / f"{oid}-{kind}.png") as src:
        im = src.convert("RGB")
    if hashlib.sha256(im.tobytes()).hexdigest() != expected_hash:
        raise ValueError(f"Image hash mismatch for obs {oid} view {kind}")
    return im


def stage_propose(split: str) -> dict[str, Any]:
    """Stage 1: Acquire proposals (exact read-only copy of Gate D expanded proposals on dev; fresh detection on gen)."""
    manifest = _load_verified_manifest(split)
    _, out_dir = _dataset_paths(split)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if split == "dev":
        # Reuse Gate D's exact 119 expanded proposals read-only for 100% apples-to-apples comparison
        shutil.copyfile(GATE_D_EXPANDED / "proposals.json", out_dir / "proposals.json")
        for clip in manifest["clips"]:
            vid = clip["video_id"]
            for idx in (0, 16, 32):
                src_png = GATE_D_EXPANDED / f"{vid}-{idx}.png"
                dst_png = out_dir / f"{vid}-{idx}.png"
                if not dst_png.exists():
                    shutil.copyfile(src_png, dst_png)
        data = _read_json(out_dir / "proposals.json")
        print(f"[D1:{split}] Reused {len(data['rows'])} immutable Gate D expanded proposals.", flush=True)
        return data

    # Fresh proposal generation on disjoint generalization clips (identical detector config to Gate D expanded!)
    from src.eval_lab.adapters.detectors import GroundingDINODetectorAdapter
    from tools.rd_bench_detectors import UNFAMILIAR_PORTABLE_PROMPTS

    torch.cuda.reset_peak_memory_stats()
    omdet = omdet_detector()
    dino = GroundingDINODetectorAdapter(local_files_only=True)
    dino.load()
    rows: list[dict[str, Any]] = []
    for clip in manifest["clips"]:
        vid = clip["video_id"]
        cap = cv2.VideoCapture(str(check(Path(clip["clip_path"]), clip["source_sha256"])))
        try:
            for idx in range(48):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"Decode failed on {vid} frame {idx}")
                if idx % 16 != 0:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                proposals = sorted(omdet.detect(rgb, PROMPTS, 0.18), key=lambda d: -d.confidence)
                proposals.extend(sorted(omdet.detect(rgb, UNFAMILIAR_PORTABLE_PROMPTS, 0.18), key=lambda d: -d.confidence))
                proposals.extend(sorted(dino.detect(rgb, PROMPTS, 0.18), key=lambda d: -d.confidence))
                accepted: list[dict[str, Any]] = []
                for det in proposals:
                    x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
                    box = [max(x1, 0), max(y1, 0), min(w, x2), min(h, y2)]
                    if box[2] <= box[0] or box[3] <= box[1] or any(box_iou(box, a["box"]) > 0.65 for a in accepted):
                        continue
                    item = {
                        "vid": vid, "t": idx / clip["fps"], "frame": idx, "box": box,
                        "label": det.label, "conf": float(det.confidence),
                        "detector": det.source_model, "id": len(rows), "source": clip["source_sha256"],
                    }
                    rows.append(item)
                    accepted.append(item)
                    if len(accepted) == 24:
                        break
                Image.fromarray(rgb).save(out_dir / f"{vid}-{idx}.png")
                print(f"[D1:{split}] {vid} f={idx}: {len(accepted)} proposals", flush=True)
        finally:
            cap.release()
    torch.cuda.synchronize()
    payload = {"rows": rows, "seconds": time.perf_counter() - t0, "peak_mib": torch.cuda.max_memory_allocated() / 2**20}
    _write_json(out_dir / "proposals.json", payload)
    omdet.unload()
    dino.unload()
    return payload


def stage_regions(split: str) -> dict[str, Any]:
    """Stage 2: SAM 2.1 segmentation + hierarchical parent-child association + non-destructive views."""
    from src.eval_lab.adapters.matching_seg_track import SAM2SegmentationAdapter

    _, out_dir = _dataset_paths(split)
    props = _read_json(out_dir / "proposals.json")["rows"]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    sam = SAM2SegmentationAdapter()
    sam.load()

    # Group proposals by (vid, frame) so we have full SAM masks for ALL objects in each frame before associating!
    by_vf: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for o in props:
        by_vf.setdefault((o["vid"], int(o["frame"])), []).append(o)

    associations: dict[int, dict[str, Any]] = {}
    enriched_by_id: dict[int, dict[str, Any]] = {}

    for (vid, fr), frame_obs in sorted(by_vf.items()):
        with Image.open(out_dir / f"{vid}-{fr}.png") as im:
            rgb = np.array(im.convert("RGB"))
        h, w = rgb.shape[:2]

        sam_masks_full: dict[int, np.ndarray] = {}
        sam_scores: dict[int, float] = {}
        for o in frame_obs:
            mask_full, sc = sam.segment_box(rgb, o["box"])
            sam_masks_full[int(o["id"])] = mask_full.astype(bool)
            sam_scores[int(o["id"])] = float(sc)

        frame_assoc = associate_frame_observations(frame_obs, sam_masks_full, w, h)
        associations.update(frame_assoc)

        for o in frame_obs:
            oid = int(o["id"])
            rec = frame_assoc[oid]
            all_other_boxes = [z["box"] for z in frame_obs if int(z["id"]) != oid]
            # Disjoint non-component, non-supporting, non-background boxes to exclude from soft-mask padded halo
            keep_ids = (
                {oid}
                | {int(c["other_id"]) for c in rec["interior_components"]}
                | {int(c["other_id"]) for c in rec["attached_top_components"]}
                | {int(c["other_id"]) for c in rec["supporting_containers"]}
                | {int(c["other_id"]) for c in rec["duplicate_fragments"]}
            )
            disjoint_boxes = [
                z["box"] for z in frame_obs
                if int(z["id"]) not in keep_ids and not frame_assoc[int(z["id"])]["is_scene_background"]
            ]

            views = build_observation_views(
                rgb,
                o["box"],
                sam_masks_full[oid],
                rec,
                sam_masks_full,
                all_other_boxes_for_baseline=all_other_boxes,
                disjoint_neighbor_boxes=disjoint_boxes,
            )
            # Save all auditable image views + component_keep mask
            for k_img, fname in [
                ("tight", f"{oid}-tight.png"),
                ("component_preserving_mask", f"{oid}-comp_mask.png"),
                ("soft_mask", f"{oid}-soft_mask.png"),
                ("gate_d_destructive_mask", f"{oid}-dest_mask.png"),
            ]:
                Image.fromarray(views[k_img]).save(out_dir / fname)
            np.save(out_dir / f"{oid}-comp_keep.npy", views["component_keep"])

            qual = assess_observation_quality(views["tight"]).to_dict()
            row = dict(o)
            row.update({
                "sam": sam_scores[oid],
                "is_scene_background": rec["is_scene_background"],
                "extended_box": views["extended_box"],
                "soft_box": views["soft_box"],
                "fraction": views["component_fraction"],
                "gate_d_destructive_fraction": views["gate_d_destructive_fraction"],
                "has_attached_component": views["has_attached_component"],
                "has_interior_component": views["has_interior_component"],
                "quality": qual,
                "hashes": views["hashes"],
            })
            enriched_by_id[oid] = row

    ordered_rows = [enriched_by_id[int(o["id"])] for o in props]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    sam.unload()

    _write_json(out_dir / "regions_d1.json", {"rows": ordered_rows, "seconds": elapsed, "peak_mib": peak_mib})
    _write_json(out_dir / "associations.json", {"by_id": {str(k): v for k, v in associations.items()}})
    print(f"[D1:{split}] Segmented & associated {len(ordered_rows)} regions in {elapsed:.2f}s (peak {peak_mib:.1f} MiB).", flush=True)
    return {"rows": ordered_rows, "seconds": elapsed, "peak_mib": peak_mib}


def stage_features(split: str) -> dict[str, Any]:
    """Stage 3: Component-preserving attribute + provenance-bound OCR extraction (with 6-way masking comparison)."""
    _, out_dir = _dataset_paths(split)
    obs = _read_json(out_dir / "regions_d1.json")["rows"]
    assoc = {int(k): v for k, v in _read_json(out_dir / "associations.json")["by_id"].items()}
    t0 = time.perf_counter()
    read_ocr = ocr_reader("small")

    # First run OCR on quality-eligible non-background observations (and dest_mask only for dev ablation targets)
    dest_ablation_ids = {1, 2, 8, 46, 91, 97} if split == "dev" else set()
    ocr_cache: dict[int, dict[str, str]] = {}
    for o in obs:
        oid = int(o["id"])
        if o["is_scene_background"] or not o["quality"]["can_resolve_category"]:
            ocr_cache[oid] = {"tight": "", "comp_mask": "", "dest_mask": ""}
            continue
        im_t = _load_img_verified(out_dir, oid, "tight", o["hashes"]["tight"])
        im_c = _load_img_verified(out_dir, oid, "comp_mask", o["hashes"]["component_mask"])
        t_txt = read_ocr(np.array(im_t)).strip() if min(im_t.size) >= 24 else ""
        # Skip duplicate comp_mask OCR only when tight OCR was empty and comp_mask has zero interior child
        c_txt = read_ocr(np.array(im_c)).strip() if (min(im_c.size) >= 24 and (t_txt or o["has_interior_component"])) else ""
        d_txt = ""
        if oid in dest_ablation_ids:
            im_d = _load_img_verified(out_dir, oid, "dest_mask", o["hashes"]["destructive_mask"])
            d_txt = read_ocr(np.array(im_d)).strip() if min(im_d.size) >= 24 else ""
        ocr_cache[oid] = {"tight": t_txt, "comp_mask": c_txt, "dest_mask": d_txt}

    # Now bind attributes + child-feature OCR provenance to each parent observation
    rows: list[dict[str, Any]] = []
    for o in obs:
        oid = int(o["id"])
        im_c = np.array(_load_img_verified(out_dir, oid, "comp_mask", o["hashes"]["component_mask"]))
        comp_keep = np.load(out_dir / f"{oid}-comp_keep.npy", allow_pickle=False)
        rec = assoc[oid]
        child_ocr = []
        for ch in rec["interior_components"] + rec["attached_top_components"]:
            cid = int(ch["other_id"])
            ct = ocr_cache.get(cid, {}).get("tight", "")
            if ct:
                child_ocr.append({"child_id": cid, "relation": ch["relation"], "text": ct})
        attrs = extract_component_preserving_attributes(
            im_c,
            comp_keep,
            obs_id=oid,
            source_sha256=o["source"],
            frame=int(o["frame"]),
            extended_box=o["extended_box"],
            mask_hash=o["hashes"]["component_mask"],
            ocr_comp_text=ocr_cache[oid]["comp_mask"],
            ocr_tight_text=ocr_cache[oid]["tight"],
            child_ocr_records=child_ocr,
        )
        attrs["ocr_dest_baseline"] = ocr_cache[oid]["dest_mask"]
        rows.append(attrs)

    elapsed = time.perf_counter() - t0
    _write_json(out_dir / "features_d1.json", {"rows": rows, "seconds": elapsed, "peak_mib": 0.0})
    print(f"[D1:{split}] Extracted attributes + OCR for {len(rows)} observations in {elapsed:.2f}s.", flush=True)
    return {"rows": rows, "seconds": elapsed, "peak_mib": 0.0}


def _compute_raft_interval_motion(
    net: Any,
    transform: Any,
    clip_path: Path,
    frame_a: int,
    frame_b: int,
    prev_box: list[int],
) -> dict[str, Any]:
    """Measure background-subtracted single-frame (f -> f+1) RAFT Small optical flow inside ``prev_box``."""
    cap = cv2.VideoCapture(str(clip_path))
    # Sample short consecutive pairs (f -> f+1) across [frame_a, frame_b] so fast objects never outrun RAFT's receptive field!
    mid = (frame_a + frame_b) // 2
    pair_starts = sorted({f for f in (frame_a, frame_a + 1, min(frame_a + 2, frame_b - 1), mid) if frame_a <= f < frame_b})
    needed_frames = sorted({f for s in pair_starts for f in (s, s + 1)})
    frames_map: dict[int, torch.Tensor] = {}
    orig_h = orig_w = 0
    try:
        for fidx in range(max(needed_frames) + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            if fidx in needed_frames:
                orig_h, orig_w = bgr.shape[:2]
                im = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (640, 360))
                frames_map[fidx] = torch.from_numpy(im).permute(2, 0, 1)[None].cuda()
    finally:
        cap.release()

    if len(frames_map) < 2:
        return {"max_object_flow_px": 0.0, "motion_start_frame": frame_a, "step_flows": []}

    x1, y1, x2, y2 = [int(round(v)) for v in prev_box]
    dx, dy = int(0.15 * (x2 - x1)), int(0.15 * (y2 - y1))
    rx1, ry1, rx2, ry2 = max(0, x1 + dx), max(0, y1 + dy), min(orig_w, x2 - dx), min(orig_h, y2 - dy)

    step_flows: list[dict[str, Any]] = []
    max_mag = 0.0
    motion_start = None
    with torch.inference_mode():
        for fa in pair_starts:
            fb = fa + 1
            if fa not in frames_map or fb not in frames_map:
                continue
            flow = net(*transform(frames_map[fa], frames_map[fb]))[-1][0].permute(1, 2, 0).cpu().numpy()
            vx = cv2.resize(flow, (orig_w, orig_h)) * np.array([orig_w / 640.0, orig_h / 360.0], np.float32)
            vx = vx - np.median(vx[::8, ::8], axis=(0, 1))
            roi = vx[ry1:ry2, rx1:rx2]
            if roi.size == 0:
                mag = 0.0
            else:
                med = np.median(roi.reshape(-1, 2), axis=0)
                mag = float(math.hypot(float(med[0]), float(med[1])))
            step_flows.append({"from_frame": fa, "to_frame": fb, "flow_px": round(mag, 3)})
            if mag > max_mag:
                max_mag = mag
            if motion_start is None and mag >= 3.0:
                motion_start = fa

    return {
        "max_object_flow_px": round(max_mag, 3),
        "motion_start_frame": motion_start if motion_start is not None else frame_a,
        "step_flows": step_flows,
    }


def stage_encode_and_track(split: str) -> dict[str, Any]:
    """Stage 4: Encode all views with OpenCLIP & SigLIP 2 384, link multi-observation tracks, & run RAFT temporal events."""
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    manifest = _load_verified_manifest(split)
    clips = {c["video_id"]: c for c in manifest["clips"]}
    _, out_dir = _dataset_paths(split)
    obs = _read_json(out_dir / "regions_d1.json")["rows"]
    assoc = {int(k): v for k, v in _read_json(out_dir / "associations.json")["by_id"].items()}

    # Collect unique auxiliary category & anchor phrases so spatial/temporal queries rank anchors cleanly!
    aux_phrases: set[str] = set()
    for q in manifest["queries"]:
        p = parse_query(q["query"])
        if p.target_category:
            aux_phrases.add(f"a {p.target_category}")
        if p.spatial_relation:
            aux_phrases.add(f"a {p.spatial_relation['subject']}")
            aux_phrases.add(f"a {p.spatial_relation['anchor']}")
    sorted_aux = sorted(aux_phrases)

    comp_embs_384: np.ndarray | None = None
    costs: dict[str, Any] = {}

    for profile in ("openclip", "384"):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model = model_for(profile)
        model.load()

        bank: dict[str, np.ndarray] = {}
        for kind, hkey in [("tight", "tight"), ("comp_mask", "component_mask"), ("soft_mask", "soft_mask")]:
            vecs = [model.encode_images([_load_img_verified(out_dir, int(o["id"]), kind, o["hashes"][hkey])]) for o in obs]
            bank[kind] = np.vstack(vecs)

        if profile == "384":
            comp_embs_384 = bank["comp_mask"]

        aux_scores: dict[str, dict[str, list[float]]] = {}
        for phrase in sorted_aux:
            v = model.encode_texts([phrase])[0]
            aux_scores[phrase] = {k: (m @ v).tolist() for k, m in bank.items()}

        q_rows: list[dict[str, Any]] = []
        for q in manifest["queries"]:
            tq = time.perf_counter()
            vec = model.encode_texts([q["query"]])[0]
            scores = {k: (m @ vec).tolist() for k, m in bank.items()}
            if not np.isfinite(list(scores.values())).all():
                raise ValueError(f"Non-finite similarity scores for {profile}/{q['query_id']}")
            q_rows.append({"q": q["query_id"], "scores": scores, "ms": (time.perf_counter() - tq) * 1000.0})

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak_mib = torch.cuda.max_memory_allocated() / 2**20
        model.unload()
        _write_json(out_dir / f"{profile}-regions-d1.json", {
            "rows": q_rows, "aux_scores": aux_scores, "seconds": elapsed, "peak_mib": peak_mib,
        })
        costs[profile] = {"seconds": round(elapsed, 3), "peak_mib": round(peak_mib, 2)}
        print(f"[D1:{split}] Encoded {profile} ({len(obs)} obs x 3 views) in {elapsed:.2f}s (peak {peak_mib:.1f} MiB).", flush=True)

    # Multi-observation track linking + temporal component corroboration + RAFT optical flow state transitions!
    assert comp_embs_384 is not None
    tracks = build_multi_observation_tracks(obs, comp_embs_384, iou_threshold=0.65, appearance_cos_threshold=0.82)
    corroborate_temporal_components(obs, assoc, tracks)
    _write_json(out_dir / "associations.json", {"by_id": {str(k): v for k, v in assoc.items()}})

    # Load RAFT Small for grounded optical-flow verification on moving candidates
    torch.cuda.reset_peak_memory_stats()
    t_raft = time.perf_counter()
    raft = raft_small(weights=None)
    raft.load_state_dict(load_pinned_weights("raft.pth"))
    raft.eval().cuda()
    raft_tf = Raft_Small_Weights.C_T_V2.transforms()

    # Load sampled frame images per video
    frames_by_vid: dict[str, dict[int, np.ndarray]] = {}
    for clip in manifest["clips"]:
        vid = clip["video_id"]
        frames_by_vid[vid] = {}
        for fr in (0, 16, 32):
            p = out_dir / f"{vid}-{fr}.png"
            if p.is_file():
                frames_by_vid[vid][fr] = np.array(Image.open(p).convert("RGB"))

    def _raft_fn(vid: str, fa: int, fb: int, prev_b: list[int]) -> dict[str, Any]:
        return _compute_raft_interval_motion(raft, raft_tf, Path(clips[vid]["clip_path"]), fa, fb, prev_b)

    all_events: list[dict[str, Any]] = []
    for tr in tracks:
        vid = tr["video_id"]
        vframes = frames_by_vid[vid]
        evs = evaluate_temporal_state_transition(
            tr,
            video_frames_rgb=vframes,
            all_video_frames_sorted=sorted(vframes.keys()),
            raft_flow_fn=_raft_fn,
            fps=float(clips[vid]["fps"]),
        )
        tr["events"] = evs
        for e in evs:
            all_events.append({**e, "track_id": tr["track_id"], "video_id": vid})

    torch.cuda.synchronize()
    raft_s = time.perf_counter() - t_raft
    raft_mib = torch.cuda.max_memory_allocated() / 2**20
    del raft
    torch.cuda.empty_cache()

    _write_json(out_dir / "tracks_and_events.json", {
        "tracks": tracks, "events": all_events, "seconds": raft_s, "peak_mib": raft_mib,
    })
    print(f"[D1:{split}] Linked {len(tracks)} tracks and {len(all_events)} grounded temporal events (RAFT {raft_s:.2f}s, {raft_mib:.1f} MiB).", flush=True)
    return {"costs": costs, "tracks": len(tracks), "events": len(all_events)}


def _pair_union_soft_crop(
    out_dir: Path,
    obs_a: dict[str, Any],
    obs_b: dict[str, Any],
    frame_obs: list[dict[str, Any]],
) -> Image.Image:
    """Create a pair-union view covering (subject, anchor) while gray-masking unrelated third objects."""
    with Image.open(out_dir / f"{obs_a['vid']}-{obs_a['frame']}.png") as src:
        rgb = np.array(src.convert("RGB"))
    h, w = rgb.shape[:2]
    ux1, uy1, ux2, uy2 = box_union([obs_a["extended_box"], obs_b["extended_box"]], w, h)
    pad_x = max(8, int(0.06 * (ux2 - ux1)))
    pad_y = max(8, int(0.08 * (uy2 - uy1)))
    cx1, cy1, cx2, cy2 = max(0, ux1 - pad_x), max(0, uy1 - pad_y), min(w, ux2 + pad_x), min(h, uy2 + pad_y)
    crop = rgb[cy1:cy2, cx1:cx2].copy()
    # Mask unrelated third objects intersecting the pair-union frame
    keep_pair = np.zeros((h, w), dtype=bool)
    for b in (obs_a["extended_box"], obs_b["extended_box"]):
        keep_pair[max(0, b[1]) : min(h, b[3]), max(0, b[0]) : min(w, b[2])] = True
    for other in frame_obs:
        oid = int(other["id"])
        if oid in (int(obs_a["id"]), int(obs_b["id"])) or other["is_scene_background"]:
            continue
        ob = other["extended_box"]
        # Do not erase interior children of obs_a or obs_b
        if box_iou(ob, obs_a["extended_box"]) >= 0.45 or box_iou(ob, obs_b["extended_box"]) >= 0.45:
            continue
        ox1, oy1, ox2, oy2 = [max(0, int(v)) for v in ob]
        if keep_pair[oy1:oy2, ox1:ox2].mean() >= 0.75 if (oy2 > oy1 and ox2 > ox1) else False:
            continue
        ix1, iy1 = max(cx1, ox1) - cx1, max(cy1, oy1) - cy1
        ix2, iy2 = min(cx2, ox2) - cx1, min(cy2, oy2) - cy1
        if ix2 > ix1 and iy2 > iy1:
            crop[iy1:iy2, ix1:ix2] = 128
    return Image.fromarray(crop)


def _track_corroborated_ocr(
    obs_id: int,
    feats: list[dict[str, Any]],
    obs_to_track: dict[int, dict[str, Any]],
) -> tuple[str | None, list[int]]:
    """Return corroborated OCR string and exact source observation IDs from this obs or its verified track."""
    direct = feats[obs_id].get("corroborated_text")
    if direct:
        return direct, [obs_id]
    tr = obs_to_track.get(obs_id)
    if not tr:
        return None, []
    votes: dict[str, list[int]] = {}
    for mid in tr["member_ids"]:
        txt = feats[mid].get("corroborated_text")
        if txt:
            votes.setdefault(txt, []).append(mid)
    if not votes:
        return None, []
    best_txt, src_ids = max(votes.items(), key=lambda kv: len(kv[1]))
    return best_txt, src_ids


def _ocr_matches(text: str | None, terms: list[str]) -> bool:
    if not text:
        return False
    low = text.casefold()
    return all(term.casefold() in low for term in terms)


def _color_eligible(feat: dict[str, Any], required_colors: list[str]) -> bool:
    if not required_colors:
        return True
    dom = feat.get("dominant_color")
    fracs = feat.get("color_fractions", {})
    for col in required_colors:
        if dom == col or float(fracs.get(col, 0.0)) >= 0.14:
            return True
    return False


def stage_verify_and_evaluate(split: str) -> dict[str, Any]:
    """Stage 5: Adaptive staged verification, masking & budget ablations, spatial & temporal reasoning, and strict audit."""
    from src.eval_lab.adapters.embeddings import Qwen3VLRerankerAdapter

    manifest = _load_verified_manifest(split)
    clips = {c["video_id"]: c for c in manifest["clips"]}
    queries = manifest["queries"]
    _, out_dir = _dataset_paths(split)

    obs = _read_json(out_dir / "regions_d1.json")["rows"]
    feats = _read_json(out_dir / "features_d1.json")["rows"]
    assoc = {int(k): v for k, v in _read_json(out_dir / "associations.json")["by_id"].items()}
    tr_data = _read_json(out_dir / "tracks_and_events.json")
    tracks = tr_data["tracks"]
    obs_to_track: dict[int, dict[str, Any]] = {}
    obs_to_tid: dict[int, str] = {}
    for tr in tracks:
        for mid in tr["member_ids"]:
            obs_to_track[int(mid)] = tr
            obs_to_tid[int(mid)] = tr["track_id"]

    # Exclude child components attached to / strictly interior to a parent from standalone candidate/event theft
    child_obs_ids: set[int] = set()
    for pid_k, rec in assoc.items():
        if obs[pid_k]["is_scene_background"]:
            continue
        for ch in rec["interior_components"] + rec["attached_top_components"]:
            child_obs_ids.add(int(ch["other_id"]))

    def _is_child_component(oid: int) -> bool:
        return oid in child_obs_ids
    by_vf: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for o in obs:
        by_vf.setdefault((o["vid"], int(o["frame"])), []).append(o)

    enc_data = {p: _read_json(out_dir / f"{p}-regions-d1.json") for p in ("openclip", "384")}

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    vlm = Qwen3VLRerankerAdapter(
        repo_id="Qwen/Qwen3-VL-2B-Instruct",
        revision="89644892e4d85e24eaac8bacfd4f463576704203",
        local_files_only=True,
    )
    vlm.load()
    vlm_load_s = time.perf_counter() - t_load0

    vlm_cache: dict[tuple[str, str], float] = {}
    vlm_call_ms: list[float] = []
    replay_pool: list[tuple[str, str, Image.Image, float]] = []
    replay_seen: set[tuple[str, str]] = set()
    frame_dims_cache: dict[tuple[str, int], tuple[int, int]] = {}

    def _frame_dims(vid: str, frame_idx: int) -> tuple[int, int]:
        key = (vid, frame_idx)
        if key not in frame_dims_cache:
            with Image.open(out_dir / f"{vid}-{frame_idx}.png") as im_f:
                frame_dims_cache[key] = im_f.size  # (width, height)
        return frame_dims_cache[key]

    def score_vlm(prompt: str, cache_key: str, img: Image.Image, count_ref: list[int] | None = None) -> float:
        if count_ref is not None:
            count_ref[0] += 1
        ck = (prompt, cache_key)
        if ck not in vlm_cache:
            ts = time.perf_counter()
            val = float(vlm.score(prompt, [img])[0])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite VLM score for {ck}")
            vlm_call_ms.append((time.perf_counter() - ts) * 1000.0)
            vlm_cache[ck] = val
            if ck not in replay_seen and len(replay_pool) < 24 and not cache_key.startswith("abl:"):
                replay_seen.add(ck)
                replay_pool.append((prompt, cache_key, img.copy(), val))
        return vlm_cache[ck]

    def score_mask_pair(prompt: str, oid: int, count_ref: list[int] | None = None) -> dict[str, float | None]:
        """Score ONLY comp_mask and soft_mask (2 logical VLM calls, zero wasted tight call)."""
        o = obs[oid]
        im_c = _load_img_verified(out_dir, oid, "comp_mask", o["hashes"]["component_mask"])
        im_s = _load_img_verified(out_dir, oid, "soft_mask", o["hashes"]["soft_mask"])
        sc_c = score_vlm(prompt, f"obs:{oid}:comp", im_c, count_ref=count_ref)
        sc_s = score_vlm(prompt, f"obs:{oid}:soft", im_s, count_ref=count_ref)
        return {"comp_mask": sc_c, "soft_mask": sc_s, "tight": None, "illus_vlm": None}

    def passes_dual_view(
        prompt: str,
        scores: dict[str, float | None],
        parsed: Any,
        feat: dict[str, Any],
        oid: int,
        count_ref: list[int] | None = None,
    ) -> tuple[bool, str]:
        """Strict dual-view confirmation with lazy tight-crop fallback and exact VLM call counting."""
        sc_c = float(scores["comp_mask"])
        sc_s = float(scores["soft_mask"])
        sc_t: float | None = None
        if sc_c > 0.50 and sc_s > 0.50:
            ok = True
            basis = "comp_mask_and_soft_above_0.5"
        elif sc_c > 0.50:
            im_t = _load_img_verified(out_dir, oid, "tight", obs[oid]["hashes"]["tight"])
            sc_t = score_vlm(prompt, f"obs:{oid}:tight", im_t, count_ref=count_ref)
            scores["tight"] = sc_t
            if sc_t > 0.50:
                ok = True
                basis = "comp_mask_and_tight_above_0.5"
            else:
                return False, f"vlm_below_threshold(comp={sc_c:.4f},tight={sc_t:.4f},soft={sc_s:.4f})"
        elif sc_s >= 0.90 and (obs[oid]["quality"]["can_resolve_category"] and obs[oid]["fraction"] >= 0.50):
            # Clipped protrusion recovery (e.g., backpack handle in narrow +11% top halo while independent neighbors remain masked!)
            ok = True
            basis = "soft_halo_protrusion_recovery_ge_0.90"
        else:
            return False, f"vlm_below_threshold(comp={sc_c:.4f},soft={sc_s:.4f})"

        # Targeted graphic-illustration anti-distractor check (separates illustrated covers from title-only covers!)
        if any("illustration" in m for m in parsed.markings):
            im_c = _load_img_verified(out_dir, oid, "comp_mask", obs[oid]["hashes"]["component_mask"])
            illus_sc = score_vlm(
                "Does this book cover clearly contain a drawn geometric or graphic illustration below the title (not just plain text)?",
                f"obs:{oid}:comp:illus_check",
                im_c,
                count_ref=count_ref,
            )
            scores["illus_vlm"] = illus_sc
            if illus_sc <= 0.50 or feat.get("lower_white_ratio", 0.0) < 0.015:
                return False, f"illustration_distractor_rejected(illus_vlm={illus_sc:.4f},lower_white={feat.get('lower_white_ratio', 0.0):.4f})"

        return ok, basis

    # ---- Run 6-way Masking Strategy Comparison on key fine-grained observations (Section 3) ----
    masking_ablation: list[dict[str, Any]] = []
    if split == "dev":
        ablation_targets = [
            ("cq14", 8, "laptop_nasa_sticker (NASA sticker)"),
            ("cq10", 2, "laptop_red_sticker (red circular sticker)"),
            ("cq07", 1, "bottle_yellow_cap (body + attached yellow cap)"),
            ("cq08", 46, "backpack_stripes_redzip (on chair w/ clipped handle)"),
            ("cn06", 97, "plain_black_backpack distractor (no red zipper)"),
            ("cn05", 91, "plain_silver_laptop distractor (no sticker)"),
        ]
        qmap = {q["query_id"]: q["query"] for q in queries}
        for qid, oid, desc in ablation_targets:
            qtext = qmap[qid]
            o = obs[oid]
            im_tight_raw = Image.open(GATE_D_EXPANDED / f"{oid}-tight.png").convert("RGB")
            im_tight_ext = _load_img_verified(out_dir, oid, "tight", o["hashes"]["tight"])
            im_dest = _load_img_verified(out_dir, oid, "dest_mask", o["hashes"]["destructive_mask"])
            im_comp = _load_img_verified(out_dir, oid, "comp_mask", o["hashes"]["component_mask"])
            im_soft = _load_img_verified(out_dir, oid, "soft_mask", o["hashes"]["soft_mask"])
            tr = obs_to_track.get(oid)
            corrob_ocr, ocr_src_ids = _track_corroborated_ocr(oid, feats, obs_to_track)
            masking_ablation.append({
                "query_id": qid,
                "obs_id": oid,
                "case": desc,
                "gate_d_destructive_fraction": o["gate_d_destructive_fraction"],
                "component_preserving_fraction": o["fraction"],
                "vlm_tight_raw": round(score_vlm(qtext, f"abl:{oid}:tight_raw", im_tight_raw), 5),
                "vlm_tight_component_ext": round(score_vlm(qtext, f"abl:{oid}:tight_ext", im_tight_ext), 5),
                "vlm_gate_d_destructive_mask": round(score_vlm(qtext, f"abl:{oid}:dest", im_dest), 5),
                "vlm_component_preserving_mask": round(score_vlm(qtext, f"abl:{oid}:comp", im_comp), 5),
                "vlm_soft_mask": round(score_vlm(qtext, f"abl:{oid}:soft", im_soft), 5),
                "ocr_destructive_mask": feats[oid].get("ocr_dest_baseline", ""),
                "ocr_component_mask": feats[oid].get("ocr_comp", ""),
                "ocr_corroborated": corrob_ocr,
                "ocr_source_obs_ids": ocr_src_ids,
                "track_length": len(tr["member_ids"]) if tr else 1,
                "attached_components": len(assoc[oid]["attached_top_components"]),
                "interior_components": len(assoc[oid]["interior_components"]),
            })

    # ---- Helper: strict Gate D-compatible per-candidate evaluation ----
    def assess_candidate(q: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
        vid = cand["vid"]
        c = clips[vid]
        if vid not in q.get("scope_videos", clips) or cand["source"] != c["source_sha256"]:
            raise ValueError("out of scope or digest mismatch")
        frame = c["frames_gt"][cand["frame"]]
        if abs(frame["timestamp_s"] - cand["t"]) > 1e-6:
            raise ValueError("timestamp mismatch")
        video_ok = vid in q["target_videos"]
        ivs = q.get("relevant_intervals", [])
        time_ok = video_ok and (
            not ivs or any(z["video_id"] == vid and z["start_seconds"] <= cand["t"] < z["end_seconds"] for z in ivs)
        )
        oid_gt, iou_sc = localize(cand["box"], frame["objects"])
        loc_ok = oid_gt in q["target_object_ids"]
        cat_ok = False
        gt_obj = None
        if oid_gt:
            gt_obj = next(x for x in frame["objects"] if x["object_id"] == oid_gt)
            cat_ok = cand["label"] in [gt_obj["label"], *gt_obj.get("aliases", [])]

        cap = q["capability"]
        attr_ok = action_ok = rel_ok = None
        if cap in ("attribute", "distinctive_feature", "ocr"):
            if cap == "ocr":
                gt_txt = (gt_obj.get("ocr_text", "") if gt_obj else "").casefold()
                pred_txt = (cand.get("verified_ocr") or "").casefold()
                attr_ok = bool(loc_ok and gt_txt and pred_txt and (gt_txt in pred_txt or pred_txt in gt_txt))
            else:
                attr_ok = bool(loc_ok and cand.get("visual_confirmation") and gt_obj and gt_obj.get("attributes"))
        if cap == "spatial":
            # Require BOTH localized target subject AND localized GT anchor matching requested anchor category + verified geometry!
            sp_prov = cand.get("spatial_provenance") or {}
            anchor_box = sp_prov.get("anchor_box")
            parsed_q = parse_query(q["query"])
            req_anchor = (parsed_q.spatial_relation or {}).get("anchor", "")
            anchor_aliases = set(CATEGORY_SYNONYMS.get(req_anchor, (req_anchor,)))
            anchor_gt_id, _ = localize(anchor_box, frame["objects"]) if anchor_box else (None, 0.0)
            anchor_gt = next((x for x in frame["objects"] if x["object_id"] == anchor_gt_id), None)
            anchor_ok = bool(
                anchor_gt is not None
                and anchor_gt_id != oid_gt
                and (anchor_gt["label"] in anchor_aliases or any(a in anchor_aliases for a in anchor_gt.get("aliases", [])))
            )
            rel_ok = bool(loc_ok and anchor_ok and sp_prov.get("geometry_status") == "verified" and sp_prov.get("pair_confirmed"))
        if cap == "temporal":
            tprov = cand.get("temporal_provenance") or {}
            ev_name = str(tprov.get("event") or "")
            w_start = float(tprov.get("window_start_s", cand["t"]))
            w_end = float(tprov.get("window_end_s", cand["t"] + 0.5))
            action_ok = bool(
                loc_ok
                and time_ok
                and any(
                    me["object_id"] == oid_gt
                    and (me["event"] == ev_name or me["event"].startswith(ev_name + "_"))
                    and (
                        (me["start_seconds"] <= cand["t"] < me["end_seconds"])
                        or (max(w_start, me["start_seconds"]) < min(w_end, me["end_seconds"]))
                    )
                    for me in c.get("movement_events", [])
                )
            )
            # If query also specifies a spatial target (e.g. "placed on a chair"), verify anchor too!
            parsed_q = parse_query(q["query"])
            if parsed_q.spatial_relation:
                sp_prov = cand.get("spatial_provenance") or {}
                anchor_box = sp_prov.get("anchor_box")
                req_anchor = parsed_q.spatial_relation["anchor"]
                anchor_aliases = set(CATEGORY_SYNONYMS.get(req_anchor, (req_anchor,)))
                anchor_gt_id, _ = localize(anchor_box, frame["objects"]) if anchor_box else (None, 0.0)
                anchor_gt = next((x for x in frame["objects"] if x["object_id"] == anchor_gt_id), None)
                action_ok = bool(
                    action_ok
                    and anchor_gt is not None
                    and (anchor_gt["label"] in anchor_aliases or any(a in anchor_aliases for a in anchor_gt.get("aliases", [])))
                    and sp_prov.get("geometry_status") == "verified"
                )

        return {
            "video": video_ok, "time": time_ok, "localized": loc_ok, "iou": round(iou_sc, 4),
            "object_id": oid_gt, "category": cat_ok, "attribute": attr_ok, "action": action_ok,
            "relation": rel_ok, "joint": joint(video_ok, time_ok, loc_ok, attr_ok, action_ok, rel_ok, cat_ok),
            "observation": cand["id"], "vid": vid, "t": cand["t"], "box": cand["box"], "label": cand["label"],
            "verified_ocr": cand.get("verified_ocr"),
            "visual_confirmation": cand.get("visual_confirmation"),
            "spatial_provenance": cand.get("spatial_provenance"),
            "temporal_provenance": cand.get("temporal_provenance"),
            "evidence_provenance": cand.get("evidence_provenance", {}),
        }

    # ---- Run full Gate D.1 retrieval across 2 encoders x 3 budget regimes (fixed_4_raw, fixed_4_diverse, adaptive_4_to_12) ----
    arms_results: dict[str, Any] = {}
    traces: dict[str, Any] = {}

    for profile in ("openclip", "384"):
        q_scores_map = {r["q"]: r["scores"] for r in enc_data[profile]["rows"]}
        aux_scores_map = enc_data[profile]["aux_scores"]

        for mode in ("fixed4_raw", "fixed4_diverse", "adaptive_d1", "adaptive_d1_single_obs"):
            use_multi_obs = (mode != "adaptive_d1_single_obs")
            arm_name = f"d1/{profile}/{mode}"
            arm_rows: list[dict[str, Any]] = []
            query_latencies_ms: list[float] = []
            vlm_evals_total = 0

            for q in queries:
                tq0 = time.perf_counter()
                qid = q["query_id"]
                parsed = parse_query(q["query"])
                scope_vids = set(q.get("scope_videos", clips.keys()))
                sim_vec = q_scores_map[qid]["soft_mask"]
                # Rank scoped non-background observations by soft_mask + tight average (preserves full visual signal!)
                sim_tight = q_scores_map[qid]["tight"]
                comb_sim = [0.5 * sim_vec[i] + 0.5 * sim_tight[i] for i in range(len(obs))]
                ranked_all = sorted(
                    [i for i, o in enumerate(obs) if o["vid"] in scope_vids and not o["is_scene_background"] and not _is_child_component(i)],
                    key=lambda i: -comb_sim[i],
                )

                confirmed: list[dict[str, Any]] = []
                review_only: list[dict[str, Any]] = []
                q_vlm_counter = [0]

                # ---- Branch 1: Grounded Spatial Queries (Section 5) ----
                if parsed.complexity == "spatial" and parsed.spatial_relation:
                    subj_cat = parsed.spatial_relation["subject"]
                    anch_cat = parsed.spatial_relation["anchor"]
                    rel_name = parsed.spatial_relation["relation"]
                    subj_sim = aux_scores_map.get(f"a {subj_cat}", {}).get("soft_mask", comb_sim)
                    anch_sim = aux_scores_map.get(f"a {anch_cat}", {}).get("soft_mask", comb_sim)
                    subj_aliases = set(CATEGORY_SYNONYMS.get(subj_cat, (subj_cat,)))
                    anch_aliases = set(CATEGORY_SYNONYMS.get(anch_cat, (anch_cat,)))

                    # Collect geometrically verified (subject, anchor) pairs first!
                    geom_pairs: list[tuple[float, int, int, dict[str, Any]]] = []
                    for sid in ranked_all:
                        so = obs[sid]
                        if not so["quality"]["can_resolve_category"] or so["sam"] < 0.50 or so["fraction"] < 0.50:
                            continue
                        same_f = by_vf[(so["vid"], int(so["frame"]))]
                        fw, fh = _frame_dims(so["vid"], int(so["frame"]))
                        other_boxes = [z["extended_box"] for z in same_f if int(z["id"]) != sid and not z["is_scene_background"]]
                        for ao in same_f:
                            aid = int(ao["id"])
                            if aid == sid or ao["is_scene_background"]:
                                continue
                            # Do not pair a parent with its own interior component or duplicate
                            if any(int(c["other_id"]) == aid for c in assoc[sid]["interior_components"] + assoc[sid]["attached_top_components"] + assoc[sid]["duplicate_fragments"]):
                                continue
                            if any(int(c["other_id"]) == sid for c in assoc[aid]["interior_components"] + assoc[aid]["attached_top_components"] + assoc[aid]["duplicate_fragments"]):
                                continue
                            gres = evaluate_grounded_spatial_relation(
                                so["extended_box"], ao["extended_box"], rel_name,
                                frame_w=fw, frame_h=fh, other_boxes=other_boxes,
                            )
                            if gres["status"] != "verified":
                                continue
                            # Priority score combining subject embedding, anchor embedding, query embedding, & alias match
                            s_bonus = 0.08 if so["label"].lower() in subj_aliases else 0.0
                            a_bonus = 0.08 if ao["label"].lower() in anch_aliases else 0.0
                            p_rank = 0.40 * subj_sim[sid] + 0.35 * anch_sim[aid] + 0.25 * comb_sim[sid] + s_bonus + a_bonus + 0.05 * gres["score"]
                            geom_pairs.append((p_rank, sid, aid, gres))

                    geom_pairs.sort(key=lambda x: -x[0])
                    budget_lim = 4 if mode.startswith("fixed4") else 12
                    seen_pair_tracks: set[tuple[str, str]] = set()
                    confirmed_subj_tracks: set[str] = set()
                    confirmed_subj_obs: set[int] = set()
                    checked = 0
                    for p_rank, sid, aid, gres in geom_pairs:
                        s_tid = obs_to_tid.get(sid, str(sid))
                        pt_key = (s_tid, obs_to_tid.get(aid, str(aid)))
                        # Never emit duplicate confirmed observations for the same subject observation or already-confirmed subject track!
                        if sid in confirmed_subj_obs:
                            continue
                        if mode != "fixed4_raw" and (pt_key in seen_pair_tracks or s_tid in confirmed_subj_tracks):
                            continue
                        if checked >= budget_lim:
                            break
                        seen_pair_tracks.add(pt_key)
                        checked += 1

                        so, ao = obs[sid], obs[aid]
                        # 1. Verify anchor identity (comp_mask + soft_mask only — zero wasted tight call)
                        a_vs = score_mask_pair(f"Find a {anch_cat}", aid, count_ref=q_vlm_counter)
                        a_sc = max(float(a_vs["comp_mask"]), float(a_vs["soft_mask"]))
                        anchor_ok = (a_sc > 0.50) or (ao["label"].lower() in anch_aliases and ao["conf"] >= 0.30)
                        if not anchor_ok:
                            continue

                        # 2. Verify subject identity (VLM on comp/soft mask OR high-conf exact detector category match)
                        s_vs = score_mask_pair(f"Find a {subj_cat}", sid, count_ref=q_vlm_counter)
                        s_sc = max(float(s_vs["comp_mask"]), float(s_vs["soft_mask"]))
                        subj_ok = (s_sc > 0.50) or (so["label"].lower() in subj_aliases and so["conf"] >= 0.30)
                        if not subj_ok:
                            continue

                        # 3. Verify grounded pair-union crop for the full spatial relationship
                        pair_img = _pair_union_soft_crop(out_dir, so, ao, by_vf[(so["vid"], int(so["frame"]))])
                        pair_sc = score_vlm(q["query"], f"pair:{sid}:{aid}:{qid}", pair_img, count_ref=q_vlm_counter)
                        # Confirm when EITHER pair_sc > 0.50 OR (subject VLM >= 0.90 and anchor verified and geometry >= 0.85)
                        pair_ok = (pair_sc > 0.50) or (s_sc >= 0.90 and anchor_ok and gres["score"] >= 0.85)
                        if pair_ok:
                            confirmed_subj_tracks.add(s_tid)
                            confirmed_subj_obs.add(sid)
                            confirmed.append({
                                "id": sid, "vid": so["vid"], "t": so["t"], "frame": int(so["frame"]),
                                "source": so["source"], "box": so["extended_box"], "label": subj_cat,
                                "rank_score": round(p_rank, 5),
                                "spatial_provenance": {
                                    "relation": rel_name, "anchor_obs_id": aid, "anchor_box": ao["extended_box"],
                                    "anchor_vlm": round(a_sc, 5), "subject_vlm": round(s_sc, 5),
                                    "pair_vlm": round(pair_sc, 5), "pair_confirmed": True,
                                    "geometry_status": gres["status"], "geometry_score": gres["score"],
                                    "diagnostics": gres["diagnostics"],
                                },
                                "evidence_provenance": {"mode": "grounded_spatial", "track_id": s_tid},
                            })
                            if mode in ("adaptive_d1", "adaptive_d1_single_obs") and len(confirmed) >= 2 and checked >= 4:
                                break
                        else:
                            review_only.append({
                                "id": sid, "vid": so["vid"], "t": so["t"], "box": so["extended_box"],
                                "uncertainty_reason": f"spatial_pair_unconfirmed(subj={s_sc:.3f},anch={a_sc:.3f},pair={pair_sc:.3f})",
                            })

                # ---- Branch 2: Grounded Temporal Queries (Section 6) ----
                elif parsed.complexity == "temporal" and parsed.temporal_intent:
                    req_ev = parsed.temporal_intent
                    req_cat = parsed.target_category or ""
                    cat_aliases = set(CATEGORY_SYNONYMS.get(req_cat, (req_cat,)))
                    ev_candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
                    for tr in tracks:
                        if tr["video_id"] not in scope_vids:
                            continue
                        for ev in tr.get("events", []):
                            if ev["event"] == req_ev:
                                oid = int(ev["obs_id"])
                                o = obs[oid]
                                if _is_child_component(oid) or not o["quality"]["can_resolve_category"] or o["sam"] < 0.50 or o["fraction"] < 0.50:
                                    continue
                                cat_sim = aux_scores_map.get(f"a {req_cat}", {}).get("soft_mask", comb_sim)[oid]
                                score_ev = 0.55 * cat_sim + 0.45 * comb_sim[oid]
                                ev_candidates.append((score_ev, ev, tr))
                    ev_candidates.sort(key=lambda x: -x[0])

                    for score_ev, ev, tr in ev_candidates[: (4 if mode.startswith("fixed4") else 12)]:
                        oid = int(ev["obs_id"])
                        o = obs[oid]
                        # Verify object category on the exact transition observation (comp_mask + soft_mask only)
                        cat_vs = score_mask_pair(f"Find a {req_cat}", oid, count_ref=q_vlm_counter)
                        cat_vlm = max(float(cat_vs["comp_mask"]), float(cat_vs["soft_mask"]))
                        cat_ok = (cat_vlm > 0.50) or (o["label"].lower() in cat_aliases and o["conf"] >= 0.30)
                        if not cat_ok:
                            review_only.append({
                                "id": oid, "vid": o["vid"], "t": o["t"], "box": o["extended_box"],
                                "uncertainty_reason": f"temporal_event_found_but_category_vlm_low({cat_vlm:.3f})",
                            })
                            continue

                        sp_prov = None
                        if parsed.spatial_relation:
                            anch_cat = parsed.spatial_relation["anchor"]
                            rel_name = parsed.spatial_relation["relation"]
                            anch_aliases = set(CATEGORY_SYNONYMS.get(anch_cat, (anch_cat,)))
                            same_f = by_vf[(o["vid"], int(o["frame"]))]
                            fw, fh = _frame_dims(o["vid"], int(o["frame"]))
                            other_boxes = [z["extended_box"] for z in same_f if int(z["id"]) != oid and not z["is_scene_background"]]
                            for ao in same_f:
                                aid = int(ao["id"])
                                if aid == oid or ao["is_scene_background"]:
                                    continue
                                gres = evaluate_grounded_spatial_relation(
                                    o["extended_box"], ao["extended_box"], rel_name,
                                    frame_w=fw, frame_h=fh, other_boxes=other_boxes,
                                )
                                if gres["status"] != "verified":
                                    continue
                                a_sc = score_vlm(
                                    f"Find a {anch_cat}",
                                    f"obs:{aid}:soft",
                                    _load_img_verified(out_dir, aid, "soft_mask", ao["hashes"]["soft_mask"]),
                                    count_ref=q_vlm_counter,
                                )
                                if a_sc > 0.50 or (ao["label"].lower() in anch_aliases and ao["conf"] >= 0.30):
                                    sp_prov = {
                                        "relation": rel_name, "anchor_obs_id": aid, "anchor_box": ao["extended_box"],
                                        "anchor_vlm": round(a_sc, 5), "geometry_status": gres["status"],
                                        "geometry_score": gres["score"], "diagnostics": gres["diagnostics"],
                                    }
                                    break
                            if sp_prov is None:
                                continue

                        confirmed.append({
                            "id": oid, "vid": o["vid"], "t": o["t"], "frame": int(o["frame"]),
                            "source": o["source"], "box": o["extended_box"], "label": req_cat,
                            "rank_score": round(score_ev, 5),
                            "temporal_provenance": ev,
                            "spatial_provenance": sp_prov,
                            "evidence_provenance": {
                                "mode": "grounded_temporal", "track_id": tr["track_id"],
                                "category_vlm": round(cat_vlm, 5), "gap_warnings": tr["gap_warnings"],
                            },
                        })

                # ---- Branch 3: Category / Attribute / Distinctive-Feature / OCR Queries ----
                else:
                    eligible: set[int] = set()
                    ocr_meta: dict[int, tuple[str | None, list[int]]] = {}
                    for i in ranked_all:
                        o = obs[i]
                        q_info = o["quality"]
                        if not q_info["can_resolve_category"] or o["sam"] < 0.50 or o["fraction"] < 0.50:
                            continue
                        if parsed.requires_fine_detail and not q_info["can_resolve_small_marking"]:
                            # General color-agnostic rule: allow smaller crops (e.g., distant 32x76 bottle w/ colored cap)
                            # ONLY when an attached component exists OR the query asks strictly for a color-resolvable
                            # attribute without tiny markings (sticker/zipper/stripe/logo/illustration) or OCR!
                            color_only_attr = (
                                q_info["can_resolve_color"]
                                and bool(parsed.primary_colors)
                                and not parsed.requires_ocr
                                and not parsed.markings
                            )
                            if not (o["has_attached_component"] or color_only_attr):
                                continue
                        if parsed.requires_ocr:
                            txt, src_ids = _track_corroborated_ocr(i, feats, obs_to_track) if use_multi_obs else (feats[i].get("corroborated_text"), [i])
                            if not _ocr_matches(txt, parsed.ocr_terms):
                                continue
                            ocr_meta[i] = (txt, src_ids)
                        if parsed.primary_colors and not _color_eligible(feats[i], parsed.primary_colors):
                            continue
                        eligible.add(i)

                    # Stage 1 shortlist selection (fixed4_raw vs fixed4_diverse vs adaptive staged 4 -> 12!)
                    if mode == "fixed4_raw":
                        shortlist = [i for i in ranked_all if i in eligible][:4]
                    elif mode == "fixed4_diverse":
                        shortlist = select_adaptive_diverse_shortlist(ranked_all, obs_to_tid, eligible, stage1_budget=4, max_budget=4, stage1_confirmed=True)
                    else:
                        stage1 = select_adaptive_diverse_shortlist(ranked_all, obs_to_tid, eligible, stage1_budget=4, max_budget=12, stage1_confirmed=True)
                        shortlist = list(stage1)

                    def _eval_candidates(cids: list[int]) -> list[dict[str, Any]]:
                        hits: list[dict[str, Any]] = []
                        for cid in cids:
                            o = obs[cid]
                            vscores = score_mask_pair(q["query"], cid, count_ref=q_vlm_counter)
                            ok, basis = passes_dual_view(q["query"], vscores, parsed, feats[cid], cid, count_ref=q_vlm_counter)
                            if ok:
                                txt, src_ids = ocr_meta.get(cid, (feats[cid].get("corroborated_text"), [cid]))
                                tr = obs_to_track.get(cid)
                                hits.append({
                                    "id": cid, "vid": o["vid"], "t": o["t"], "frame": int(o["frame"]),
                                    "source": o["source"], "box": o["extended_box"],
                                    "label": parsed.target_category or o["label"],
                                    "rank_score": round(comb_sim[cid], 5),
                                    "verified_ocr": txt,
                                    "visual_confirmation": True,
                                    "evidence_provenance": {
                                        "mode": "dual_view_component_preserving",
                                        "verification_basis": basis,
                                        "vlm_comp_mask": round(float(vscores["comp_mask"]), 5),
                                        "vlm_soft_mask": round(float(vscores["soft_mask"]), 5),
                                        "vlm_tight": (round(float(vscores["tight"]), 5) if vscores["tight"] is not None else None),
                                        "vlm_illus": (round(float(vscores["illus_vlm"]), 5) if vscores["illus_vlm"] is not None else None),
                                        "ocr_source_obs_ids": src_ids if parsed.requires_ocr else [],
                                        "attached_components": assoc[cid]["attached_top_components"],
                                        "interior_components": assoc[cid]["interior_components"],
                                        "track_id": tr["track_id"] if tr else None,
                                        "track_members": tr["member_ids"] if tr else [cid],
                                    },
                                })
                            else:
                                review_only.append({
                                    "id": cid, "vid": o["vid"], "t": o["t"], "box": o["extended_box"],
                                    "vlm_comp_mask": round(float(vscores["comp_mask"]), 5),
                                    "vlm_soft_mask": round(float(vscores["soft_mask"]), 5),
                                    "vlm_tight": (round(float(vscores["tight"]), 5) if vscores["tight"] is not None else None),
                                    "uncertainty_reason": basis,
                                })
                        return hits

                    confirmed = _eval_candidates(shortlist)
                    # Stage 2 Adaptive Escalation (ONLY when Stage 1 yields 0 confirmations!)
                    # Explores additional distinct tracks AND (when multi-obs enabled) a corroborating sibling frame of top tracks
                    if not confirmed and mode in ("adaptive_d1", "adaptive_d1_single_obs"):
                        stage2_full = select_adaptive_diverse_shortlist(ranked_all, obs_to_tid, eligible, stage1_budget=4, max_budget=12, stage1_confirmed=False)
                        extra = [i for i in stage2_full if i not in shortlist]
                        if use_multi_obs:
                            # Also check 1 corroborating observation from each of the top-3 Stage-1 tracks
                            for s1_id in shortlist[:3]:
                                tr_s1 = obs_to_track.get(s1_id)
                                if tr_s1:
                                    for sib in tr_s1["member_ids"]:
                                        if sib != s1_id and sib in eligible and sib not in shortlist and sib not in extra:
                                            extra.append(sib)
                                            break
                        for cid in extra:
                            new_hits = _eval_candidates([cid])
                            if new_hits:
                                confirmed.extend(new_hits)
                                break  # Bounded early exit once a verified track is recovered!

                q_vlm_calls = q_vlm_counter[0]

                # Sort confirmed hits by (rank_score desc, obs_id asc) and take top 5
                confirmed.sort(key=lambda x: (-x["rank_score"], x["id"]))
                top5_confirmed = confirmed[:5]
                assessed = [assess_candidate(q, c) for c in top5_confirmed]
                product_out = classify_product_outcome(
                    confirmed_candidates=assessed,
                    review_candidates=review_only[:3],
                )

                q_ms = (time.perf_counter() - tq0) * 1000.0
                query_latencies_ms.append(q_ms)
                vlm_evals_total += q_vlm_calls

                arm_rows.append({
                    "query": qid,
                    "query_text": q["query"],
                    "capability": q["capability"],
                    "positive": bool(q["present"]),
                    "pred": assessed,
                    "product_outcome": product_out["product_outcome"],
                    "review_mode_count": product_out["review_mode_count"],
                    "review_mode_candidates": product_out["review_mode_candidates"],
                    "vlm_calls": q_vlm_calls,
                    "query_ms": round(q_ms, 2),
                })

            # Aggregate metrics for this arm
            pos = [r for r in arm_rows if r["positive"]]
            neg = [r for r in arm_rows if not r["positive"]]
            agg: dict[str, Any] = {
                "positive_total": len(pos),
                "negative_total": len(neg),
                "joint1": sum(bool(r["pred"]) and r["pred"][0]["joint"] for r in pos),
                "joint5": sum(any(c["joint"] for c in r["pred"][:5]) for r in pos),
                "localized1": sum(bool(r["pred"]) and r["pred"][0]["localized"] for r in pos),
                "attribute1": sum(bool(r["pred"]) and r["pred"][0]["attribute"] is True for r in pos),
                "attribute_total": sum(1 for r in pos if r["capability"] in ("attribute", "distinctive_feature", "ocr")),
                "spatial1": sum(bool(r["pred"]) and r["pred"][0]["relation"] is True for r in pos),
                "spatial_total": sum(1 for r in pos if r["capability"] == "spatial"),
                "action1": sum(bool(r["pred"]) and r["pred"][0]["action"] is True for r in pos),
                "action_total": sum(1 for r in pos if r["capability"] == "temporal"),
                "abstain_positive": sum(not r["pred"] for r in pos),
                "review_mode_positive_abstained": sum((not r["pred"]) and r["review_mode_count"] > 0 for r in pos),
                "negative_rejected": sum(not r["pred"] for r in neg),
                "negative_false_accepts": sum(bool(r["pred"]) for r in neg),
                "time_wrong_object": sum(bool(r["pred"]) and r["pred"][0]["time"] and not r["pred"][0]["localized"] for r in pos),
                "all_returned_joint": sum(c["joint"] for r in pos for c in r["pred"]),
                "all_returned_incomplete": sum((not c["joint"]) for r in pos for c in r["pred"]),
                "vlm_calls_total": vlm_evals_total,
                "median_query_ms": round(statistics.median(query_latencies_ms), 2),
                "mean_query_ms": round(statistics.mean(query_latencies_ms), 2),
            }
            arms_results[arm_name] = agg
            traces[arm_name] = arm_rows
            print(
                f"[D1:{split}] {arm_name:32s} -> Joint@1={agg['joint1']}/{agg['positive_total']} "
                f"Joint@5={agg['joint5']}/{agg['positive_total']} Attr={agg['attribute1']}/{agg['attribute_total']} "
                f"Spatial={agg['spatial1']}/{agg['spatial_total']} Action={agg['action1']}/{agg['action_total']} "
                f"NegRej={agg['negative_rejected']}/{agg['negative_total']} WrongBox={agg['time_wrong_object']} "
                f"Incomplete={agg['all_returned_incomplete']} VLMCalls={agg['vlm_calls_total']}",
                flush=True,
            )

    # Candidate localization coverage ceiling (diagnostic only, never earns credit)
    loc_coverage = 0
    for q in queries:
        if not q["present"]:
            continue
        scope_vids = set(q.get("scope_videos", clips.keys()))
        found = False
        for o in obs:
            if o["vid"] not in scope_vids or o["is_scene_background"]:
                continue
            fr = clips[o["vid"]]["frames_gt"][int(o["frame"])]
            oid_gt, _ = localize(o["extended_box"], fr["objects"])
            ivs = q.get("relevant_intervals", [])
            t_ok = o["vid"] in q["target_videos"] and (
                not ivs or any(z["video_id"] == o["vid"] and z["start_seconds"] <= o["t"] < z["end_seconds"] for z in ivs)
            )
            if oid_gt in q["target_object_ids"] and t_ok:
                found = True
                break
        if found:
            loc_coverage += 1

    # Deterministic reverse-order VLM replay verification across up to 24 real query/observation views
    replay_diffs: list[float] = []
    for r_prompt, r_ck, r_img, r_orig in reversed(replay_pool):
        r_val = float(vlm.score(r_prompt, [r_img])[0])
        replay_diffs.append(abs(r_val - r_orig))
    replay_max_diff = max(replay_diffs) if replay_diffs else 0.0
    replay_exact = sum(1 for d in replay_diffs if d <= 1e-5)

    torch.cuda.synchronize()
    vlm_peak_mib = torch.cuda.max_memory_allocated() / 2**20
    vlm.unload()

    benchmark = {
        "split": split,
        "manifest": str(_dataset_paths(split)[0]),
        "candidate_localization_coverage": f"{loc_coverage}/{sum(1 for q in queries if q['present'])}",
        "vlm_load_seconds": round(vlm_load_s, 3),
        "vlm_peak_mib": round(vlm_peak_mib, 2),
        "vlm_unique_calls": len(vlm_cache),
        "vlm_median_call_ms": round(statistics.median(vlm_call_ms), 2) if vlm_call_ms else 0.0,
        "replay_verification": {
            "pairs_checked": len(replay_diffs),
            "exact_matches_1e5": replay_exact,
            "max_abs_diff": round(replay_max_diff, 8),
            "passed": bool(len(replay_diffs) > 0 and replay_max_diff <= 1e-5),
        },
        "masking_ablation": masking_ablation,
        "metrics": arms_results,
        "traces": traces,
    }
    _write_json(out_dir / "benchmark_d1.json", benchmark)
    return benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate D.1 Retrieval Recovery Pipeline")
    ap.add_argument("--split", choices=["dev", "gen"], required=True)
    ap.add_argument("--stage", choices=["all", "propose", "regions", "features", "encode", "verify"], default="all")
    args = ap.parse_args()

    if args.stage in ("all", "propose"):
        stage_propose(args.split)
    if args.stage in ("all", "regions"):
        stage_regions(args.split)
    if args.stage in ("all", "features"):
        stage_features(args.split)
    if args.stage in ("all", "encode"):
        stage_encode_and_track(args.split)
    if args.stage in ("all", "verify"):
        stage_verify_and_evaluate(args.split)


if __name__ == "__main__":
    main()
