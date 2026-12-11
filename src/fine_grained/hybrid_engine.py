"""Hybrid Fine-Grained CCTV Retrieval Engine (Sections 4, 11, 12, 13).

Combines:
1. Object-centric indexed observations (category, colors, components, markings, OCR, spatial, temporal, appearance).
2. Frame-level + tile fallback retrieval safeguard (objects missed by detector remain retrievable!).
3. On-demand deeper localization (open-vocab detector + ROI crop) when fast index lacks strong matches.
4. Fast single-pass query-conditioned VLM logit verification (Qwen3-VL Yes/No logit, ~100ms/candidate).
5. Reference-image retrieval (DINOv2 appearance + geometric local feature verification via LightGlue/ALIKED or SIFT).
6. Explicit calibrated outcome labels (strong_match, possible_match, partial_match,
   insufficient_visual_detail, no_reliable_match) — never masquerading raw cosine scores as probabilities.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from src.eval_lab.adapters.attributes_ocr import OpenCVAttributeAdapter, PaddleOCRWorkerAdapter
from src.eval_lab.metrics import bbox_iou
from src.eval_lab.quality import assess_observation_quality
from src.fine_grained.gpu_manager import GPUResourceManager, get_gpu_manager
from src.fine_grained.observation_store import IndexedObservation, ObservationStore
from src.fine_grained.query_parser import CATEGORY_SYNONYMS, ParsedQuery, parse_query
from src.fine_grained.spatial_temporal import (
    analyze_track_history,
    evaluate_carrying_co_motion,
    paired_motion_samples,
    extract_frame_spatial_relations,
)


def _fuzzy_ocr_match(target_term: str, ocr_text: str) -> float:
    """Normalized [0, 1] fuzzy text match using rapidfuzz when installed, else exact/Levenshtein."""
    t = " ".join(target_term.lower().split())
    o = " ".join(ocr_text.lower().split())
    if not t or not o:
        return 0.0
    if t in o:
        return 1.0
    try:
        from rapidfuzz import fuzz
        return float(fuzz.partial_ratio(t, o)) / 100.0
    except Exception:
        from src.eval_lab.metrics import levenshtein_distance
        # Sliding word-window match
        t_words = t.split()
        o_words = o.split()
        best = 0.0
        for i in range(max(1, len(o_words) - len(t_words) + 1)):
            seg = " ".join(o_words[i : i + len(t_words)])
            d = levenshtein_distance(t, seg)
            best = max(best, max(0.0, 1.0 - d / float(max(len(t), len(seg), 1))))
        return best


def _category_compatible(obs_cat: str, parsed: ParsedQuery) -> tuple[bool, float]:
    if not parsed.target_category:
        return True, 0.5
    oc = obs_cat.strip().lower()
    if oc == parsed.target_category:
        return True, 1.0
    aliases = {a.lower() for a in parsed.category_aliases}
    if oc in aliases or any(a in oc or oc in a for a in aliases if len(a) >= 4):
        return True, 0.90
    # Soft family compatibility: book <-> notebook <-> textbook, bag <-> backpack <-> handbag
    soft_groups = [
        {"book", "notebook", "textbook"},
        {"backpack", "handbag", "bag", "suitcase"},
        {"phone", "cell phone", "smartphone"},
        {"charger", "power bank"},
    ]
    for grp in soft_groups:
        if oc in grp and parsed.target_category in grp:
            return True, 0.60
    return False, 0.0


def _score_attributes(obs: dict[str, Any], parsed: ParsedQuery) -> tuple[float, list[str], list[str], bool]:
    """Compare parsed attribute requirements against structured observation attributes.

    Returns (score_0_1, matched_evidence, contradictions, detail_insufficient).
    """
    attrs = obs.get("attributes") or {}
    qual = obs.get("quality") or {}
    matched: list[str] = []
    contradictions: list[str] = []
    detail_insufficient = False

    if not parsed.primary_colors and not parsed.part_attributes and not parsed.markings:
        return 0.5, matched, contradictions, False

    obs_prim = str(attrs.get("primary_color", "unknown")).lower()
    obs_sec = [str(c).lower() for c in attrs.get("secondary_colors", [])]
    obs_parts = " ".join(
        [str(x) for x in attrs.get("components", [])]
        + [str(x) for x in attrs.get("markings", [])]
        + [str(attrs.get("pattern", "")), str(attrs.get("raw_description", ""))]
    ).lower()

    checks = 0
    hits = 0.0

    # Primary color check
    if parsed.primary_colors:
        checks += 1
        if obs_prim == "unknown" or not qual.get("can_resolve_color", True):
            detail_insufficient = True
        elif any(c == obs_prim for c in parsed.primary_colors):
            hits += 1.0
            matched.append(f"primary_color={obs_prim}")
        elif any(c in obs_sec for c in parsed.primary_colors):
            hits += 0.65
            matched.append(f"secondary_color_hit={obs_sec}")
        else:
            # Explicit contradiction (e.g., yellow laptop vs black/silver laptop)
            # Treat black/gray/silver softly only when illumination is poor
            low_light = "low_illumination" in qual.get("limiting_factors", [])
            if low_light and obs_prim in {"black", "gray"}:
                detail_insufficient = True
            else:
                contradictions.append(f"color_mismatch(requested={parsed.primary_colors}, observed={obs_prim})")

    # Part-specific colors & markings
    for pa in parsed.part_attributes:
        checks += 1
        col, part = pa["color"], pa["part"]
        if not qual.get("can_resolve_small_marking", True):
            detail_insufficient = True
            continue
        if (col in obs_parts and any(tok in obs_parts for tok in (part, part.rstrip("s"), "top", "cap", "zipper", "sticker", "stripe", "trim", "case"))) or (
            col in obs_sec and part in {"cap", "lid", "zipper", "stripes", "stripe", "sticker"}
        ):
            hits += 1.0
            matched.append(f"part_attribute={pa['phrase']}")
        else:
            contradictions.append(f"missing_part_attribute({pa['phrase']})")

    for mk in parsed.markings:
        # Skip if already counted as part_attribute phrase
        if any(mk == pa["phrase"] for pa in parsed.part_attributes):
            continue
        checks += 1
        if not qual.get("can_resolve_small_marking", True):
            detail_insufficient = True
            continue
        tokens = [w for w in mk.split() if len(w) >= 3]
        if any(t in obs_parts for t in tokens):
            hits += 1.0
            matched.append(f"marking={mk}")
        else:
            contradictions.append(f"unconfirmed_marking({mk})")

    score = (hits / float(checks)) if checks > 0 else 0.5
    return round(score, 4), matched, contradictions, detail_insufficient


def _score_ocr(obs: dict[str, Any], parsed: ParsedQuery) -> tuple[float, list[str], list[str], bool]:
    if not parsed.ocr_terms:
        return 0.0, [], [], False
    qual = obs.get("quality") or {}
    raw_ocr = obs.get("ocr_flat_text", "")
    vlm_text = " ".join(str(t) for t in (obs.get("attributes") or {}).get("visible_text", []))
    combined = f"{raw_ocr} {vlm_text}".strip()

    if not combined and not qual.get("can_resolve_text", True):
        return 0.0, [], [], True

    matched: list[str] = []
    contradictions: list[str] = []
    best_scores: list[float] = []
    for term in parsed.ocr_terms:
        s = _fuzzy_ocr_match(term, combined)
        best_scores.append(s)
        if s >= 0.78:
            matched.append(f"ocr_match('{term}' -> '{combined[:60]}', score={s:.2f})")
        else:
            contradictions.append(f"ocr_missing('{term}')")
    avg = float(np.mean(best_scores)) if best_scores else 0.0
    return round(avg, 4), matched, contradictions, False


def _score_spatial(obs: dict[str, Any], parsed: ParsedQuery) -> tuple[float, list[str], list[str]]:
    if not parsed.spatial_relation:
        return 0.0, [], []
    req_rel = parsed.spatial_relation["relation"]
    req_anchor = parsed.spatial_relation["anchor"]
    anchor_aliases = set(CATEGORY_SYNONYMS.get(req_anchor, (req_anchor,))) | {req_anchor}
    for rel in obs.get("spatial_relations", []):
        anc = str(rel.get("anchor_category", "")).lower()
        rname = str(rel.get("relation", "")).lower()
        rel_ok = (rname == req_rel) or (req_rel == "near" and rname in {"beside", "on", "underneath", "near"})
        anc_ok = anc in anchor_aliases or any(a in anc or anc in a for a in anchor_aliases if len(a) >= 4)
        if rel_ok and anc_ok:
            return float(rel.get("score", 0.8)), [f"spatial_grounded({obs['category']} {rname} {anc})"], []
    return 0.0, [], [f"spatial_unconfirmed({req_rel} {req_anchor})"]


def _score_temporal(obs: dict[str, Any], track_history: dict[str, Any] | None, parsed: ParsedQuery) -> tuple[float, list[str], list[str]]:
    if not parsed.temporal_intent:
        return 0.0, [], []
    if not track_history:
        return 0.0, [], [f"no_track_history_for({parsed.temporal_intent})"]
    intent = parsed.temporal_intent
    t = float(obs["timestamp_s"])
    if intent == "first_appeared":
        first_s = float(track_history.get("first_seen_s", 0.0))
        if abs(t - first_s) <= 2.5:
            return 1.0, [f"first_seen_at={first_s:.2f}s"], []
        return 0.2, [], []
    if intent == "last_appeared":
        last_s = float(track_history.get("last_seen_s", 0.0))
        if abs(t - last_s) <= 2.5:
            return 1.0, [f"last_seen_at={last_s:.2f}s"], []
        return 0.2, [], []

    for ev in track_history.get("events", []):
        et = ev.get("event_type", "")
        match_type = (
            (intent == "moved" and et == "moved")
            or (intent == "placed" and et in {"placed", "appeared"})
            or (intent == "picked_up" and et in {"picked_up", "disappeared"})
        )
        if match_type and (float(ev["start_seconds"]) - 1.5 <= t <= float(ev["end_seconds"]) + 1.5):
            return float(ev.get("confidence", 0.85)), [
                f"temporal_event({et}: {ev['start_seconds']:.1f}-{ev['end_seconds']:.1f}s)"
            ], []
    return 0.0, [], [f"temporal_event_not_observed({intent})"]


class HybridCCTVRetrievalEngine:
    """End-to-end object-centric + frame-fallback indexer and fine-grained retrieval engine."""

    def __init__(
        self,
        store: ObservationStore,
        *,
        detector: Any,
        embedder: Any,
        appearance_encoder: Any | None = None,
        attribute_extractor: Any | None = None,
        ocr_engine: Any | None = None,
        reranker: Any | None = None,
        local_matcher: Any | None = None,
        deep_detector: Any | None = None,
        artifacts_root: Path | None = None,
        gpu_manager: GPUResourceManager | None = None,
    ) -> None:
        self.store = store
        self.detector = detector
        self.embedder = embedder
        self.appearance_encoder = appearance_encoder
        self.attribute_extractor = attribute_extractor or OpenCVAttributeAdapter()
        self.ocr_engine = ocr_engine
        self.reranker = reranker
        self.local_matcher = local_matcher
        self.deep_detector = deep_detector
        self.gpu_manager = gpu_manager or get_gpu_manager()
        self.artifacts_root = artifacts_root or (self.store.db_path.parent / "crops_and_frames")
        self.artifacts_root.mkdir(parents=True, exist_ok=True)

    def _acquire_adapter(self, role: str, adapter: Any, estimated_vram_mb: float) -> Any:
        """Route model loading & LRU VRAM eviction through GPUResourceManager (Section 12)."""
        if adapter is None or self.gpu_manager is None or not hasattr(adapter, "load"):
            return adapter
        model_key = f"{role}:{getattr(adapter, 'model_id', type(adapter).__name__)}"

        def _loader(_device: str) -> Any:
            if hasattr(adapter, "device"):
                adapter.device = _device
            adapter.load()
            return adapter

        def _unloader(handle: Any) -> None:
            if hasattr(handle, "unload"):
                handle.unload()

        return self.gpu_manager.acquire(
            model_key,
            _loader,
            estimated_vram_mb=estimated_vram_mb,
            unload_fn=_unloader,
        )

    def index_video(
        self,
        video_path: str | Path,
        *,
        video_id: str,
        camera_id: str,
        sample_every_seconds: float = 1.0,
        prompts: Sequence[str] | None = None,
        conf_threshold: float = 0.22,
        enable_tiles: bool = True,
        enable_ocr: bool = True,
        max_frames: int = 120,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Extract sampled frames, detect & track objects, score quality, embed, extract attributes & OCR."""
        t0 = time.perf_counter()
        vpath = Path(video_path).resolve(strict=True)
        with vpath.open("rb") as stream:
            source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected_sha256 and source_sha != expected_sha256:
            raise ValueError("Source digest mismatch")
        if not video_id or Path(video_id).name != video_id or video_id in {".", ".."}:
            raise ValueError("Invalid recording ID")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {vpath}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_s = (frame_count / fps) if (frame_count > 0 and fps > 0) else 0.0
        step_frames = max(1, int(round(fps * sample_every_seconds)))

        vid_dir = self.artifacts_root / video_id
        vid_dir.mkdir(parents=True, exist_ok=True)

        # Ensure routine detector and embedder are managed by the VRAM lifecycle governor
        self._acquire_adapter("detector", self.detector, estimated_vram_mb=250.0)
        self._acquire_adapter("embedder", self.embedder, estimated_vram_mb=700.0)
        if self.appearance_encoder is not None:
            self._acquire_adapter("appearance", self.appearance_encoder, estimated_vram_mb=250.0)

        # Lightweight IoU + category tracker for frame-sampled observations
        active_tracks: list[dict[str, Any]] = []
        next_track_id = 1
        all_obs: list[IndexedObservation] = []
        ocr_queue: list[tuple[str, np.ndarray]] = []
        sampled_frames_meta: list[tuple[int, float, Path, np.ndarray]] = []

        frame_idx = 0
        sampled = 0
        while sampled < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % step_frames == 0:
                ts = frame_idx / fps
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                fpath = vid_dir / f"frame_{frame_idx:06d}.jpg"
                if not fpath.exists():
                    cv2.imwrite(str(fpath), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                sampled_frames_meta.append((frame_idx, ts, fpath, rgb))
                sampled += 1
            frame_idx += 1
        cap.release()
        if expected_sha256:
            from src.playback_timing import verify_observation_path
            if not sampled or not frame_count or frame_idx < frame_count - step_frames + 1:
                raise ValueError("Incomplete sampling")
            verify_observation_path(vpath, {i: t for i, t, _, _ in sampled_frames_meta})
        if duration_s <= 0.0 and sampled_frames_meta:
            duration_s = sampled_frames_meta[-1][1] + sample_every_seconds

        # 1. Frame-level + 2x2 tile fallback embeddings (Critical Recall Safeguard, Section 11)
        frame_images: list[Image.Image] = []
        frame_records: list[dict[str, Any]] = []
        for fidx, ts, fpath, rgb in sampled_frames_meta:
            h, w = rgb.shape[:2]
            frame_images.append(Image.fromarray(rgb))
            frame_records.append({
                "frame_id": f"{video_id}::f{fidx}::full",
                "frame_idx": fidx, "ts": ts, "path": str(fpath), "tile_id": "full", "bbox": [0.0, 0.0, float(w), float(h)],
            })
            if enable_tiles:
                # 2x2 overlapping tiles (60% width/height) preserve small objects missed by detector
                tw, th = int(w * 0.60), int(h * 0.60)
                coords = [
                    ("t00", 0, 0, tw, th),
                    ("t01", w - tw, 0, w, th),
                    ("t10", 0, h - th, tw, h),
                    ("t11", w - tw, h - th, w, h),
                ]
                for tid, x1, y1, x2, y2 in coords:
                    frame_images.append(Image.fromarray(rgb[y1:y2, x1:x2]))
                    frame_records.append({
                        "frame_id": f"{video_id}::f{fidx}::{tid}",
                        "frame_idx": fidx, "ts": ts, "path": str(fpath), "tile_id": tid,
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    })

        if frame_images:
            frame_vecs = self.embedder.encode_images(frame_images)
            for rec, vec in zip(frame_records, frame_vecs):
                self.store.upsert_frame_embedding(
                    frame_id=rec["frame_id"], camera_id=camera_id, video_id=video_id,
                    source_sha256=source_sha, source_video_path=str(vpath),
                    frame_idx=rec["frame_idx"], timestamp_s=rec["ts"], duration_s=duration_s,
                    frame_path=rec["path"], tile_id=rec["tile_id"], tile_bbox_xyxy=rec["bbox"],
                    semantic_model=self.embedder.model_id, semantic_vec=vec,
                )

        # 2. Object detection, tracking, quality scoring, crop saving & deterministic attributes
        crop_pils: list[Image.Image] = []
        for fidx, ts, fpath, rgb in sampled_frames_meta:
            h, w = rgb.shape[:2]
            dets = self.detector.detect(rgb, prompts=prompts, conf_threshold=conf_threshold)
            frame_obs_dicts: list[dict[str, Any]] = []
            frame_obs_objs: list[IndexedObservation] = []

            for di, det in enumerate(dets):
                x1 = max(0, int(math.floor(det.bbox_xyxy[0])))
                y1 = max(0, int(math.floor(det.bbox_xyxy[1])))
                x2 = min(w, int(math.ceil(det.bbox_xyxy[2])))
                y2 = min(h, int(math.ceil(det.bbox_xyxy[3])))
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue

                # Match to active track via category + IoU/proximity
                best_tr = None
                best_score = 0.0
                for tr in active_tracks:
                    if ts <= tr["last_ts"] or ts - tr["last_ts"] > max(4.0, sample_every_seconds * 4.0):
                        continue
                    if tr["category"].lower() != det.label.lower():
                        continue
                    iou = bbox_iou(tr["bbox"], det.bbox_xyxy)
                    # Also allow smooth movement matching within 35% of frame width
                    cx0 = 0.5 * (tr["bbox"][0] + tr["bbox"][2])
                    cy0 = 0.5 * (tr["bbox"][1] + tr["bbox"][3])
                    cx1 = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
                    cy1 = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
                    dist_norm = math.hypot(cx1 - cx0, cy1 - cy0) / max(w, h)
                    assoc = max(iou, max(0.0, 0.6 - dist_norm * 2.2))
                    if assoc > best_score and (iou >= 0.25 or dist_norm <= 0.22):
                        best_score = assoc
                        best_tr = tr
                if best_tr is not None:
                    tid = best_tr["track_id"]
                    best_tr["bbox"] = det.bbox_xyxy
                    best_tr["last_ts"] = ts
                else:
                    tid = next_track_id
                    next_track_id += 1
                    active_tracks.append({"track_id": tid, "category": det.label, "bbox": det.bbox_xyxy, "last_ts": ts})

                crop_rgb = rgb[y1:y2, x1:x2]
                obs_id = f"{video_id}::f{fidx}::d{di}"
                cpath = vid_dir / f"crop_f{fidx:06d}_d{di:02d}.png"
                cv2.imwrite(str(cpath), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))

                clipped = (x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2)
                max_ov = max(
                    (bbox_iou(det.bbox_xyxy, other.bbox_xyxy) for oi, other in enumerate(dets) if oi != di),
                    default=0.0,
                )
                qual = assess_observation_quality(crop_rgb, bbox_clipped_to_edge=clipped, overlap_with_other_boxes=max_ov)
                attrs = self.attribute_extractor.extract(crop_rgb, category_hint=det.label, observation_id=obs_id)

                obs = IndexedObservation(
                    observation_id=obs_id,
                    camera_id=camera_id,
                    video_id=video_id,
                    source_sha256=source_sha,
                    source_video_path=str(vpath),
                    frame_idx=fidx,
                    timestamp_s=ts,
                    duration_s=duration_s,
                    track_id=tid,
                    category=det.label.lower(),
                    detector_confidence=det.confidence,
                    detector_model=det.source_model,
                    bbox_xyxy=[float(x1), float(y1), float(x2), float(y2)],
                    crop_path=str(cpath),
                    quality=qual.to_dict(),
                    attributes=attrs.to_dict(),
                    semantic_model=self.embedder.model_id,
                    appearance_model=self.appearance_encoder.model_id if self.appearance_encoder else "",
                )
                frame_obs_objs.append(obs)
                frame_obs_dicts.append({"observation_id": obs_id, "category": obs.category, "bbox_xyxy": obs.bbox_xyxy})
                crop_pils.append(Image.fromarray(crop_rgb))
                if enable_ocr and qual.can_resolve_text:
                    ocr_queue.append((obs_id, crop_rgb))

            # Grounded spatial relations within this frame
            rels = extract_frame_spatial_relations(frame_obs_dicts, frame_width=w, frame_height=h)
            rel_by_subj: dict[str, list[dict[str, Any]]] = {}
            for r in rels:
                rel_by_subj.setdefault(r["subject_obs_id"], []).append(r)
            for obs in frame_obs_objs:
                obs.spatial_relations = rel_by_subj.get(obs.observation_id, [])
                all_obs.append(obs)

        # 3. Batch encode crops (semantic + appearance embeddings)
        if all_obs:
            sem_vecs = self.embedder.encode_images(crop_pils)
            app_vecs = self.appearance_encoder.encode_crops(crop_pils) if self.appearance_encoder else None
            for i, obs in enumerate(all_obs):
                obs.semantic_embedding = sem_vecs[i].tolist()
                if app_vecs is not None:
                    obs.appearance_embedding = app_vecs[i].tolist()

        # 4. Run OCR selectively on best-quality representative observations per track (avoiding redundant OCR on every frame!)
        if enable_ocr and self.ocr_engine is not None and ocr_queue:
            obs_by_id = {o.observation_id: o for o in all_obs}
            # Pick top-2 sharpest crops per track_id for OCR, then propagate track-verified text with provenance
            by_track: dict[int, list[tuple[float, str, np.ndarray]]] = {}
            for oid, crop in ocr_queue:
                o = obs_by_id[oid]
                by_track.setdefault(o.track_id, []).append((float(o.quality.get("overall_score", 0.0)), oid, crop))
            selected_ocr: list[tuple[str, np.ndarray]] = []
            for tid, items in by_track.items():
                items.sort(key=lambda x: -x[0])
                for _, oid, crop in items[:2]:
                    selected_ocr.append((oid, crop))
            if hasattr(self.ocr_engine, "recognize_batch"):
                ocr_map = self.ocr_engine.recognize_batch(selected_ocr)
            else:
                ocr_map = {oid: self.ocr_engine.recognize(crop, observation_id=oid) for oid, crop in selected_ocr}
            track_ocr_consensus: dict[int, list[dict[str, Any]]] = {}
            for oid, spans in ocr_map.items():
                if spans:
                    tid = obs_by_id[oid].track_id
                    track_ocr_consensus.setdefault(tid, []).extend([s.to_dict() for s in spans])
            for obs in all_obs:
                if obs.track_id in track_ocr_consensus:
                    obs.ocr_spans = track_ocr_consensus[obs.track_id]

        # 5. Persist all observations and track histories
        by_track_obs: dict[int, list[dict[str, Any]]] = {}
        for obs in all_obs:
            self.store.upsert_observation(obs)
            by_track_obs.setdefault(obs.track_id, []).append(obs.to_dict())

        for tid, tlist in by_track_obs.items():
            hist = analyze_track_history(
                tlist, video_duration_s=duration_s, video_id=video_id, camera_id=camera_id,
                sample_interval_s=sample_every_seconds,
            )
            self.store.upsert_track_history(hist)

        return {
            "video_id": video_id,
            "camera_id": camera_id,
            "source_sha256": source_sha,
            "frames_sampled": len(sampled_frames_meta),
            "observations_indexed": len(all_obs),
            "tracks_indexed": len(by_track_obs),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }

    def search_text(
        self,
        query: str,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        limit: int = 10,
        window_seconds: float = 4.0,
        use_reranker: bool = True,
        rerank_top_k: int = 5,
        enable_deep_fallback: bool = True,
    ) -> dict[str, Any]:
        """Execute multi-channel hybrid natural-language retrieval with calibrated uncertainty."""
        t0 = time.perf_counter()
        parsed = parse_query(query)
        self._acquire_adapter("embedder", self.embedder, estimated_vram_mb=700.0)
        q_vec = self.embedder.encode_texts([parsed.normalized_query])[0]

        obs_rows = self.store.load_observations(
            camera_ids=camera_ids,
            video_ids=video_ids,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
        frame_rows = self.store.load_frames(
            camera_ids=camera_ids,
            video_ids=video_ids,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
        histories = self.store.load_track_histories(video_ids=sorted({o["video_id"] for o in obs_rows}))

        # Pre-index same-frame person bounding boxes for grounded carrying co-motion checks
        paired = paired_motion_samples(obs_rows) if parsed.action_intent == "carrying" else set()
        frame_persons: dict[tuple[str, int], list[list[float]]] = {}
        for o in obs_rows:
            if str(o.get("category", "")).lower() == "person":
                frame_persons.setdefault((o["video_id"], int(o["frame_idx"])), []).append(o["bbox_xyxy"])

        # ---- Channel A: Object-centric multi-evidence scoring ----
        window_buckets: dict[tuple[str, str, int], dict[str, Any]] = {}

        def _register_candidate(
            vid: str, cam: str, sha: str, vpath: str, dur: float, ts: float,
            cand_record: dict[str, Any],
        ) -> None:
            b = int(math.floor(ts / window_seconds))
            key = (vid, cam, b)
            a = b * window_seconds
            end = min((b + 1) * window_seconds, max(dur, ts + 0.5))
            if key not in window_buckets or cand_record["composite_score"] > window_buckets[key]["composite_score"]:
                window_buckets[key] = {
                    "video_id": vid,
                    "camera_id": cam,
                    "source_sha256": sha,
                    "source_video_path": vpath,
                    "start_seconds": round(a, 3),
                    "end_seconds": round(end, 3),
                    "best_timestamp_s": round(ts, 3),
                    **cand_record,
                }

        for obs in obs_rows:
            # Product scope (Section 5.7): portable physical objects only; person boxes serve strictly as spatial/co-motion context
            if str(obs.get("category", "")).lower() == "person":
                continue
            vec = obs["semantic_vec"]
            sem_sim = float(np.dot(q_vec, vec)) if vec is not None else 0.0
            sig_prob = float(self.embedder.sigmoid_score(np.array([sem_sim]))[0]) if hasattr(self.embedder, "sigmoid_score") else None

            cat_ok, cat_sc = _category_compatible(obs["category"], parsed)
            attr_sc, attr_hits, attr_contras, attr_insuff = _score_attributes(obs, parsed)
            ocr_sc, ocr_hits, ocr_contras, ocr_insuff = _score_ocr(obs, parsed)
            sp_sc, sp_hits, sp_contras = _score_spatial(obs, parsed)
            hist = histories.get(f"{obs['video_id']}::t{obs['track_id']}")
            tm_sc, tm_hits, tm_contras = _score_temporal(obs, hist, parsed)
            co_status = "not_applicable"
            co_hits: list[str] = []
            co_contras: list[str] = []
            if parsed.action_intent == "carrying" and str(obs.get("category", "")).lower() != "person":
                pboxes = frame_persons.get((obs["video_id"], int(obs["frame_idx"])), [])
                co_status, _co_sc, co_hits, co_contras = evaluate_carrying_co_motion(
                    obs["bbox_xyxy"], hist, pboxes, paired_motion=obs["observation_id"] in paired
                )

            # Build transparent evidence breakdown (Section 11)
            evidence_hits = list(attr_hits) + list(ocr_hits) + list(sp_hits) + list(tm_hits) + list(co_hits)
            contradictions = list(attr_contras) + list(ocr_contras) + list(sp_contras) + list(tm_contras) + list(co_contras)
            if parsed.target_category and not cat_ok:
                contradictions.append(f"category_mismatch(requested={parsed.target_category}, observed={obs['category']})")

            # Multi-channel weighted composite score (kept strictly separate from calibrated confidence)
            sem_norm = max(0.0, min(1.0, (sem_sim - 0.12) / 0.28)) if sig_prob is None else sig_prob
            score = 0.35 * sem_norm + 0.25 * cat_sc
            if parsed.requires_ocr:
                score = 0.20 * sem_norm + 0.15 * cat_sc + 0.50 * ocr_sc + 0.15 * attr_sc
            elif parsed.spatial_relation:
                score = 0.22 * sem_norm + 0.18 * cat_sc + 0.45 * sp_sc + 0.15 * attr_sc
            elif parsed.temporal_intent:
                score = 0.20 * sem_norm + 0.20 * cat_sc + 0.45 * tm_sc + 0.15 * attr_sc
            elif parsed.requires_fine_detail:
                score = 0.28 * sem_norm + 0.22 * cat_sc + 0.50 * attr_sc
            else:
                score = 0.50 * sem_norm + 0.50 * cat_sc

            # Grounded carrying co-motion ranking adjustment (Section 4.7)
            if co_status == "co_motion_verified":
                score = min(1.0, score + 0.08)

            # Hard penalty on verified contradictions
            if parsed.target_category and not cat_ok:
                score *= 0.25
            if contradictions and not (attr_insuff or ocr_insuff):
                score *= max(0.20, 1.0 - 0.35 * len(contradictions))

            _register_candidate(
                obs["video_id"], obs["camera_id"], obs["source_sha256"], obs["source_video_path"],
                obs["duration_s"], obs["timestamp_s"],
                {
                    "source_channel": "object_observation",
                    "observation_id": obs["observation_id"],
                    "track_id": obs["track_id"],
                    "category": obs["category"],
                    "detector_confidence": round(float(obs.get("detector_confidence", 0.0)), 4),
                    "co_motion_status": co_status,
                    "bbox_xyxy": obs["bbox_xyxy"],
                    "crop_path": obs["crop_path"],
                    "quality": obs["quality"],
                    "composite_score": round(score, 5),
                    "channels": {
                        "semantic_cosine": round(sem_sim, 5),
                        "semantic_sigmoid": round(sig_prob, 5) if sig_prob is not None else None,
                        "category_score": round(cat_sc, 4),
                        "attribute_score": round(attr_sc, 4),
                        "ocr_score": round(ocr_sc, 4),
                        "spatial_score": round(sp_sc, 4),
                        "temporal_score": round(tm_sc, 4),
                        "vlm_rerank_score": None,
                    },
                    "evidence_hits": evidence_hits,
                    "contradictions": contradictions,
                    "detail_insufficient": bool(attr_insuff or ocr_insuff),
                    "track_history": hist,
                },
            )

        # ---- Channel B: Frame-level + tile fallback (Recall Safeguard for detector-missed objects!) ----
        frame_candidates: list[tuple[float, dict[str, Any]]] = []
        for fr in frame_rows:
            vec = fr["semantic_vec"]
            if vec is None:
                continue
            sim = float(np.dot(q_vec, vec))
            frame_candidates.append((sim, fr))
        frame_candidates.sort(key=lambda x: -x[0])

        for sim, fr in frame_candidates[: max(20, limit * 3)]:
            sig_prob = float(self.embedder.sigmoid_score(np.array([sim]))[0]) if hasattr(self.embedder, "sigmoid_score") else None
            sem_norm = max(0.0, min(1.0, (sim - 0.14) / 0.26)) if sig_prob is None else sig_prob
            # Frame-level fallback scores conservatively below verified multi-channel object matches
            fb_score = round(0.55 * sem_norm, 5)
            key = (fr["video_id"], fr["camera_id"], int(math.floor(fr["timestamp_s"] / window_seconds)))
            if key not in window_buckets or fb_score > window_buckets[key]["composite_score"]:
                _register_candidate(
                    fr["video_id"], fr["camera_id"], fr["source_sha256"], fr["source_video_path"],
                    fr["duration_s"], fr["timestamp_s"],
                    {
                        "source_channel": f"frame_fallback:{fr['tile_id']}",
                        "observation_id": fr["frame_id"],
                        "track_id": None,
                        "category": parsed.target_category or "unlocalized_frame",
                        "bbox_xyxy": fr["tile_bbox_xyxy"],
                        "crop_path": fr["frame_path"],
                        "quality": {"quality_tier": "frame_fallback"},
                        "composite_score": fb_score,
                        "channels": {
                            "semantic_cosine": round(sim, 5),
                            "semantic_sigmoid": round(sig_prob, 5) if sig_prob is not None else None,
                            "category_score": 0.0,
                            "attribute_score": 0.0,
                            "ocr_score": 0.0,
                            "spatial_score": 0.0,
                            "temporal_score": 0.0,
                            "vlm_rerank_score": None,
                        },
                        "evidence_hits": ["frame_level_recall_fallback"],
                        "contradictions": [],
                        "detail_insufficient": False,
                        "track_history": None,
                    },
                )

        ranked = sorted(window_buckets.values(), key=lambda x: -x["composite_score"])[: max(limit, rerank_top_k)]

        # ---- Channel C: On-demand deep open-vocab localization when only frame fallbacks exist ----
        if enable_deep_fallback and self.deep_detector is not None and ranked:
            top_has_obj = any(r["source_channel"] == "object_observation" and r["composite_score"] >= 0.48 for r in ranked[:3])
            if not top_has_obj and parsed.target_category:
                self._acquire_adapter("deep_detector", self.deep_detector, estimated_vram_mb=2100.0)
                for cand in ranked[:3]:
                    if cand["source_channel"].startswith("frame_fallback"):
                        fpath = Path(cand["crop_path"])
                        if fpath.is_file():
                            bgr = cv2.imread(str(fpath))
                            if bgr is not None:
                                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                                deep_dets = self.deep_detector.detect(
                                    rgb, prompts=[parsed.normalized_query, parsed.target_category], conf_threshold=0.22
                                )
                                if deep_dets:
                                    best_d = max(deep_dets, key=lambda d: d.confidence)
                                    cand["bbox_xyxy"] = [round(float(v), 2) for v in best_d.bbox_xyxy]
                                    cand["category"] = best_d.label.lower()
                                    cand["channels"]["category_score"] = round(float(best_d.confidence), 4)
                                    cand["evidence_hits"].append(
                                        f"on_demand_localized({best_d.source_model}:{best_d.label}@{best_d.confidence:.2f})"
                                    )
                                    cand["composite_score"] = round(min(0.95, cand["composite_score"] + 0.32 * best_d.confidence), 5)

        # ---- Channel D: Fast single-pass VLM cross-modal reranking on top-K shortlisted candidates ----
        if use_reranker and self.reranker is not None and ranked:
            shortlist = ranked[:rerank_top_k]
            imgs: list[Image.Image] = []
            valid_idx: list[int] = []
            for idx, cand in enumerate(shortlist):
                p = Path(cand["crop_path"])
                if p.is_file():
                    im = Image.open(p).convert("RGB")
                    # For frame_fallback tiles, crop the tile region so the VLM sees enlarged detail
                    if cand["source_channel"].startswith("frame_fallback") and cand["bbox_xyxy"]:
                        x1, y1, x2, y2 = [int(v) for v in cand["bbox_xyxy"]]
                        if x2 - x1 >= 32 and y2 - y1 >= 32 and (x2 - x1 < im.width or y2 - y1 < im.height):
                            im = im.crop((max(0, x1), max(0, y1), min(im.width, x2), min(im.height, y2)))
                    imgs.append(im)
                    valid_idx.append(idx)
            if imgs:
                self._acquire_adapter("reranker", self.reranker, estimated_vram_mb=4400.0)
                vlm_scores = self.reranker.score(parsed.raw_query, imgs)
                for idx, vsc in zip(valid_idx, vlm_scores):
                    cand = shortlist[idx]
                    cand["channels"]["vlm_rerank_score"] = round(float(vsc), 5)
                    # Blend VLM single-pass verification into ranking without discarding grounded OCR/spatial/temporal proofs
                    if parsed.requires_ocr and cand["channels"]["ocr_score"] >= 0.80:
                        cand["composite_score"] = round(0.65 * cand["composite_score"] + 0.35 * vsc, 5)
                    elif parsed.spatial_relation and cand["channels"]["spatial_score"] >= 0.65:
                        cand["composite_score"] = round(0.65 * cand["composite_score"] + 0.35 * vsc, 5)
                    elif parsed.temporal_intent and cand["channels"]["temporal_score"] >= 0.65:
                        cand["composite_score"] = round(0.65 * cand["composite_score"] + 0.35 * vsc, 5)
                    else:
                        cand["composite_score"] = round(0.45 * cand["composite_score"] + 0.55 * vsc, 5)
                ranked.sort(key=lambda x: -x["composite_score"])

        # ---- Calibrated Outcome & Uncertainty Classification (Section 4.8) ----
        final_results: list[dict[str, Any]] = []
        for cand in ranked[:limit]:
            ch = cand["channels"]
            vlm = ch["vlm_rerank_score"]
            sem = ch["semantic_cosine"]
            contras = cand["contradictions"]
            insuff = cand["detail_insufficient"]

            # Strict, honest decision rules (never presenting cosine as calibrated probability)
            co_stat = str(cand.get("co_motion_status", "not_applicable"))
            hist_obs_count = int((cand.get("track_history") or {}).get("observation_count", 0))
            det_conf = float(cand.get("detector_confidence", 0.0))
            if any(c.startswith("stationary_object_contradicts_carrying") for c in contras):
                # Observable multi-second stationary trajectory cannot be overridden by a single-frame VLM logit or blur
                outcome = "partial_match" if ch["category_score"] >= 0.60 else "no_reliable_match"
            elif (parsed.action_intent == "carrying" and parsed.target_category
                  and cand["source_channel"] == "object_observation" and ch["category_score"] <= 0.60):
                # A related category and a nearby person cannot establish the requested object.
                outcome = "partial_match" if ch["category_score"] else "no_reliable_match"
            elif (
                parsed.action_intent == "carrying"
                and cand["source_channel"] == "object_observation"
                and co_stat in {"unobservable_brief_track", "unobservable_no_track"}
                and hist_obs_count < 2
            ):
                # Section 4.7: do not invent carrying movement from a single isolated low-confidence frame
                if det_conf >= 0.35 and vlm is not None and vlm >= 0.78 and not contras:
                    outcome = "possible_match"
                else:
                    outcome = "partial_match" if ch["category_score"] >= 0.60 else "no_reliable_match"
            elif parsed.requires_ocr and ch["ocr_score"] < 0.72:
                if insuff:
                    outcome = "insufficient_visual_detail"
                elif ch["category_score"] >= 0.60:
                    outcome = "partial_match"
                else:
                    outcome = "no_reliable_match"
            elif parsed.spatial_relation and ch["spatial_score"] < 0.50:
                outcome = "partial_match" if ch["category_score"] >= 0.60 and (vlm is None or vlm >= 0.55) else "no_reliable_match"
            elif parsed.temporal_intent and ch["temporal_score"] < 0.50:
                outcome = "partial_match" if ch["category_score"] >= 0.60 else "no_reliable_match"
            elif contras and not insuff:
                if any(c.startswith("category_mismatch") for c in contras):
                    outcome = "no_reliable_match"
                elif vlm is not None and vlm >= 0.78:
                    # VLM visually verified the attribute even if deterministic HSV missed it
                    outcome = "strong_match" if cand["composite_score"] >= 0.68 else "possible_match"
                elif ch["category_score"] >= 0.60 and (vlm is None or vlm >= 0.35):
                    outcome = "partial_match"
                else:
                    outcome = "no_reliable_match"
            elif insuff and parsed.requires_fine_detail and (vlm is None or vlm < 0.72):
                outcome = "insufficient_visual_detail"
            elif vlm is not None:
                if vlm >= 0.72 and cand["composite_score"] >= 0.56:
                    outcome = "strong_match"
                elif vlm >= 0.45 and cand["composite_score"] >= 0.42:
                    outcome = "possible_match"
                elif ch["ocr_score"] >= 0.85 or ch["spatial_score"] >= 0.75 or ch["temporal_score"] >= 0.75:
                    outcome = "strong_match"
                else:
                    outcome = "no_reliable_match"
            else:
                # Without VLM reranker, require stronger multi-channel agreement
                if cand["composite_score"] >= 0.68 and sem >= 0.20:
                    outcome = "strong_match"
                elif cand["composite_score"] >= 0.52 and sem >= 0.18:
                    outcome = "possible_match"
                else:
                    outcome = "no_reliable_match"

            cand["match_outcome"] = outcome
            cand["accepted"] = outcome in {"strong_match", "possible_match"}
            final_results.append(cand)

        accepted = [r for r in final_results if r["accepted"]]
        if any(r["match_outcome"] == "strong_match" for r in accepted):
            overall_status = "strong_match"
        elif accepted:
            overall_status = "possible_match"
        elif any(r["match_outcome"] == "insufficient_visual_detail" for r in final_results):
            overall_status = "insufficient_visual_detail"
        elif any(r["match_outcome"] == "partial_match" for r in final_results):
            overall_status = "partial_match"
        else:
            overall_status = "no_reliable_match"

        return {
            "query": query,
            "parsed_query": parsed.to_dict(),
            "overall_outcome": overall_status,
            "accepted_count": len(accepted),
            "accepted_results": accepted,
            "all_candidates": final_results,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "disclaimer": (
                "Similarity and reranker values are uncalibrated ranking signals, not probabilities. "
                "Object identity and visual matches remain investigative hypotheses requiring human inspection of original footage."
            ),
        }

    def search_reference_image(
        self,
        reference_image_rgb: np.ndarray,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        limit: int = 10,
        verify_top_k: int = 8,
    ) -> dict[str, Any]:
        """Retrieve visually similar historical observations from a user-uploaded reference photo (Section 4.5).

        Combines DINOv2 appearance similarity + semantic embedding similarity + geometric
        local feature verification (LightGlue/ALIKED or SIFT RANSAC) to separate identical-category
        distractors differing only by stickers, logos, or cover designs.
        """
        t0 = time.perf_counter()
        ref_pil = Image.fromarray(reference_image_rgb).convert("RGB")
        self._acquire_adapter("embedder", self.embedder, estimated_vram_mb=700.0)
        ref_sem = self.embedder.encode_images([ref_pil])[0]
        if self.appearance_encoder is not None:
            self._acquire_adapter("appearance", self.appearance_encoder, estimated_vram_mb=250.0)
        ref_app = self.appearance_encoder.encode_crops([ref_pil])[0] if self.appearance_encoder else None
        ref_attrs = OpenCVAttributeAdapter().extract(reference_image_rgb, observation_id="reference_query")

        obs_rows = self.store.load_observations(camera_ids=camera_ids, video_ids=video_ids)
        scored: list[dict[str, Any]] = []
        for obs in obs_rows:
            sem_sim = float(np.dot(ref_sem, obs["semantic_vec"])) if obs["semantic_vec"] is not None else 0.0
            app_sim = (
                float(np.dot(ref_app, obs["appearance_vec"]))
                if (ref_app is not None and obs["appearance_vec"] is not None)
                else sem_sim
            )
            color_bonus = 0.08 if (
                ref_attrs.primary_color != "unknown"
                and str((obs.get("attributes") or {}).get("primary_color", "")).lower() == ref_attrs.primary_color
            ) else 0.0
            base_score = 0.55 * app_sim + 0.37 * sem_sim + color_bonus
            scored.append({
                "video_id": obs["video_id"],
                "camera_id": obs["camera_id"],
                "source_sha256": obs["source_sha256"],
                "source_video_path": obs["source_video_path"],
                "observation_id": obs["observation_id"],
                "track_id": obs["track_id"],
                "timestamp_s": obs["timestamp_s"],
                "category": obs["category"],
                "bbox_xyxy": obs["bbox_xyxy"],
                "crop_path": obs["crop_path"],
                "quality": obs["quality"],
                "channels": {
                    "appearance_cosine": round(app_sim, 5),
                    "semantic_cosine": round(sem_sim, 5),
                    "color_bonus": round(color_bonus, 4),
                    "local_match": None,
                },
                "composite_score": round(base_score, 5),
            })

        # Deduplicate to best observation per (video_id, track_id) before expensive geometric matching
        by_track: dict[tuple[str, int], dict[str, Any]] = {}
        for row in scored:
            tk = (row["video_id"], int(row["track_id"]))
            if tk not in by_track or row["composite_score"] > by_track[tk]["composite_score"]:
                by_track[tk] = row
        candidates = sorted(by_track.values(), key=lambda x: -x["composite_score"])[: max(limit, verify_top_k)]

        if self.local_matcher is not None:
            for cand in candidates[:verify_top_k]:
                cpath = Path(cand["crop_path"])
                if not cpath.is_file():
                    continue
                bgr = cv2.imread(str(cpath))
                if bgr is None:
                    continue
                crop_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                lm = self.local_matcher.match(reference_image_rgb, crop_rgb)
                cand["channels"]["local_match"] = lm.to_dict()
                # Geometric correspondence strongly boosts true instance matches over plain distractors
                cand["composite_score"] = round(
                    0.45 * cand["composite_score"] + 0.55 * lm.score + (0.15 if lm.geometric_verified else 0.0),
                    5,
                )
            candidates.sort(key=lambda x: -x["composite_score"])

        results = candidates[:limit]
        for cand in results:
            lm = cand["channels"]["local_match"]
            app_sim = cand["channels"]["appearance_cosine"]
            if lm and lm["geometric_verified"] and app_sim >= 0.52:
                cand["match_outcome"] = "strong_match"
            elif app_sim >= 0.72 or (lm and lm["num_inliers"] >= 8 and app_sim >= 0.45):
                cand["match_outcome"] = "possible_match"
            elif app_sim >= 0.58:
                cand["match_outcome"] = "partial_match"
            else:
                cand["match_outcome"] = "no_reliable_match"
            cand["accepted"] = cand["match_outcome"] in {"strong_match", "possible_match"}

        accepted = [r for r in results if r["accepted"]]
        overall = (
            "strong_match" if any(r["match_outcome"] == "strong_match" for r in accepted)
            else "possible_match" if accepted
            else "no_reliable_match"
        )
        return {
            "overall_outcome": overall,
            "accepted_count": len(accepted),
            "accepted_results": accepted,
            "all_candidates": results,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "disclaimer": (
                "Reference-image matches represent visual similarity hypotheses, not guaranteed physical identity. "
                "Human review of original footage is required before drawing conclusions."
            ),
        }
