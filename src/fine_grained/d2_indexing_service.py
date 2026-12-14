"""Reusable Gate D.2 Persistent Indexing Service.

Transitions the validated Gate D.1 research stack into a clean, retry-safe, idempotent
application indexing service supporting PostgreSQL (``0013_d2_siglip768_assoc``
with 768-dim pgvector HNSW) and SQLite WAL:

  1. Verified SHA-256 original recording decode & timestamp sampling
  2. Dual open-vocabulary localization (OmDet-Turbo + Grounding DINO Tiny) with NMS
  3. SAM 2.1 Tiny component-preserving segmentation + hierarchical object-feature association
  4. Auditable tight / component-preserving / soft-halo views persisted with SHA-256 digests
  5. Versioned SigLIP 2 Base 384 (768-dim) embeddings for objects + full-frame/2x2 tile safeguard
  6. Multi-observation track linking + temporal component corroboration + selective RAFT Small flow
  7. Representative-observation PP-OCRv6 Small with content-addressed ``mask_hash`` caching
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import hashlib
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from src.eval_lab.quality import assess_observation_quality
from src.fine_grained.d2_models import (
    D2_PRIMARY_PROMPTS,
    D2_UNFAMILIAR_PROMPTS,
    GATE_D2_STACK_VERSION,
    GateD2ModelPool,
    SIGLIP2_384_VERSION,
)
from src.fine_grained.evidence_association import (
    associate_frame_observations,
    box_iou,
    build_multi_observation_tracks,
    build_observation_views,
    corroborate_temporal_components,
    evaluate_grounded_spatial_relation,
    evaluate_temporal_state_transition,
    extract_component_preserving_attributes,
)
from src.fine_grained.observation_store import IndexedObservation

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dedup_nms(
    proposals: Sequence[dict[str, Any]],
    *,
    iou_threshold: float = 0.65,
    max_per_frame: int = 24,
    preserve_order: bool = True,
) -> list[dict[str, Any]]:
    ordered = list(proposals) if preserve_order else sorted(proposals, key=lambda d: -float(d["conf"]))
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        if any(box_iou(cand["box"], prev["box"]) > iou_threshold for prev in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_per_frame:
            break
    return kept


def _tile_boxes(w: int, h: int, overlap: float = 0.15) -> list[tuple[str, list[int]]]:
    """Generate full-frame + 2x2 overlapping spatial tiles for mandatory recall safeguard."""
    mx, my = int(w * (0.5 + overlap * 0.5)), int(h * (0.5 + overlap * 0.5))
    ox, oy = int(w * (0.5 - overlap * 0.5)), int(h * (0.5 - overlap * 0.5))
    return [
        ("full", [0, 0, w, h]),
        ("tl", [0, 0, mx, my]),
        ("tr", [ox, 0, w, my]),
        ("bl", [0, oy, mx, h]),
        ("br", [ox, oy, w, h]),
    ]


class ContentAddressedOCRCache:
    """Thread-safe bounded content-addressed OCR cache keyed by component-mask SHA-256."""

    def __init__(self, cache_path: Path | None = None, *, max_entries: int = 4096) -> None:
        self.cache_path = cache_path
        self.max_entries = int(max_entries)
        self._lock = threading.Lock()
        self._data: OrderedDict[str, str] = OrderedDict()
        self.hits = 0
        self.misses = 0
        if cache_path and cache_path.is_file():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in list(raw.items())[-self.max_entries :]:
                        self._data[str(k)] = str(v)
            except Exception:
                pass

    def get(self, key: str) -> str | None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key]
            self.misses += 1
            return None

    def put(self, key: str, text: str) -> None:
        with self._lock:
            self._data[key] = text
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def flush(self) -> None:
        if not self.cache_path:
            return
        with self._lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(self._data)), encoding="utf-8")
            tmp.replace(self.cache_path)


class GateD2IndexingService:
    """Production-ready persistent indexing service for Gate D.2 fine-grained CCTV retrieval."""

    def __init__(
        self,
        store: Any,
        models: GateD2ModelPool,
        *,
        artifacts_root: Path | None = None,
        detector_mode: str = "dual",
        enable_representative_ocr: bool = True,
        enable_raft: bool = True,
        unload_after_index: bool = True,
    ) -> None:
        self.store = store
        self.models = models
        self.artifacts_root = Path(
            artifacts_root
            or getattr(getattr(store, "db_path", None), "parent", None)
            or Path("outputs/fine_grained")
        )
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.detector_mode = detector_mode  # "dual" (OmDet + GDINO) or "omdet_only"
        self.enable_representative_ocr = bool(enable_representative_ocr)
        self.enable_raft = bool(enable_raft)
        self.unload_after_index = bool(unload_after_index)
        self.ocr_cache = ContentAddressedOCRCache(self.artifacts_root / "d2_ocr_cache.json")

    def _sample_video_frames(
        self,
        video_path: Path,
        *,
        sample_every_seconds: float,
        max_frames: int,
    ) -> tuple[list[dict[str, Any]], float, float, int, int]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open recording for decoding: {video_path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(fps) or fps <= 0.1:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = max(1, int(round(fps * float(sample_every_seconds))))
            sampled: list[dict[str, Any]] = []
            idx = 0
            last_w, last_h = 0, 0
            while len(sampled) < max_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                if idx % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    last_h, last_w = rgb.shape[:2]
                    # Use presentation timestamp from decoder when finite, fallback to idx/fps
                    pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    ts = (idx / fps) if idx == 0 else (pos_ms / 1000.0 if pos_ms > 0 else idx / fps)
                    sampled.append({"frame_idx": idx, "timestamp_s": round(float(ts), 4), "rgb": rgb})
                idx += 1
            duration_s = float(total_frames) / fps if total_frames > 0 else (idx / fps if idx > 0 else 0.0)
            return sampled, fps, round(duration_s, 4), last_w, last_h
        finally:
            cap.release()

    def _decode_single_frame_pair(self, video_path: Path, frame_idx: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Decode exact consecutive frames (f, f+1) sequentially to avoid H.264/fMP4 keyframe seek drift."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        try:
            target = max(0, int(frame_idx))
            for _ in range(target):
                if not cap.grab():
                    return None
            ok1, bgr1 = cap.read()
            ok2, bgr2 = cap.read()
            if not (ok1 and ok2 and bgr1 is not None and bgr2 is not None):
                return None
            return cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB), cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    def index_video(
        self,
        video_path: str | Path,
        *,
        video_id: str,
        camera_id: str,
        sample_every_seconds: float = 2.0,
        enable_tiles: bool = True,
        enable_ocr: bool = True,
        max_frames: int = 120,
        expected_sha256: str | None = None,
        representative_ocr_only: bool | None = None,
        bypass_ocr_cache: bool = False,
    ) -> dict[str, Any]:
        """Idempotently index a video into persistent PostgreSQL/SQLite observations, frames, and tracks."""
        t_start = time.perf_counter()
        vpath = Path(video_path).resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Video file missing: {vpath}")
        actual_sha = _sha256_file(vpath)
        if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
            raise ValueError(f"Source SHA-256 mismatch for {video_id}: expected {expected_sha256}, got {actual_sha}")

        use_rep_ocr = self.enable_representative_ocr if representative_ocr_only is None else bool(representative_ocr_only)
        stage_timings: dict[str, float] = {}

        # ---- Stage 0: Decode sampled frames ----
        t0 = time.perf_counter()
        frames, fps, duration_s, frame_w, frame_h = self._sample_video_frames(
            vpath, sample_every_seconds=sample_every_seconds, max_frames=max_frames
        )
        stage_timings["decode_s"] = round(time.perf_counter() - t0, 4)
        if not frames:
            return {
                "status": "empty",
                "video_id": video_id,
                "camera_id": camera_id,
                "source_sha256": actual_sha,
                "frames_sampled": 0,
                "observations_indexed": 0,
                "frame_tiles_indexed": 0,
                "tracks_indexed": 0,
                "stack_version": GATE_D2_STACK_VERSION,
            }

        vid_dir = self.artifacts_root / "d2_crops" / video_id
        vid_dir.mkdir(parents=True, exist_ok=True)
        frame_rgb_by_idx: dict[int, np.ndarray] = {}
        frame_path_by_idx: dict[int, str] = {}
        for fr in frames:
            fidx = int(fr["frame_idx"])
            frame_rgb_by_idx[fidx] = fr["rgb"]
            fpath = vid_dir / f"frame_{fidx}.png"
            Image.fromarray(fr["rgb"]).save(fpath)
            frame_path_by_idx[fidx] = str(fpath)

        # ---- Stage 1: Open-Vocabulary Detection (OmDet-Turbo + Grounding DINO Tiny) ----
        t0 = time.perf_counter()
        omdet = self.models.detector_primary()
        gdino = self.models.detector_specialist() if self.detector_mode == "dual" else None
        raw_obs: list[dict[str, Any]] = []
        obs_counter = 0
        for fr in frames:
            fidx = int(fr["frame_idx"])
            ts = float(fr["timestamp_s"])
            rgb = fr["rgb"]
            h, w = rgb.shape[:2]
            cands: list[dict[str, Any]] = []
            # Priority-ordered 3-pass open-vocabulary cascade matching validated Gate D / D.1:
            # Pass 1: OmDet-Turbo primary portable-object & anchor prompts
            pass1 = sorted(omdet.detect(rgb, prompts=D2_PRIMARY_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))
            # Pass 2: OmDet-Turbo specialist unfamiliar portable objects (books, wallets, chargers, power banks)
            pass2 = sorted(omdet.detect(rgb, prompts=D2_UNFAMILIAR_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))
            # Pass 3: Grounding DINO Tiny cross-architecture primary proposals (when dual mode enabled)
            pass3 = (
                sorted(gdino.detect(rgb, prompts=D2_PRIMARY_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))
                if gdino is not None
                else []
            )
            for d in (*pass1, *pass2, *pass3):
                x1, y1, x2, y2 = [max(0, min(lim, int(round(v)))) for v, lim in zip(d.bbox_xyxy, (w, h, w, h))]
                if (x2 - x1) >= 12 and (y2 - y1) >= 12:
                    cands.append({"box": [x1, y1, x2, y2], "conf": float(d.confidence), "label": d.label.lower().strip(), "detector": d.source_model})
            for kept in _dedup_nms(cands, iou_threshold=0.65, max_per_frame=24, preserve_order=True):
                raw_obs.append({
                    "id": obs_counter,
                    "vid": video_id,
                    "camera_id": camera_id,
                    "source": actual_sha,
                    "frame": fidx,
                    "t": ts,
                    "box": kept["box"],
                    "label": kept["label"],
                    "conf": kept["conf"],
                    "detector": kept["detector"],
                })
                obs_counter += 1
        stage_timings["detect_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 2: SAM 2.1 Segmentation + Hierarchical Association + Auditable Views ----
        t0 = time.perf_counter()
        sam2 = self.models.segmenter()
        by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for o in raw_obs:
            by_frame[int(o["frame"])].append(o)

        assoc_by_id: dict[int, dict[str, Any]] = {}
        views_meta: dict[int, dict[str, Any]] = {}
        attr_by_id: dict[int, dict[str, Any]] = {}
        soft_imgs: dict[int, np.ndarray] = {}
        tight_imgs: dict[int, np.ndarray] = {}
        comp_imgs: dict[int, np.ndarray] = {}

        for fidx, fobs in sorted(by_frame.items()):
            rgb = frame_rgb_by_idx[fidx]
            h, w = rgb.shape[:2]
            sam_masks: dict[int, np.ndarray] = {}
            sam_scores: dict[int, float] = {}
            for o in fobs:
                mask, iou_sc = sam2.segment_box(rgb, o["box"])
                sam_masks[int(o["id"])] = mask
                sam_scores[int(o["id"])] = float(iou_sc)
                o["sam"] = round(float(iou_sc), 4)

            graph = associate_frame_observations(fobs, sam_masks, frame_w=w, frame_h=h)
            assoc_by_id.update(graph)

            for o in fobs:
                oid = int(o["id"])
                rec = graph[oid]
                o["is_scene_background"] = bool(rec["is_scene_background"])
                # Disjoint neighboring objects near the box that could enter soft halo
                known_rel_ids = {
                    int(x["other_id"])
                    for x in (
                        rec["interior_components"]
                        + rec["attached_top_components"]
                        + rec["supporting_containers"]
                        + rec["duplicate_fragments"]
                    )
                }
                disjoint_boxes = [
                    other["box"]
                    for other in fobs
                    if int(other["id"]) != oid
                    and int(other["id"]) not in known_rel_ids
                    and not graph[int(other["id"])]["is_scene_background"]
                ]
                v = build_observation_views(
                    rgb,
                    o["box"],
                    sam_masks[oid],
                    rec,
                    other_masks_full=sam_masks,
                    disjoint_neighbor_boxes=disjoint_boxes,
                )
                ext_box = v["extended_box"]
                o["extended_box"] = ext_box
                o["soft_box"] = v["soft_box"]
                o["fraction"] = round(float(v["component_fraction"]), 4)
                o["has_attached_component"] = bool(rec["attached_top_components"])
                o["has_interior_component"] = bool(rec["interior_components"])

                # Persist auditable PNG views cleanly under managed directory
                p_tight = vid_dir / f"obs_{oid}_tight.png"
                p_comp = vid_dir / f"obs_{oid}_comp.png"
                p_soft = vid_dir / f"obs_{oid}_soft.png"
                Image.fromarray(v["tight"]).save(p_tight)
                Image.fromarray(v["component_preserving_mask"]).save(p_comp)
                Image.fromarray(v["soft_mask"]).save(p_soft)

                tight_imgs[oid] = v["tight"]
                comp_imgs[oid] = v["component_preserving_mask"]
                soft_imgs[oid] = v["soft_mask"]

                qual = assess_observation_quality(v["tight"]).to_dict()
                o["quality"] = qual
                o["hashes"] = v["hashes"]
                views_meta[oid] = {
                    "tight_path": str(p_tight),
                    "comp_mask_path": str(p_comp),
                    "soft_mask_path": str(p_soft),
                    "hashes": v["hashes"],
                }
                # Deterministic CPU attributes on component-preserving mask (zero GPU VRAM)
                attr_by_id[oid] = extract_component_preserving_attributes(
                    v["component_preserving_mask"],
                    v["component_keep"],
                    obs_id=oid,
                    source_sha256=actual_sha,
                    frame=fidx,
                    extended_box=ext_box,
                    mask_hash=v["hashes"]["component_mask"],
                )
        stage_timings["segment_assoc_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 3: Versioned SigLIP 2 Base 384 (768-dim) Embeddings (Objects + Frame/Tile Safeguard) ----
        t0 = time.perf_counter()
        embedder = self.models.embedder()
        active_ids = [int(o["id"]) for o in raw_obs if not o["is_scene_background"]]
        soft_vecs: dict[int, np.ndarray] = {}
        tight_vecs: dict[int, np.ndarray] = {}
        if active_ids:
            s_arr = embedder.encode_images([soft_imgs[i] for i in active_ids], batch_size=16)
            t_arr = embedder.encode_images([tight_imgs[i] for i in active_ids], batch_size=16)
            for idx_i, oid in enumerate(active_ids):
                soft_vecs[oid] = s_arr[idx_i]
                tight_vecs[oid] = t_arr[idx_i]

        # Frame-level + 2x2 tile recall safeguard
        frame_tiles_indexed = 0
        tile_payloads: list[tuple[dict[str, Any], str, list[int], np.ndarray]] = []
        for fr in frames:
            rgb = fr["rgb"]
            h, w = rgb.shape[:2]
            boxes = _tile_boxes(w, h) if enable_tiles else [("full", [0, 0, w, h])]
            for tid, tb in boxes:
                x1, y1, x2, y2 = tb
                tile_payloads.append((fr, tid, tb, rgb[y1:y2, x1:x2]))
        if tile_payloads:
            tile_vecs = embedder.encode_images([tp[3] for tp in tile_payloads], batch_size=16)
            for (fr, tid, tb, _), vec in zip(tile_payloads, tile_vecs):
                fidx = int(fr["frame_idx"])
                frame_id = hashlib.sha256(
                    f"{video_id}:{actual_sha}:{fidx}:{tid}:{SIGLIP2_384_VERSION}".encode()
                ).hexdigest()[:32]
                self.store.upsert_frame_embedding(
                    frame_id=frame_id,
                    camera_id=camera_id,
                    video_id=video_id,
                    source_sha256=actual_sha,
                    source_video_path=str(vpath),
                    frame_idx=fidx,
                    timestamp_s=float(fr["timestamp_s"]),
                    duration_s=duration_s,
                    frame_path=frame_path_by_idx[fidx],
                    tile_id=tid,
                    tile_bbox_xyxy=[float(x) for x in tb],
                    semantic_model=SIGLIP2_384_VERSION,
                    semantic_vec=vec,
                )
                frame_tiles_indexed += 1
        stage_timings["embed_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 4: Multi-Observation Tracking + Temporal Component Corroboration + Selective RAFT ----
        t0 = time.perf_counter()
        active_obs = [o for o in raw_obs if not o["is_scene_background"]]
        emb_dim = next(iter(soft_vecs.values())).shape[0] if soft_vecs else 768
        emb_matrix = np.zeros((len(raw_obs), emb_dim), dtype=np.float32)
        for oid_k, vec_k in soft_vecs.items():
            emb_matrix[int(oid_k)] = vec_k
        step_frames = max(1, int(round(fps * float(sample_every_seconds))))
        tracks = (
            build_multi_observation_tracks(active_obs, emb_matrix, sample_interval_frames=step_frames)
            if active_obs
            else []
        )
        corroborate_temporal_components(active_obs, assoc_by_id, tracks)

        # Map each obs to integer track_id & string track_key
        obs_to_int_tid: dict[int, int] = {}
        obs_to_track: dict[int, dict[str, Any]] = {}
        for t_idx, tr in enumerate(tracks, 1):
            tr["int_track_id"] = t_idx
            for mid in tr["member_ids"]:
                obs_to_int_tid[int(mid)] = t_idx
                obs_to_track[int(mid)] = tr

        # Selective RAFT optical flow ONLY on relocated tracks (single-frame f -> f+1 callback)!
        raft_calls = 0
        flow_cache: dict[int, np.ndarray] = {}
        sampled_frame_indices = sorted(frame_rgb_by_idx.keys())
        obs_by_id = {int(o["id"]): o for o in raw_obs}

        def _selective_raft_flow(_vid: str, f_prev: int, f_curr: int, prev_box: Sequence[float]) -> dict[str, Any]:
            nonlocal raft_calls
            if not self.enable_raft:
                return {}
            raft_net = self.models.flow()
            best_mag = 0.0
            best_frame = int(f_prev)
            x1, y1, x2, y2 = [int(round(v)) for v in prev_box]
            step_span = max(1, int(f_curr) - int(f_prev))
            probe_frames = sorted({
                int(f_prev),
                min(int(f_curr) - 1, int(f_prev) + 1),
                min(int(f_curr) - 1, int(f_prev) + max(1, step_span // 2)),
            })
            for pf in probe_frames:
                if pf < 0:
                    continue
                if pf not in flow_cache:
                    pair = self._decode_single_frame_pair(vpath, pf)
                    if pair is not None:
                        flow_cache[pf] = raft_net.flow_between(pair[0], pair[1])
                        raft_calls += 1
                fl = flow_cache.get(pf)
                if fl is not None:
                    fh_f, fw_f = fl.shape[:2]
                    sub = fl[max(0, y1) : min(fh_f, max(y1 + 1, y2)), max(0, x1) : min(fw_f, max(x1 + 1, x2))]
                    if sub.size > 0:
                        mags = np.linalg.norm(sub.reshape(-1, 2), axis=-1)
                        p85 = float(np.percentile(mags, 85))
                        if p85 > best_mag:
                            best_mag = p85
                            best_frame = pf
            return {"max_object_flow_px": round(best_mag, 3), "motion_start_frame": best_frame}

        for tr in tracks:
            events = evaluate_temporal_state_transition(
                tr,
                video_frames_rgb=frame_rgb_by_idx,
                all_video_frames_sorted=sampled_frame_indices,
                raft_flow_fn=_selective_raft_flow if self.enable_raft else None,
                fps=fps,
            )
            tr["events"] = events
        stage_timings["track_raft_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 5: Optimized Representative-Observation PP-OCRv6 + Content-Addressed Caching ----
        t0 = time.perf_counter()
        ocr_invocations = 0
        ocr_cache_hits_run = 0
        ocr_by_id: dict[int, dict[str, Any]] = {}
        if enable_ocr and active_ids:
            ocr_engine = self.models.ocr()
            # Choose representative observations per track (top-1 sharpest text-eligible frame + any child components)
            selected_for_ocr: set[int] = set()
            if use_rep_ocr:
                for tr in tracks:
                    text_cands = [
                        int(mid)
                        for mid in tr["member_ids"]
                        if obs_by_id[int(mid)]["quality"].get("can_resolve_text", False)
                        and obs_by_id[int(mid)]["fraction"] >= 0.50
                    ]
                    if text_cands:
                        # Pick highest (sharpness * area) representative; also include 2nd if track relocated
                        text_cands.sort(
                            key=lambda oid: -(
                                float(obs_by_id[oid]["quality"].get("sharpness_laplacian", 0.0))
                                * math.sqrt(max(1.0, float(obs_by_id[oid]["quality"].get("pixel_area", 1.0))))
                            )
                        )
                        selected_for_ocr.add(text_cands[0])
                        if tr.get("events"):
                            for ev in tr["events"]:
                                ev_oid = int(ev.get("obs_id", -1))
                                if ev_oid in text_cands:
                                    selected_for_ocr.add(ev_oid)
                    # Always include interior child surface components (stickers/labels) of representative frames
                    for rep_id in list(selected_for_ocr):
                        if rep_id in tr["member_ids"]:
                            for ch in assoc_by_id[rep_id]["interior_components"]:
                                selected_for_ocr.add(int(ch["other_id"]))
                # Include any singleton active observations not in tracks
                tracked_ids = {int(mid) for tr in tracks for mid in tr["member_ids"]}
                for oid in active_ids:
                    if oid not in tracked_ids and obs_by_id[oid]["quality"].get("can_resolve_text", False):
                        selected_for_ocr.add(oid)
            else:
                selected_for_ocr = set(active_ids)

            def _run_cached_ocr(oid: int) -> str:
                nonlocal ocr_invocations, ocr_cache_hits_run
                mhash = views_meta[oid]["hashes"]["component_mask"]
                if not bypass_ocr_cache:
                    cached = self.ocr_cache.get(mhash)
                    if cached is not None:
                        ocr_cache_hits_run += 1
                        return cached
                txt = ocr_engine.read_text(comp_imgs[oid])
                ocr_invocations += 1
                self.ocr_cache.put(mhash, txt)
                return txt

            raw_ocr_text: dict[int, str] = {}
            for oid in sorted(selected_for_ocr):
                if oid in comp_imgs:
                    raw_ocr_text[oid] = _run_cached_ocr(oid)

            # Bind direct + child-corroborated OCR per observation, then propagate across verified track with source provenance
            for oid in active_ids:
                direct = raw_ocr_text.get(oid, "")
                child_texts: list[tuple[int, str]] = []
                for ch in assoc_by_id[oid]["interior_components"]:
                    cid = int(ch["other_id"])
                    ct = raw_ocr_text.get(cid, "")
                    if ct:
                        child_texts.append((cid, ct))
                parts = ([direct] if direct else []) + [ct for _, ct in child_texts if ct.casefold() not in direct.casefold()]
                combined = " ".join(parts).strip()
                src_ids = ([oid] if direct else []) + [cid for cid, _ in child_texts]
                ocr_by_id[oid] = {
                    "direct_text": direct,
                    "corroborated_text": combined or None,
                    "ocr_source_obs_ids": src_ids,
                }

            # Share track-corroborated OCR to sibling frames while preserving exact source observation IDs!
            for tr in tracks:
                best_txt = ""
                best_srcs: list[int] = []
                for mid in tr["member_ids"]:
                    ent = ocr_by_id.get(int(mid), {})
                    cand_txt = ent.get("corroborated_text") or ""
                    if len(cand_txt) > len(best_txt):
                        best_txt = cand_txt
                        best_srcs = list(ent.get("ocr_source_obs_ids") or [int(mid)])
                if best_txt:
                    for mid in tr["member_ids"]:
                        ent = ocr_by_id[int(mid)]
                        if not ent.get("corroborated_text"):
                            ent["corroborated_text"] = best_txt
                            ent["ocr_source_obs_ids"] = best_srcs
            self.ocr_cache.flush()
        stage_timings["ocr_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 6: Persist Observations, Spatial Relations & Track Histories Idempotently ----
        t0 = time.perf_counter()
        # Identify child components so search can distinguish standalone objects vs bound child markings.
        # Only validly segmented parent objects (non-background, SAM >= 0.50, fraction >= 0.50) may claim
        # child components; a broken multi-object composite box (e.g. SAM < 0.50) must never hide real objects.
        child_component_ids: set[int] = set()
        for oid, rec in assoc_by_id.items():
            parent_o = obs_by_id.get(int(oid))
            if (
                parent_o is None
                or rec["is_scene_background"]
                or float(parent_o.get("sam", 0.0)) < 0.50
                or float(parent_o.get("fraction", 0.0)) < 0.50
            ):
                continue
            for ch in rec["interior_components"] + rec["attached_top_components"]:
                child_component_ids.add(int(ch["other_id"]))

        observations_indexed = 0
        for o in active_obs:
            oid = int(o["id"])
            fidx = int(o["frame"])
            ext_box = o["extended_box"]
            rec = assoc_by_id[oid]
            attr = attr_by_id[oid]
            ocr_ent = ocr_by_id.get(oid, {"direct_text": "", "corroborated_text": None, "ocr_source_obs_ids": []})
            corrob_txt = ocr_ent.get("corroborated_text") or ""
            ocr_spans = (
                [{"text": corrob_txt, "confidence": 0.9, "source_obs_ids": ocr_ent.get("ocr_source_obs_ids", [])}]
                if corrob_txt
                else []
            )

            # Precompute grounded spatial relations within the same frame for fast filtering
            same_f = [z for z in by_frame[fidx] if not z["is_scene_background"] and float(z.get("sam", 0.0)) >= 0.50]
            other_boxes = [z["extended_box"] for z in same_f if int(z["id"]) != oid]
            spatial_rels: list[dict[str, Any]] = []
            fh_cur, fw_cur = frame_rgb_by_idx[fidx].shape[:2]
            for ao in same_f:
                aid = int(ao["id"])
                if aid == oid:
                    continue
                if any(int(c["other_id"]) == aid for c in rec["interior_components"] + rec["attached_top_components"] + rec["duplicate_fragments"]):
                    continue
                for rname in ("on", "beside", "underneath"):
                    gres = evaluate_grounded_spatial_relation(
                        ext_box, ao["extended_box"], rname, frame_w=fw_cur, frame_h=fh_cur, other_boxes=other_boxes
                    )
                    if gres["status"] == "verified":
                        spatial_rels.append({
                            "relation": rname,
                            "anchor_local_id": aid,
                            "anchor_category": ao["label"],
                            "anchor_box": ao["extended_box"],
                            "score": gres["score"],
                            "status": gres["status"],
                            "diagnostics": gres["diagnostics"],
                        })

            obs_uid = hashlib.sha256(
                f"{video_id}:{actual_sha}:{fidx}:{oid}:{GATE_D2_STACK_VERSION}".encode()
            ).hexdigest()[:32]
            tr_obj = obs_to_track.get(oid)
            evidence_payload = {
                "d2_schema_version": "2.0",
                "stack_version": GATE_D2_STACK_VERSION,
                "local_obs_id": oid,
                "is_child_component": oid in child_component_ids,
                "sam_score": o["sam"],
                "component_fraction": o["fraction"],
                "has_attached_component": o["has_attached_component"],
                "has_interior_component": o["has_interior_component"],
                "raw_box": o["box"],
                "extended_box": ext_box,
                "soft_box": o["soft_box"],
                "frame_shape": [int(fw_cur), int(fh_cur)],
                "view_files": {
                    "tight": Path(views_meta[oid]["tight_path"]).name,
                    "comp_mask": Path(views_meta[oid]["comp_mask_path"]).name,
                    "soft_mask": Path(views_meta[oid]["soft_mask_path"]).name,
                    "frame": Path(frame_path_by_idx[fidx]).name,
                },
                "hashes": views_meta[oid]["hashes"],
                "interior_components": rec["interior_components"],
                "attached_top_components": rec["attached_top_components"],
                "duplicate_fragments": rec["duplicate_fragments"],
                "supporting_containers": rec["supporting_containers"],
                "independent_neighbors_count": len(rec["independent_neighbors"]),
                "deterministic_attributes": attr,
                "ocr_source_obs_ids": ocr_ent.get("ocr_source_obs_ids", []),
                "track_key": tr_obj["track_id"] if tr_obj else f"{video_id}::singleton_{oid}",
                "track_members": tr_obj["member_ids"] if tr_obj else [oid],
            }

            # Store primary colors & markings in backward-compatible attributes dict too
            compat_attrs = {
                "primary_color": attr.get("dominant_color", "unknown"),
                "color_fractions": attr.get("color_fractions", {}),
                "red_round_patch": bool(attr.get("red_round_patch", False)),
                "green_patch": bool(attr.get("green_patch", False)),
                "red_horiz_bar": bool(attr.get("red_horiz_bar", False)),
                "white_vertical_stripes": int(attr.get("white_vertical_stripes", 0)),
                "yellow_top_ratio": float(attr.get("yellow_top_ratio", 0.0)),
                "lower_white_ratio": float(attr.get("lower_white_ratio", 0.0)),
                "visible_text": [corrob_txt] if corrob_txt else [],
                "d2_evidence": evidence_payload,
            }

            idx_obs = IndexedObservation(
                observation_id=obs_uid,
                camera_id=camera_id,
                video_id=video_id,
                source_sha256=actual_sha,
                source_video_path=str(vpath),
                frame_idx=fidx,
                timestamp_s=float(o["t"]),
                duration_s=duration_s,
                track_id=obs_to_int_tid.get(oid, oid + 1),
                category=o["label"],
                detector_confidence=float(o["conf"]),
                detector_model=o["detector"],
                bbox_xyxy=[float(v) for v in ext_box],
                crop_path=views_meta[oid]["comp_mask_path"],
                mask_path=views_meta[oid]["soft_mask_path"],
                quality=o["quality"],
                attributes=compat_attrs,
                ocr_spans=ocr_spans,
                spatial_relations=spatial_rels,
                semantic_embedding=soft_vecs[oid].tolist(),
                semantic_model=SIGLIP2_384_VERSION,
                appearance_embedding=tight_vecs[oid].tolist(),
                appearance_model=f"{SIGLIP2_384_VERSION}:tight",
                evidence=evidence_payload,
            )
            self.store.upsert_observation(idx_obs)
            observations_indexed += 1

        # Persist track histories & grounded temporal events idempotently
        tracks_indexed = 0
        for tr in tracks:
            members = [obs_by_id[int(mid)] for mid in tr["member_ids"] if int(mid) in obs_by_id]
            ts_list = [float(m["t"]) for m in members]
            norm_events = []
            for ev in tr.get("events", []):
                norm_events.append({
                    "event_type": ev.get("event", "unknown"),
                    "event": ev.get("event", "unknown"),
                    "obs_id": int(ev.get("obs_id", -1)),
                    "frame_idx": int(ev.get("frame", 0)),
                    "start_seconds": float(ev.get("window_start_s", ev.get("timestamp_s", 0.0))),
                    "end_seconds": float(ev.get("window_end_s", ev.get("timestamp_s", 0.0))),
                    "timestamp_s": float(ev.get("timestamp_s", 0.0)),
                    "displacement_px": float(ev.get("displacement_px", 0.0)),
                    "raft_max_flow_px": ev.get("raft_max_flow_px"),
                    "confidence": 0.9,
                    "uncertainty_note": "; ".join(tr.get("gap_warnings", [])),
                    "confidence_basis": ev.get("confidence_basis", ""),
                })
            history = {
                "video_id": video_id,
                "camera_id": camera_id,
                "track_id": int(tr["int_track_id"]),
                "d2_track_key": tr["track_id"],
                "category": members[0]["label"] if members else "object",
                "first_seen_s": min(ts_list) if ts_list else 0.0,
                "last_seen_s": max(ts_list) if ts_list else 0.0,
                "status": "moved" if any(e["event"] in ("moved", "placed", "picked_up") for e in norm_events) else "stationary",
                "member_local_ids": tr["member_ids"],
                "gap_warnings": tr.get("gap_warnings", []),
                "events": norm_events,
            }
            self.store.upsert_track_history(history)
            tracks_indexed += 1
        stage_timings["persist_s"] = round(time.perf_counter() - t0, 4)

        if self.unload_after_index:
            self.models.unload_indexing_models()

        total_s = round(time.perf_counter() - t_start, 4)
        return {
            "status": "complete",
            "stack_version": GATE_D2_STACK_VERSION,
            "semantic_model": SIGLIP2_384_VERSION,
            "video_id": video_id,
            "camera_id": camera_id,
            "source_sha256": actual_sha,
            "duration_seconds": duration_s,
            "fps": round(fps, 3),
            "frames_sampled": len(frames),
            "observations_indexed": observations_indexed,
            "frame_tiles_indexed": frame_tiles_indexed,
            "tracks_indexed": tracks_indexed,
            "raft_flow_calls": raft_calls,
            "ocr_invocations": ocr_invocations,
            "ocr_cache_hits": ocr_cache_hits_run,
            "representative_ocr_enabled": use_rep_ocr,
            "stage_timings_s": stage_timings,
            "elapsed_seconds": total_s,
            "effective_fps": round(len(frames) / max(total_s, 1e-6), 4),
        }
