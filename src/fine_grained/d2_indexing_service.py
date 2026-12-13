"""Reusable Gate D.2 Persistent Indexing Service (Performance-Optimized Candidate).

Transitions the validated Gate D.1/D.2 research stack into a high-throughput, retry-safe,
idempotent application indexing service supporting PostgreSQL (``0013_d2_siglip768_assoc``
with 768-dim pgvector HNSW) and SQLite WAL:

  1. Single-pass verified SHA-256 decode with cached RAFT probe frames & motion-aware selection
  2. Tiered open-vocabulary localization (OmDet-Turbo FP32 + selective/keyframe GDINO Tiny FP16)
  3. Batched & encoder-cached SAM 2.1 Tiny segmentation + hierarchical object-feature association
  4. Auditable tight / component-preserving / soft-halo views persisted with lossless fast PNG
  5. Versioned SigLIP 2 Base 384 (768-dim) embeddings for portable objects + full-frame/2x2 tiles
  6. Multi-observation track linking + temporal corroboration + zero-redecode selective RAFT flow
  7. Portable-object selective representative PP-OCRv6 with exact + stationary cross-segment cache
  8. Cooperative sub-second GPU micro-bursts & decoupled atomic DB publishing (Tasks 1-6)
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import hashlib
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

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
    FURNITURE_ANCHOR_LABELS,
    associate_frame_observations,
    box_area,
    box_iou,
    build_multi_observation_tracks,
    build_observation_views,
    corroborate_temporal_components,
    evaluate_grounded_spatial_relation,
    evaluate_temporal_state_transition,
    extract_component_preserving_attributes,
)
from src.fine_grained.motion_sampler import MotionAwareFrameSelector
from src.fine_grained.observation_store import IndexedObservation

logger = logging.getLogger(__name__)

# Categories excluded from expensive CPU PP-OCRv6 in tiered_realtime mode
# (all text/marking-bearing portable objects remain enabled for OCR).
NON_TEXT_OCR_CATEGORIES: frozenset[str] = frozenset({
    "person", "chair", "table", "desk", "bench", "couch", "sofa", "stool", "seat",
    "umbrella", "shoe", "hat",
})

# Soft luggage/bag categories: on continuous multi-frame CCTV, skip CPU OCR on small/blurry
# luggage crops unless high-resolution & sharp (or carrying an interior sticker/label child).
LOW_TEXT_LUGGAGE_CATEGORIES: frozenset[str] = frozenset({
    "suitcase", "backpack", "bag", "handbag", "luggage", "purse",
})

# Non-portable human detections: retained through SAM + association for accurate
# occlusion/carried-object masking, then excluded from portable-object indexing (Section 5.7).
NON_PORTABLE_INDEX_CATEGORIES: frozenset[str] = frozenset({"person"})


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


def _thumb32_gray(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)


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


class StationaryOCRCache:
    """Collision-safe cross-segment OCR reuse for stationary physical objects on the same camera.

    Reuses verified PP-OCRv6 output across consecutive CCTV segments ONLY when ALL FOUR hold:
      1. Same ``camera_id`` and same ``label``
      2. Bounding box spatial overlap ``IoU >= 0.92``
      3. SigLIP 2 Base 384 visual cosine similarity ``>= 0.985``
      4. Normalized 32x32 grayscale crop MAD ``<= 4.5 / 255``
    """

    def __init__(self, *, max_per_camera: int = 128) -> None:
        self.max_per_camera = int(max_per_camera)
        self._lock = threading.Lock()
        self._by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def lookup(
        self,
        *,
        camera_id: str,
        label: str,
        box: Sequence[float],
        vec: np.ndarray | None,
        crop_rgb: np.ndarray,
    ) -> str | None:
        if vec is None or vec.size == 0:
            return None
        thumb = _thumb32_gray(crop_rgb)
        with self._lock:
            entries = self._by_cam.get(camera_id)
            if not entries:
                return None
            for idx in range(len(entries) - 1, -1, -1):
                ent = entries[idx]
                if ent["label"] != label:
                    continue
                if box_iou(box, ent["box"]) < 0.92:
                    continue
                if float(np.dot(vec, ent["vec"])) < 0.985:
                    continue
                mad = float(np.mean(np.abs(thumb.astype(np.float32) - ent["thumb"].astype(np.float32))))
                if mad <= 4.5:
                    # Promote MRU
                    entries.append(entries.pop(idx))
                    return str(ent["text"])
        return None

    def store(
        self,
        *,
        camera_id: str,
        label: str,
        box: Sequence[float],
        vec: np.ndarray | None,
        crop_rgb: np.ndarray,
        text: str,
    ) -> None:
        if vec is None or vec.size == 0:
            return
        thumb = _thumb32_gray(crop_rgb)
        with self._lock:
            entries = self._by_cam[camera_id]
            entries.append({
                "label": label,
                "box": [float(v) for v in box],
                "vec": vec.astype(np.float32, copy=True),
                "thumb": thumb,
                "text": str(text),
            })
            if len(entries) > self.max_per_camera:
                del entries[: len(entries) - self.max_per_camera]


class GateD2IndexingService:
    """Production-ready persistent indexing service for Gate D.2 fine-grained CCTV retrieval."""

    def __init__(
        self,
        store: Any,
        models: GateD2ModelPool,
        *,
        artifacts_root: Path | None = None,
        detector_mode: str = "dual",
        indexing_tier: str = "tiered_realtime",
        enable_motion_sampling: bool = True,
        motion_selector: MotionAwareFrameSelector | None = None,
        gdino_keyframe_interval: int = 4,
        enable_batched_sam: bool = True,
        enable_single_pass_raft_cache: bool = True,
        fast_png_compress_level: int = 1,
        enable_representative_ocr: bool = True,
        enable_raft: bool = True,
        unload_after_index: bool = False,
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
        self.indexing_tier = indexing_tier if indexing_tier in ("full_d2", "tiered_realtime") else "tiered_realtime"
        self.enable_motion_sampling = bool(enable_motion_sampling)
        self.motion_selector = motion_selector or MotionAwareFrameSelector()
        self.gdino_keyframe_interval = max(1, int(gdino_keyframe_interval))
        self.enable_batched_sam = bool(enable_batched_sam)
        self.enable_single_pass_raft_cache = bool(enable_single_pass_raft_cache)
        self.fast_png_compress_level = max(0, min(9, int(fast_png_compress_level)))
        self.enable_representative_ocr = bool(enable_representative_ocr)
        self.enable_raft = bool(enable_raft)
        self.unload_after_index = bool(unload_after_index)
        self.ocr_cache = ContentAddressedOCRCache(self.artifacts_root / "d2_ocr_cache.json")
        self.stationary_ocr_cache = StationaryOCRCache()

    def _sample_video_frames(
        self,
        video_path: Path,
        *,
        sample_every_seconds: float,
        max_frames: int,
        capture_raft_neighbors: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[int, np.ndarray], float, float, int, int]:
        """Single-pass decode grabbing sampled frames AND exact RAFT probe neighbors without seeking."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open recording for decoding: {video_path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(fps) or fps <= 0.1:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = max(1, int(round(fps * float(sample_every_seconds))))
            half = max(1, step // 2)
            # Exact offsets probed by _selective_raft_flow(f_prev, f_curr): f_prev, f_prev+1, f_prev+half -> need +1 too
            raft_offsets = {0, 1, 2, half, half + 1} if capture_raft_neighbors else {0}

            sampled: list[dict[str, Any]] = []
            raft_frames: dict[int, np.ndarray] = {}
            idx = 0
            last_w, last_h = 0, 0
            tail_limit: int | None = None

            while True:
                if tail_limit is not None and idx > tail_limit:
                    break
                if not cap.grab():
                    break
                rem = idx % step
                is_sample = (rem == 0) and (len(sampled) < max_frames)
                need_raft = capture_raft_neighbors and (rem in raft_offsets) and (
                    len(sampled) < max_frames or (tail_limit is not None and idx <= tail_limit)
                )
                if is_sample or need_raft:
                    ok, bgr = cap.retrieve()
                    if not ok or bgr is None:
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if capture_raft_neighbors:
                        raft_frames[idx] = rgb
                    if is_sample:
                        last_h, last_w = rgb.shape[:2]
                        pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                        ts = (idx / fps) if idx == 0 else (pos_ms / 1000.0 if pos_ms > 0 else idx / fps)
                        sampled.append({"frame_idx": idx, "timestamp_s": round(float(ts), 4), "rgb": rgb})
                        if len(sampled) >= max_frames:
                            tail_limit = idx + (2 if capture_raft_neighbors else 0)
                idx += 1

            duration_s = float(total_frames) / fps if total_frames > 0 else (idx / fps if idx > 0 else 0.0)
            return sampled, raft_frames, fps, round(duration_s, 4), last_w, last_h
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

    def _save_png(self, arr: np.ndarray, path: Path) -> None:
        # C++ OpenCV PNG writer with compress_level=1: 100% lossless bit-exact RGB & ~4x faster than PIL!
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, self.fast_png_compress_level])
        if not ok:
            Image.fromarray(arr).save(path, format="PNG", compress_level=self.fast_png_compress_level)

    def prepare_index_bundle(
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
        gpu_burst_cm: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Run decode + cooperative GPU inference + CPU analysis WITHOUT holding any DB transaction."""
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="d2-png") as io_pool:
            return self._prepare_index_bundle_impl(
                video_path,
                video_id=video_id,
                camera_id=camera_id,
                sample_every_seconds=sample_every_seconds,
                enable_tiles=enable_tiles,
                enable_ocr=enable_ocr,
                max_frames=max_frames,
                expected_sha256=expected_sha256,
                representative_ocr_only=representative_ocr_only,
                bypass_ocr_cache=bypass_ocr_cache,
                gpu_burst_cm=gpu_burst_cm,
                io_pool=io_pool,
            )

    def _prepare_index_bundle_impl(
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
        gpu_burst_cm: Callable[[str], Any] | None = None,
        io_pool: ThreadPoolExecutor,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        burst = gpu_burst_cm if gpu_burst_cm is not None else (lambda _stage="": nullcontext())
        vpath = Path(video_path).resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Video file missing: {vpath}")
        actual_sha = _sha256_file(vpath)
        if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
            raise ValueError(f"Source SHA-256 mismatch for {video_id}: expected {expected_sha256}, got {actual_sha}")

        use_rep_ocr = self.enable_representative_ocr if representative_ocr_only is None else bool(representative_ocr_only)
        stage_timings: dict[str, float] = {}

        # ---- Stage 0: Single-pass decode + optional motion-aware frame selection ----
        t0 = time.perf_counter()
        sampled_all, raft_frame_cache, fps, duration_s, frame_w, frame_h = self._sample_video_frames(
            vpath,
            sample_every_seconds=sample_every_seconds,
            max_frames=max_frames,
            capture_raft_neighbors=(self.enable_raft and self.enable_single_pass_raft_cache),
        )
        frames_sampled_at_stride = len(sampled_all)
        motion_by_fidx: dict[int, float] = {}
        motion_summary: dict[str, Any] = {
            "enabled": self.enable_motion_sampling,
            "frames_sampled_at_stride": frames_sampled_at_stride,
            "active_frames_processed": frames_sampled_at_stride,
            "static_frames_skipped": 0,
        }
        if not sampled_all:
            stage_timings["decode_s"] = round(time.perf_counter() - t0, 4)
            return {
                "empty": True,
                "report": {
                    "status": "empty",
                    "video_id": video_id,
                    "camera_id": camera_id,
                    "source_sha256": actual_sha,
                    "frames_sampled": 0,
                    "frames_sampled_at_stride": 0,
                    "active_frames_processed": 0,
                    "static_frames_skipped": 0,
                    "observations_indexed": 0,
                    "frame_tiles_indexed": 0,
                    "frame_tile_rows_indexed": 0,
                    "tiles_per_processed_frame": 5 if enable_tiles else 1,
                    "tracks_indexed": 0,
                    "stack_version": GATE_D2_STACK_VERSION,
                },
                "frame_tile_records": [],
                "observation_records": [],
                "track_history_records": [],
            }

        if self.enable_motion_sampling and self.indexing_tier != "full_d2":
            frames, decisions = self.motion_selector.select_frames(sampled_all)
            for dec in decisions:
                motion_by_fidx[int(dec.frame_idx)] = float(dec.block_max_diff)
            motion_summary = {
                "enabled": True,
                "frames_sampled_at_stride": frames_sampled_at_stride,
                "active_frames_processed": len(frames),
                "static_frames_skipped": frames_sampled_at_stride - len(frames),
                "reasons": [d.reason for d in decisions if d.keep],
            }
        else:
            frames = sampled_all
            motion_summary["enabled"] = False

        vid_dir = self.artifacts_root / "d2_crops" / video_id
        vid_dir.mkdir(parents=True, exist_ok=True)
        frame_rgb_by_idx: dict[int, np.ndarray] = {}
        frame_path_by_idx: dict[int, str] = {}
        io_futures: list[Any] = []
        for fr in frames:
            fidx = int(fr["frame_idx"])
            frame_rgb_by_idx[fidx] = fr["rgb"]
            fpath = vid_dir / f"frame_{fidx}.png"
            io_futures.append(io_pool.submit(self._save_png, fr["rgb"], fpath))
            frame_path_by_idx[fidx] = str(fpath)
        stage_timings["decode_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 1: Tiered Open-Vocabulary Detection (per-frame cooperative GPU burst) ----
        t0 = time.perf_counter()
        raw_obs: list[dict[str, Any]] = []
        obs_counter = 0
        gdino_frames_run = 0
        is_short_clip = len(frames) <= 4
        for pos, fr in enumerate(frames):
            fidx = int(fr["frame_idx"])
            ts = float(fr["timestamp_s"])
            rgb = fr["rgb"]
            h, w = rgb.shape[:2]
            cands: list[dict[str, Any]] = []

            with burst("detect_frame"):
                if hasattr(self.models, "unload_verifier"):
                    self.models.unload_verifier()
                omdet = self.models.detector_primary()
                pass1 = sorted(omdet.detect(rgb, prompts=D2_PRIMARY_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))
                pass2 = sorted(omdet.detect(rgb, prompts=D2_UNFAMILIAR_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))

                portable_omdet = sum(
                    1
                    for d in (*pass1, *pass2)
                    if d.label.lower().strip() not in NON_PORTABLE_INDEX_CATEGORIES
                    and d.label.lower().strip() not in FURNITURE_ANCHOR_LABELS
                )
                high_motion = motion_by_fidx.get(fidx, 0.0) >= 40.0
                run_gdino = (
                    self.detector_mode == "dual"
                    and (
                        self.indexing_tier == "full_d2"
                        or is_short_clip
                        or pos == 0
                        or (pos % self.gdino_keyframe_interval == 0)
                        or high_motion
                        or portable_omdet < 2
                    )
                )
                if run_gdino:
                    gdino = self.models.detector_specialist()
                    pass3 = sorted(gdino.detect(rgb, prompts=D2_PRIMARY_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))
                    gdino_frames_run += 1
                else:
                    pass3 = []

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

        # ---- Stage 2: Batched SAM 2.1 Segmentation + Hierarchical Association + Fast Lossless Views ----
        t0 = time.perf_counter()
        by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for o in raw_obs:
            by_frame[int(o["frame"])].append(o)

        assoc_by_id: dict[int, dict[str, Any]] = {}
        views_meta: dict[int, dict[str, Any]] = {}
        attr_by_id: dict[int, dict[str, Any]] = {}
        soft_imgs: dict[int, np.ndarray] = {}
        tight_imgs: dict[int, np.ndarray] = {}
        comp_imgs: dict[int, np.ndarray] = {}
        person_obs_skipped = 0
        furniture_obs_skipped = 0
        sam_enc_before = int(getattr(self.models._segmenter, "encoder_calls", 0))
        sam_hit_before = int(getattr(self.models._segmenter, "encoder_cache_hits", 0))

        def _boxes_within_margin(a: Sequence[float], b: Sequence[float], margin_px: float) -> bool:
            return (
                min(float(a[2]), float(b[2])) + margin_px >= max(float(a[0]), float(b[0]))
                and min(float(a[3]), float(b[3])) + margin_px >= max(float(a[1]), float(b[1]))
            )

        for fidx, fobs in sorted(by_frame.items()):
            rgb = frame_rgb_by_idx[fidx]
            h, w = rgb.shape[:2]

            # In tiered_realtime mode on multi-frame CCTV, skip empty standalone furniture anchors
            # (e.g. rows of empty waiting-room chairs) that are > 160 px away from every portable object.
            # Every chair/desk/table near ANY portable object stays 100% segmented & indexed for spatial queries!
            if self.indexing_tier == "tiered_realtime" and not is_short_clip:
                portable_boxes = [
                    o["box"]
                    for o in fobs
                    if o["label"] not in NON_PORTABLE_INDEX_CATEGORIES and o["label"] not in FURNITURE_ANCHOR_LABELS
                ]
                margin = max(160.0, 0.12 * math.hypot(w, h))
                kept_fobs: list[dict[str, Any]] = []
                for o in fobs:
                    if o["label"] in FURNITURE_ANCHOR_LABELS:
                        if any(_boxes_within_margin(o["box"], pb, margin) for pb in portable_boxes):
                            kept_fobs.append(o)
                        else:
                            o["skip_portable_index"] = True
                            o["is_scene_background"] = False
                            furniture_obs_skipped += 1
                    else:
                        kept_fobs.append(o)
                fobs = kept_fobs
                if not fobs:
                    continue

            sam_masks: dict[int, np.ndarray] = {}
            sam_scores: dict[int, float] = {}

            with burst("sam_frame"):
                if hasattr(self.models, "unload_verifier"):
                    self.models.unload_verifier()
                sam2 = self.models.segmenter()
                if self.enable_batched_sam and hasattr(sam2, "segment_boxes_batched"):
                    results = sam2.segment_boxes_batched(rgb, [o["box"] for o in fobs])
                else:
                    results = [sam2.segment_box(rgb, o["box"]) for o in fobs]

            for o, (mask, iou_sc) in zip(fobs, results):
                sam_masks[int(o["id"])] = mask
                sam_scores[int(o["id"])] = float(iou_sc)
                o["sam"] = round(float(iou_sc), 4)

            graph = associate_frame_observations(fobs, sam_masks, frame_w=w, frame_h=h)
            assoc_by_id.update(graph)

            for o in fobs:
                oid = int(o["id"])
                rec = graph[oid]
                o["is_scene_background"] = bool(rec["is_scene_background"])
                # In tiered_realtime mode, human detections serve strictly for occlusion/association
                # masking above and are NOT persisted as searchable portable objects (Section 5.7).
                if self.indexing_tier == "tiered_realtime" and o["label"] in NON_PORTABLE_INDEX_CATEGORIES:
                    o["skip_portable_index"] = True
                    person_obs_skipped += 1
                    continue
                o["skip_portable_index"] = False
                if o["is_scene_background"]:
                    continue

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

                p_tight = vid_dir / f"obs_{oid}_tight.png"
                p_comp = vid_dir / f"obs_{oid}_comp.png"
                p_soft = vid_dir / f"obs_{oid}_soft.png"
                io_futures.append(io_pool.submit(self._save_png, v["tight"], p_tight))
                io_futures.append(io_pool.submit(self._save_png, v["component_preserving_mask"], p_comp))
                io_futures.append(io_pool.submit(self._save_png, v["soft_mask"], p_soft))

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
                attr_by_id[oid] = extract_component_preserving_attributes(
                    v["component_preserving_mask"],
                    v["component_keep"],
                    obs_id=oid,
                    source_sha256=actual_sha,
                    frame=fidx,
                    extended_box=ext_box,
                    mask_hash=v["hashes"]["component_mask"],
                )
        sam_encoder_calls = int(getattr(self.models._segmenter, "encoder_calls", 0)) - sam_enc_before
        sam_encoder_cache_hits = int(getattr(self.models._segmenter, "encoder_cache_hits", 0)) - sam_hit_before
        stage_timings["segment_assoc_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 3: Versioned SigLIP 2 Base 384 (768-dim) Embeddings (chunked GPU bursts) ----
        t0 = time.perf_counter()
        active_obs = [
            o for o in raw_obs if not o.get("is_scene_background", False) and not o.get("skip_portable_index", False)
        ]
        active_ids = [int(o["id"]) for o in active_obs]
        soft_vecs: dict[int, np.ndarray] = {}
        tight_vecs: dict[int, np.ndarray] = {}
        chunk_sz = 16
        for start_i in range(0, len(active_ids), chunk_sz):
            sub_ids = active_ids[start_i : start_i + chunk_sz]
            with burst("embed_obs"):
                if hasattr(self.models, "unload_verifier"):
                    self.models.unload_verifier()
                embedder = self.models.embedder()
                # Batch soft + tight at bounded batch_size=16 to keep VRAM well below WDDM spill cliff
                combined_imgs = [soft_imgs[i] for i in sub_ids] + [tight_imgs[i] for i in sub_ids]
                both_arr = embedder.encode_images(combined_imgs, batch_size=16)
            half_n = len(sub_ids)
            for idx_i, oid in enumerate(sub_ids):
                soft_vecs[oid] = both_arr[idx_i]
                tight_vecs[oid] = both_arr[half_n + idx_i]

        # Frame-level + 2x2 tile recall safeguard (mandatory across every active frame)
        tile_payloads: list[tuple[dict[str, Any], str, list[int], np.ndarray]] = []
        for fr in frames:
            rgb = fr["rgb"]
            h, w = rgb.shape[:2]
            boxes = _tile_boxes(w, h) if enable_tiles else [("full", [0, 0, w, h])]
            for tid, tb in boxes:
                x1, y1, x2, y2 = tb
                tile_payloads.append((fr, tid, tb, rgb[y1:y2, x1:x2]))

        frame_tile_records: list[dict[str, Any]] = []
        tile_chunk = 15
        for start_i in range(0, len(tile_payloads), tile_chunk):
            sub_tp = tile_payloads[start_i : start_i + tile_chunk]
            with burst("embed_tiles"):
                if hasattr(self.models, "unload_verifier"):
                    self.models.unload_verifier()
                embedder = self.models.embedder()
                tile_vecs = embedder.encode_images([tp[3] for tp in sub_tp], batch_size=16)
            for (fr, tid, tb, _), vec in zip(sub_tp, tile_vecs):
                fidx = int(fr["frame_idx"])
                frame_id = hashlib.sha256(
                    f"{video_id}:{actual_sha}:{fidx}:{tid}:{SIGLIP2_384_VERSION}".encode()
                ).hexdigest()[:32]
                frame_tile_records.append({
                    "frame_id": frame_id,
                    "camera_id": camera_id,
                    "video_id": video_id,
                    "source_sha256": actual_sha,
                    "source_video_path": str(vpath),
                    "frame_idx": fidx,
                    "timestamp_s": float(fr["timestamp_s"]),
                    "duration_s": duration_s,
                    "frame_path": frame_path_by_idx[fidx],
                    "tile_id": tid,
                    "tile_bbox_xyxy": [float(x) for x in tb],
                    "semantic_model": SIGLIP2_384_VERSION,
                    "semantic_vec": vec,
                })
        stage_timings["embed_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 4: Multi-Observation Tracking + Temporal Corroboration + Zero-Redecode RAFT ----
        t0 = time.perf_counter()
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

        obs_to_int_tid: dict[int, int] = {}
        obs_to_track: dict[int, dict[str, Any]] = {}
        for t_idx, tr in enumerate(tracks, 1):
            tr["int_track_id"] = t_idx
            for mid in tr["member_ids"]:
                obs_to_int_tid[int(mid)] = t_idx
                obs_to_track[int(mid)] = tr

        raft_calls = 0
        raft_pair_cache_hits = 0
        raft_pair_decode_fallbacks = 0
        flow_cache: dict[int, np.ndarray] = {}
        sampled_frame_indices = sorted(frame_rgb_by_idx.keys())
        obs_by_id = {int(o["id"]): o for o in raw_obs}

        def _selective_raft_flow(_vid: str, f_prev: int, f_curr: int, prev_box: Sequence[float]) -> dict[str, Any]:
            nonlocal raft_calls, raft_pair_cache_hits, raft_pair_decode_fallbacks
            if not self.enable_raft:
                return {}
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
                    pair: tuple[np.ndarray, np.ndarray] | None = None
                    if self.enable_single_pass_raft_cache and pf in raft_frame_cache and (pf + 1) in raft_frame_cache:
                        pair = (raft_frame_cache[pf], raft_frame_cache[pf + 1])
                        raft_pair_cache_hits += 1
                    else:
                        pair = self._decode_single_frame_pair(vpath, pf)
                        raft_pair_decode_fallbacks += 1
                    if pair is not None:
                        with burst("raft_flow"):
                            if hasattr(self.models, "unload_verifier"):
                                self.models.unload_verifier()
                            raft_net = self.models.flow()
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
        # Immediately release temporary RAFT neighbor frame cache from system RAM
        raft_frame_cache.clear()
        stage_timings["track_raft_s"] = round(time.perf_counter() - t0, 4)

        # ---- Stage 5: Portable-Object Representative PP-OCRv6 + Exact & Stationary Caching (CPU) ----
        t0 = time.perf_counter()
        ocr_invocations = 0
        ocr_cache_hits_run = 0
        ocr_stationary_hits_run = 0
        ocr_by_id: dict[int, dict[str, Any]] = {}
        frame_area = max(1.0, float(frame_w * frame_h))

        def _ocr_category_eligible(oid: int) -> bool:
            if self.indexing_tier == "full_d2":
                return True
            o = obs_by_id[oid]
            if o["label"] in NON_TEXT_OCR_CATEGORIES:
                return False
            if (box_area(o["extended_box"]) / frame_area) > 0.45:
                return False
            # On continuous multi-frame CCTV, skip CPU OCR on small/blurry luggage unless sharp & large
            if not is_short_clip and o["label"] in LOW_TEXT_LUGGAGE_CATEGORIES:
                q = o.get("quality") or {}
                has_child = bool(assoc_by_id.get(oid, {}).get("interior_components"))
                if not has_child and (
                    float(q.get("pixel_area", 0.0)) < 20000.0 or float(q.get("sharpness_laplacian", 0.0)) < 120.0
                ):
                    return False
            return True

        if enable_ocr and active_ids:
            ocr_engine = self.models.ocr()
            selected_for_ocr: set[int] = set()
            if use_rep_ocr:
                for tr in tracks:
                    text_cands = [
                        int(mid)
                        for mid in tr["member_ids"]
                        if obs_by_id[int(mid)]["quality"].get("can_resolve_text", False)
                        and obs_by_id[int(mid)]["fraction"] >= 0.50
                        and _ocr_category_eligible(int(mid))
                    ]
                    if text_cands:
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
                    for rep_id in list(selected_for_ocr):
                        if rep_id in tr["member_ids"]:
                            for ch in assoc_by_id[rep_id]["interior_components"]:
                                cid = int(ch["other_id"])
                                if cid in comp_imgs:
                                    selected_for_ocr.add(cid)
                tracked_ids = {int(mid) for tr in tracks for mid in tr["member_ids"]}
                singleton_min_conf = 0.28 if (self.indexing_tier == "tiered_realtime" and not is_short_clip) else 0.0
                for oid in active_ids:
                    if (
                        oid not in tracked_ids
                        and obs_by_id[oid]["quality"].get("can_resolve_text", False)
                        and _ocr_category_eligible(oid)
                        and float(obs_by_id[oid].get("conf", 0.0)) >= singleton_min_conf
                    ):
                        selected_for_ocr.add(oid)
            else:
                selected_for_ocr = {oid for oid in active_ids if _ocr_category_eligible(oid)}

            def _run_cached_ocr(oid: int) -> str:
                nonlocal ocr_invocations, ocr_cache_hits_run, ocr_stationary_hits_run
                mhash = views_meta[oid]["hashes"]["component_mask"]
                if not bypass_ocr_cache:
                    cached = self.ocr_cache.get(mhash)
                    if cached is not None:
                        ocr_cache_hits_run += 1
                        return cached
                    if self.indexing_tier == "tiered_realtime":
                        o = obs_by_id[oid]
                        stat_hit = self.stationary_ocr_cache.lookup(
                            camera_id=camera_id,
                            label=o["label"],
                            box=o["extended_box"],
                            vec=soft_vecs.get(oid),
                            crop_rgb=comp_imgs[oid],
                        )
                        if stat_hit is not None:
                            ocr_stationary_hits_run += 1
                            self.ocr_cache.put(mhash, stat_hit)
                            return stat_hit
                txt = ocr_engine.read_text(comp_imgs[oid])
                ocr_invocations += 1
                self.ocr_cache.put(mhash, txt)
                if self.indexing_tier == "tiered_realtime":
                    o = obs_by_id[oid]
                    self.stationary_ocr_cache.store(
                        camera_id=camera_id,
                        label=o["label"],
                        box=o["extended_box"],
                        vec=soft_vecs.get(oid),
                        crop_rgb=comp_imgs[oid],
                        text=txt,
                    )
                return txt

            raw_ocr_text: dict[int, str] = {}
            for oid in sorted(selected_for_ocr):
                if oid in comp_imgs:
                    raw_ocr_text[oid] = _run_cached_ocr(oid)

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

        # ---- Stage 6a: Build Serializable Observation & Track Records (pure CPU, outside DB txn) ----
        t0 = time.perf_counter()
        child_component_ids: set[int] = set()
        for oid, rec in assoc_by_id.items():
            parent_o = obs_by_id.get(int(oid))
            if (
                parent_o is None
                or rec["is_scene_background"]
                or parent_o.get("skip_portable_index", False)
                or float(parent_o.get("sam", 0.0)) < 0.50
                or float(parent_o.get("fraction", 0.0)) < 0.50
            ):
                continue
            for ch in rec["interior_components"] + rec["attached_top_components"]:
                child_component_ids.add(int(ch["other_id"]))

        observation_records: list[IndexedObservation] = []
        active_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for o in active_obs:
            active_by_frame[int(o["frame"])].append(o)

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

            same_f = [z for z in active_by_frame[fidx] if float(z.get("sam", 0.0)) >= 0.50]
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

            observation_records.append(
                IndexedObservation(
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
            )

        track_history_records: list[dict[str, Any]] = []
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
            track_history_records.append({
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
            })
        stage_timings["build_records_s"] = round(time.perf_counter() - t0, 4)

        # Ensure all overlapped lossless PNG writes finished cleanly before persistence/search
        t_io = time.perf_counter()
        for fut in io_futures:
            fut.result()
        stage_timings["png_io_wait_s"] = round(time.perf_counter() - t_io, 4)

        if self.unload_after_index:
            self.models.unload_indexing_models()

        tiles_per_frame = 5 if enable_tiles else 1
        base_report: dict[str, Any] = {
            "status": "complete",
            "stack_version": GATE_D2_STACK_VERSION,
            "semantic_model": SIGLIP2_384_VERSION,
            "indexing_tier": self.indexing_tier,
            "motion_sampling_enabled": self.enable_motion_sampling and self.indexing_tier != "full_d2",
            "motion_summary": motion_summary,
            "video_id": video_id,
            "camera_id": camera_id,
            "source_sha256": actual_sha,
            "duration_seconds": duration_s,
            "fps": round(fps, 3),
            "sample_every_seconds": float(sample_every_seconds),
            # Reconciled Task 6 frame & tile accounting:
            "frames_sampled_at_stride": frames_sampled_at_stride,
            "active_frames_processed": len(frames),
            "static_frames_skipped": frames_sampled_at_stride - len(frames),
            "frames_sampled": len(frames),  # backward-compatible alias for active_frames_processed
            "tiles_per_processed_frame": tiles_per_frame,
            "frame_tile_rows_indexed": len(frame_tile_records),
            "frame_tiles_indexed": len(frame_tile_records),  # backward-compatible alias
            "observations_indexed": len(observation_records),
            "tracks_indexed": len(track_history_records),
            "gdino_frames_run": gdino_frames_run,
            "sam_encoder_calls": sam_encoder_calls,
            "sam_encoder_cache_hits": sam_encoder_cache_hits,
            "person_obs_skipped": person_obs_skipped,
            "furniture_obs_skipped": furniture_obs_skipped,
            "raft_flow_calls": raft_calls,
            "raft_pair_cache_hits": raft_pair_cache_hits,
            "raft_pair_decode_fallbacks": raft_pair_decode_fallbacks,
            "ocr_invocations": ocr_invocations,
            "ocr_cache_hits": ocr_cache_hits_run,
            "ocr_stationary_cache_hits": ocr_stationary_hits_run,
            "representative_ocr_enabled": use_rep_ocr,
            "stage_timings_s": stage_timings,
        }
        return {
            "empty": False,
            "t_start": t_start,
            "report": base_report,
            "frame_tile_records": frame_tile_records,
            "observation_records": observation_records,
            "track_history_records": track_history_records,
        }

    def persist_index_bundle(self, bundle: dict[str, Any], *, store: Any | None = None) -> dict[str, Any]:
        """Persist prepared frame tiles, observations, and tracks atomically into ``store``."""
        target = store if store is not None else self.store
        report = dict(bundle["report"])
        if bundle.get("empty"):
            return report

        t0 = time.perf_counter()
        if hasattr(target, "_connect"):
            # Execute all upserts inside ONE single DB transaction (eliminates 500+ per-row commits/fsyncs!)
            with target._connect() as conn:
                batch_writer = copy.copy(target)
                batch_writer._connect = lambda *a, **kw: nullcontext(conn)
                for ft in bundle["frame_tile_records"]:
                    batch_writer.upsert_frame_embedding(**ft)
                for obs in bundle["observation_records"]:
                    batch_writer.upsert_observation(obs)
                for tr in bundle["track_history_records"]:
                    batch_writer.upsert_track_history(tr)
        else:
            for ft in bundle["frame_tile_records"]:
                target.upsert_frame_embedding(**ft)
            for obs in bundle["observation_records"]:
                target.upsert_observation(obs)
            for tr in bundle["track_history_records"]:
                target.upsert_track_history(tr)
        persist_s = round(time.perf_counter() - t0, 4)

        timings = dict(report.get("stage_timings_s") or {})
        timings["persist_s"] = persist_s
        report["stage_timings_s"] = timings

        total_s = round(time.perf_counter() - float(bundle["t_start"]), 4)
        duration_s = float(report.get("duration_seconds") or 0.0)
        active_n = int(report.get("active_frames_processed") or 0)
        report["elapsed_seconds"] = total_s
        report["effective_fps"] = round(active_n / max(total_s, 1e-6), 4)
        report["realtime_factor"] = round(duration_s / max(total_s, 1e-6), 4) if duration_s > 0 else 0.0
        return report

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
        gpu_burst_cm: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Idempotently index a video into persistent PostgreSQL/SQLite observations, frames, and tracks."""
        bundle = self.prepare_index_bundle(
            video_path,
            video_id=video_id,
            camera_id=camera_id,
            sample_every_seconds=sample_every_seconds,
            enable_tiles=enable_tiles,
            enable_ocr=enable_ocr,
            max_frames=max_frames,
            expected_sha256=expected_sha256,
            representative_ocr_only=representative_ocr_only,
            bypass_ocr_cache=bypass_ocr_cache,
            gpu_burst_cm=gpu_burst_cm,
        )
        return self.persist_index_bundle(bundle, store=self.store)
