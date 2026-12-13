"""Production integration bridging stage12_worker / continuous_segments to fine-grained indexing.

Provides:
- Unified store factory selecting PostgreSQL (0011 schema) or SQLite WAL cleanly.
- Single-GPU priority lock shared between background indexing and interactive search.
- Retry-safe, idempotent recording indexing helper that never interrupts recording
  or corrupts legacy workspace state if AI inference degrades.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable

from src.fine_grained.gpu_manager import GPUResourceManager, get_gpu_manager
from src.fine_grained.observation_store import ObservationStore

logger = logging.getLogger(__name__)

# Process-wide cooperative GPU coordinator: interactive search goes first at job boundaries
_GPU_COORD_LOCK = threading.RLock()
_INTERACTIVE_WAITERS = 0
_INTERACTIVE_COND = threading.Condition(_GPU_COORD_LOCK)


class GPUPrioritySlot:
    """Cooperative priority lock ensuring search requests and background indexing share 1 GPU safely."""

    def __init__(self, *, high_priority: bool = False) -> None:
        self.high_priority = high_priority

    def __enter__(self) -> GPUPrioritySlot:
        global _INTERACTIVE_WAITERS
        global _BUSY
        with _INTERACTIVE_COND:
            if self.high_priority:
                _INTERACTIVE_WAITERS += 1
                _INTERACTIVE_COND.notify_all()
            try:
                _INTERACTIVE_COND.wait_for(lambda: not _BUSY and (self.high_priority or not _INTERACTIVE_WAITERS))
                _BUSY = True
            finally:
                if self.high_priority:
                    _INTERACTIVE_WAITERS -= 1
        return self

    def __exit__(self, *_exc: Any) -> None:
        global _BUSY
        with _INTERACTIVE_COND:
            _BUSY = False
            _INTERACTIVE_COND.notify_all()


_BUSY = False


def open_observation_store(
    *,
    db_path: Path | None = None,
    pg_connect: Callable[..., Any] | None = None,
    schema: str = "public",
    backend: str | None = None,
) -> Any:
    """Open either PostgresObservationStore or SQLite ObservationStore transparently."""
    chosen = (backend or os.environ.get("JARVISTRACE_FG_BACKEND", "auto")).strip().lower()
    if pg_connect is not None or chosen == "postgres":
        from src.fine_grained.pg_store import PostgresObservationStore
        art_root = db_path.parent if db_path is not None else Path(
            os.environ.get("JARVISTRACE_FG_ARTIFACTS", "outputs/fine_grained")
        )
        return PostgresObservationStore(connect=pg_connect, schema=schema, artifacts_root=art_root)

    root = Path(__file__).resolve().parents[2]
    resolved_path = db_path or Path(
        os.environ.get("JARVISTRACE_FG_DB", str(root / "outputs" / "fine_grained" / "observations.sqlite3"))
    )
    return ObservationStore(resolved_path)


def build_default_hybrid_engine(
    store: Any,
    *,
    enable_deep_detector: bool = True,
    enable_ocr: bool = True,
    gpu_manager: GPUResourceManager | None = None,
) -> Any:
    """Construct the production HybridCCTVRetrievalEngine using offline verified checkpoints."""
    from src.eval_lab.adapters.attributes_ocr import OpenCVAttributeAdapter, PaddleOCRWorkerAdapter
    from src.eval_lab.adapters.detectors import GroundingDINODetectorAdapter, UltralyticsDetectorAdapter
    from src.eval_lab.adapters.embeddings import OpenCLIPAdapter, Qwen3VLRerankerAdapter
    from src.eval_lab.adapters.matching_seg_track import OpenCVLocalMatcher
    from src.fine_grained.hybrid_engine import HybridCCTVRetrievalEngine

    root = Path(__file__).resolve().parents[2]
    weights = root / "models" / "yolo11s.pt"
    if not weights.is_file():
        raise FileNotFoundError("Required YOLO11s weights missing")
    det = UltralyticsDetectorAdapter("yolo11s-960", weights, open_vocab=False, imgsz=960)
    emb = OpenCLIPAdapter("ViT-B-32", "laion2b_s34b_b79k")
    reranker = Qwen3VLRerankerAdapter(
        repo_id="Qwen/Qwen3-VL-2B-Instruct",
        revision="89644892e4d85e24eaac8bacfd4f463576704203",
        model_id="qwen3-vl-2b-instruct-logit-reranker",
        local_files_only=True,
    )
    deep_det = GroundingDINODetectorAdapter(local_files_only=True) if enable_deep_detector else None
    ocr = PaddleOCRWorkerAdapter() if enable_ocr else None
    return HybridCCTVRetrievalEngine(
        store,
        detector=det,
        embedder=emb,
        attribute_extractor=OpenCVAttributeAdapter(),
        ocr_engine=ocr,
        reranker=reranker,
        local_matcher=OpenCVLocalMatcher("sift"),
        deep_detector=deep_det,
        gpu_manager=gpu_manager or get_gpu_manager(),
    )


def build_gate_d2_engine(
    store: Any,
    *,
    detector_mode: str | None = None,
    default_strategy: str | None = None,
    enable_representative_ocr: bool = True,
    enable_raft: bool = True,
    gpu_manager: GPUResourceManager | None = None,
) -> Any:
    """Construct the Gate D.2 runtime engine (OmDet+GDINO, SAM 2.1, SigLIP 2 384, Qwen3-VL, PP-OCRv6, RAFT)."""
    from src.fine_grained.d2_models import GateD2ModelPool
    from src.fine_grained.d2_search_service import GateD2RuntimeEngine

    det_mode = (detector_mode or os.environ.get("JARVISTRACE_D2_DETECTOR_MODE", "dual")).strip().lower()
    strat = (default_strategy or os.environ.get("JARVISTRACE_VERIFICATION_STRATEGY", "hybrid_staged")).strip().lower()
    pool = GateD2ModelPool(gpu_manager=gpu_manager or get_gpu_manager())
    return GateD2RuntimeEngine(
        store,
        models=pool,
        detector_mode=det_mode,
        default_strategy=strat,
        enable_representative_ocr=enable_representative_ocr,
        enable_raft=enable_raft,
    )


def build_active_engine(
    store: Any,
    *,
    stack: str | None = None,
    enable_deep_detector: bool = True,
    enable_ocr: bool = True,
    gpu_manager: GPUResourceManager | None = None,
) -> Any:
    """Select active fine-grained retrieval stack (``d2`` default; ``legacy`` preserves Gate B OpenCLIP/YOLO11s)."""
    chosen = (stack or os.environ.get("JARVISTRACE_RETRIEVAL_STACK", "d2")).strip().lower()
    if chosen == "legacy":
        return build_default_hybrid_engine(
            store,
            enable_deep_detector=enable_deep_detector,
            enable_ocr=enable_ocr,
            gpu_manager=gpu_manager,
        )
    return build_gate_d2_engine(store, gpu_manager=gpu_manager)


def index_recording_fine_grained(
    video_id: str,
    *,
    source_video_path: str | Path | None = None,
    camera_id: str | None = None,
    expected_source_sha256: str | None = None,
    fg_store: Any | None = None,
    engine: Any | None = None,
    sample_every_seconds: float = 2.0,
    max_frames: int = 120,
    enable_ocr: bool = False,
) -> dict[str, Any]:
    """Idempotently index a recorded CCTV segment into the fine-grained store.

    Safe to call from ``stage12_worker.process_next`` and ``continuous_segments.SegmentProcessor``.
    Honors the cooperative GPU priority slot and verifies SHA-256 digest when supplied.
    """
    vpath = Path(source_video_path) if source_video_path is not None else None
    cam = camera_id
    if vpath is None or cam is None:
        from src.visual_index import VisualIndex
        rec = VisualIndex().recording(video_id)
        if rec is None:
            raise FileNotFoundError(f"Recording {video_id} not found in database")
        vpath = vpath or Path(rec["local_video_path"])
        cam = cam or str(rec["camera_id"])

    if not vpath.is_file():
        raise FileNotFoundError(f"Recording file missing on disk: {vpath}")

    store_obj = fg_store or open_observation_store()
    if hasattr(store_obj, "enqueue_fg_job"):
        if not expected_source_sha256:
            raise ValueError("Digest required for durable processing")
        return store_obj.enqueue_fg_job(
            job_type="index_recording", video_id=video_id, camera_id=str(cam),
            source_sha256=expected_source_sha256,
            payload={"sample_every_seconds": sample_every_seconds, "max_frames": max_frames},
        )
    eng = engine or build_active_engine(store_obj, enable_ocr=enable_ocr)
    with GPUPrioritySlot():
        return eng.index_video(vpath, video_id=video_id, camera_id=str(cam),
                               sample_every_seconds=sample_every_seconds, enable_tiles=True,
                               enable_ocr=enable_ocr, max_frames=max_frames,
                               expected_sha256=expected_source_sha256)


def publish_claim(store, engine, job, worker_id):
    """One transaction publishes evidence and completion or neither, fenced by lease."""
    import copy
    from contextlib import nullcontext
    from src.stage12 import configured_path, app_setting

    with GPUPrioritySlot(), store._connect() as conn:
        row = conn.execute("""SELECT v.local_video_path FROM video_recordings v
            JOIN app_recordings a USING(video_id)
            WHERE v.video_id=%s AND v.camera_id=%s AND a.source_sha256=%s
            FOR KEY SHARE OF v,a""", (job["video_id"], job["camera_id"], job["source_sha256"])).fetchone()
        if not row:
            raise ValueError("Recording binding mismatch")
        root = configured_path(app_setting("JARVISTRACE_STORAGE_ROOT","scene-search-prototype/videos/managed"))
        path = Path(row["local_video_path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("Unmanaged recording")
        writer = copy.copy(store)
        writer._connect = lambda **kw: nullcontext(conn)
        scoped = copy.copy(engine)
        scoped.store = writer
        payload = job["payload"]
        is_d2 = hasattr(scoped, "indexer") and hasattr(scoped, "searcher")
        enable_ocr = bool(payload.get("enable_ocr", is_d2))
        report = scoped.index_video(path, video_id=job["video_id"], camera_id=job["camera_id"],
            sample_every_seconds=float(payload.get("sample_every_seconds", 2.0)),
            enable_tiles=True, enable_ocr=enable_ocr, max_frames=int(payload.get("max_frames", 120)),
            expected_sha256=job["source_sha256"])
        if not report["frames_sampled"] or not writer.finish_fg_job(
                job["job_id"], worker_id, status="ready", result=report):
            raise RuntimeError("Empty index or expired lease")
        return report
