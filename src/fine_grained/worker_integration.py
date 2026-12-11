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

# Process-wide cooperative GPU coordinator: interactive search preempts background indexing
_GPU_COORD_LOCK = threading.RLock()
_INTERACTIVE_WAITERS = 0
_INTERACTIVE_COND = threading.Condition(_GPU_COORD_LOCK)


class GPUPrioritySlot:
    """Cooperative priority lock ensuring search requests and background indexing share 1 GPU safely."""

    def __init__(self, *, high_priority: bool = False) -> None:
        self.high_priority = high_priority

    def __enter__(self) -> GPUPrioritySlot:
        global _INTERACTIVE_WAITERS
        _GPU_COORD_LOCK.acquire()
        if self.high_priority:
            _INTERACTIVE_WAITERS += 1
        else:
            # Background indexing yields politely whenever an interactive search is queued
            while _INTERACTIVE_WAITERS > 0:
                _INTERACTIVE_COND.wait(timeout=0.5)
        return self

    def __exit__(self, *_exc: Any) -> None:
        global _INTERACTIVE_WAITERS
        if self.high_priority:
            _INTERACTIVE_WAITERS = max(0, _INTERACTIVE_WAITERS - 1)
            if _INTERACTIVE_WAITERS == 0:
                _INTERACTIVE_COND.notify_all()
        _GPU_COORD_LOCK.release()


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
        weights = root / "scene-search-prototype" / "yolo11n.pt"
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
    eng = engine or build_default_hybrid_engine(store_obj, enable_ocr=enable_ocr)

    # Record durable job lifecycle in PostgreSQL when available
    job_rec = None
    worker_id = f"fg-worker-{os.getpid()}"
    if hasattr(store_obj, "enqueue_fg_job") and expected_source_sha256:
        job_rec = store_obj.enqueue_fg_job(
            job_type="index_recording",
            video_id=video_id,
            camera_id=str(cam),
            source_sha256=expected_source_sha256,
            payload={"source_video_path": str(vpath), "sample_every_seconds": sample_every_seconds},
        )
        claimed = store_obj.claim_fg_job(worker_id)
        if claimed is not None:
            job_rec = claimed

    try:
        with GPUPrioritySlot(high_priority=False):
            report = eng.index_video(
                vpath,
                video_id=video_id,
                camera_id=str(cam),
                sample_every_seconds=sample_every_seconds,
                enable_tiles=True,
                enable_ocr=enable_ocr,
                max_frames=max_frames,
            )
        if expected_source_sha256 and report.get("source_sha256") != expected_source_sha256:
            raise ValueError(
                f"Source SHA-256 mismatch for {video_id}: expected {expected_source_sha256[:12]}, got {report.get('source_sha256', '')[:12]}"
            )
        if job_rec and hasattr(store_obj, "finish_fg_job"):
            store_obj.finish_fg_job(job_rec["job_id"], worker_id, status="ready", result=report)
        return report
    except Exception as exc:
        logger.exception("Fine-grained indexing failed for %s (%s)", video_id, type(exc).__name__)
        if job_rec and hasattr(store_obj, "finish_fg_job"):
            store_obj.finish_fg_job(
                job_rec["job_id"], worker_id, status="failed", error_message=f"{type(exc).__name__}: {exc}"
            )
        raise
