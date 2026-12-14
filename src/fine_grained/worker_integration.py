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
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Callable

from src.fine_grained.admission import Busy, admission
from src.fine_grained.gpu_manager import GPUResourceManager, get_gpu_manager
from src.fine_grained.observation_store import ObservationStore

logger = logging.getLogger(__name__)

# Process-wide cooperative GPU coordinator: interactive search preempts background indexing
# between sub-second GPU micro-bursts (never holding locks across multi-minute indexing jobs).
_GPU_COORD_LOCK = threading.RLock()
_INTERACTIVE_WAITERS = 0
_INTERACTIVE_COND = threading.Condition(_GPU_COORD_LOCK)
_BUSY = False

_SCHED_STATS: dict[str, Any] = {
    "bursts_executed": 0,
    "interactive_yields": 0,
    "interactive_requests": 0,
    "total_burst_ms": 0.0,
    "max_burst_ms": 0.0,
}


def get_gpu_scheduler_stats() -> dict[str, Any]:
    with _GPU_COORD_LOCK:
        n = int(_SCHED_STATS["bursts_executed"])
        return {
            "bursts_executed": n,
            "interactive_yields": int(_SCHED_STATS["interactive_yields"]),
            "interactive_requests": int(_SCHED_STATS["interactive_requests"]),
            "interactive_waiters_now": int(_INTERACTIVE_WAITERS),
            "gpu_slot_busy_now": bool(_BUSY),
            "avg_burst_ms": round(float(_SCHED_STATS["total_burst_ms"]) / n, 2) if n > 0 else 0.0,
            "max_burst_ms": round(float(_SCHED_STATS["max_burst_ms"]), 2),
        }


def is_interactive_pending() -> bool:
    with _GPU_COORD_LOCK:
        return _INTERACTIVE_WAITERS > 0


@contextmanager
def interactive_demand():
    """Advertise interactive search demand BEFORE waiting on cross-process admission."""
    global _INTERACTIVE_WAITERS
    with _INTERACTIVE_COND:
        _INTERACTIVE_WAITERS += 1
        _SCHED_STATS["interactive_requests"] = int(_SCHED_STATS["interactive_requests"]) + 1
        _INTERACTIVE_COND.notify_all()
    try:
        yield
    finally:
        with _INTERACTIVE_COND:
            _INTERACTIVE_WAITERS = max(0, _INTERACTIVE_WAITERS - 1)
            _INTERACTIVE_COND.notify_all()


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
                    _INTERACTIVE_WAITERS = max(0, _INTERACTIVE_WAITERS - 1)
        return self

    def __exit__(self, *_exc: Any) -> None:
        global _BUSY
        with _INTERACTIVE_COND:
            _BUSY = False
            _INTERACTIVE_COND.notify_all()


@contextmanager
def background_gpu_burst(
    stage_name: str = "",
    *,
    poll_interval_s: float = 0.04,
    max_wait_s: float | None = None,
    use_cross_process_admission: bool = True,
):
    """Acquire the single GPU for ONE short background inference burst (~50-450 ms).

    Deadlock-free protocol: never blocks on a second lock while holding the first.
    Whenever an interactive search arrives (in-process ``_INTERACTIVE_WAITERS > 0`` OR
    cross-process PostgreSQL advisory lock ``(807134, 2)``), background indexing cleanly
    pauses between bursts and resumes as soon as the interactive request completes.
    """
    global _BUSY
    deadline = (time.monotonic() + max_wait_s) if max_wait_s is not None else None
    yielded_once = False
    while True:
        # 1. Wait cleanly in Python while GPU is busy or interactive work is pending.
        with _INTERACTIVE_COND:
            if _BUSY or _INTERACTIVE_WAITERS > 0:
                if not yielded_once and _INTERACTIVE_WAITERS > 0:
                    _SCHED_STATS["interactive_yields"] = int(_SCHED_STATS["interactive_yields"]) + 1
                    yielded_once = True
                wait_rem = (deadline - time.monotonic()) if deadline is not None else poll_interval_s
                if deadline is not None and wait_rem <= 0:
                    raise Busy(f"Background GPU burst timed out waiting for interactive search ({stage_name})")
                _INTERACTIVE_COND.wait(timeout=min(poll_interval_s, max(0.005, wait_rem)))
                continue

        # 2. Try non-blocking cross-process admission (PostgreSQL advisory locks).
        adm_cm = admission(0.0) if use_cross_process_admission else nullcontext()
        try:
            adm_cm.__enter__()
        except Busy:
            if not yielded_once:
                with _GPU_COORD_LOCK:
                    _SCHED_STATS["interactive_yields"] = int(_SCHED_STATS["interactive_yields"]) + 1
                yielded_once = True
            if deadline is not None and time.monotonic() >= deadline:
                raise Busy(f"Background GPU burst blocked by cross-process admission ({stage_name})") from None
            time.sleep(poll_interval_s)
            continue

        # 3. Non-blocking acquisition of local _BUSY; release admission immediately if contended.
        acquired_local = False
        with _INTERACTIVE_COND:
            if not _BUSY and _INTERACTIVE_WAITERS == 0:
                _BUSY = True
                acquired_local = True
            elif not yielded_once and _INTERACTIVE_WAITERS > 0:
                _SCHED_STATS["interactive_yields"] = int(_SCHED_STATS["interactive_yields"]) + 1
                yielded_once = True
        if not acquired_local:
            adm_cm.__exit__(None, None, None)
            time.sleep(poll_interval_s)
            continue

        # 4. Execute single short GPU burst and release locks in reverse order.
        t0 = time.perf_counter()
        try:
            yield
            return
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with _INTERACTIVE_COND:
                _BUSY = False
                _SCHED_STATS["bursts_executed"] = int(_SCHED_STATS["bursts_executed"]) + 1
                _SCHED_STATS["total_burst_ms"] = float(_SCHED_STATS["total_burst_ms"]) + dt_ms
                if dt_ms > float(_SCHED_STATS["max_burst_ms"]):
                    _SCHED_STATS["max_burst_ms"] = dt_ms
                _INTERACTIVE_COND.notify_all()
            adm_cm.__exit__(None, None, None)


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
    indexing_tier: str | None = None,
    enable_motion_sampling: bool | None = None,
    unload_after_index: bool | None = None,
    enable_representative_ocr: bool = True,
    enable_raft: bool = True,
    gpu_manager: GPUResourceManager | None = None,
) -> Any:
    """Construct the Gate D.2 runtime engine (OmDet+GDINO, SAM 2.1, SigLIP 2 384, Qwen3-VL, PP-OCRv6, RAFT)."""
    from src.fine_grained.d2_models import GateD2ModelPool
    from src.fine_grained.d2_search_service import GateD2RuntimeEngine

    det_mode = (detector_mode or os.environ.get("JARVISTRACE_D2_DETECTOR_MODE", "dual")).strip().lower()
    strat = (default_strategy or os.environ.get("JARVISTRACE_VERIFICATION_STRATEGY", "hybrid_staged")).strip().lower()
    tier = (indexing_tier or os.environ.get("JARVISTRACE_INDEXING_TIER", "tiered_realtime")).strip().lower()
    motion_on = (
        bool(enable_motion_sampling)
        if enable_motion_sampling is not None
        else os.environ.get("JARVISTRACE_MOTION_SAMPLING", "1").strip() == "1"
    )
    unload_on = (
        bool(unload_after_index)
        if unload_after_index is not None
        else os.environ.get("JARVISTRACE_UNLOAD_AFTER_INDEX", "0").strip() == "1"
    )
    pool = GateD2ModelPool(gpu_manager=gpu_manager or get_gpu_manager())
    return GateD2RuntimeEngine(
        store,
        models=pool,
        detector_mode=det_mode,
        default_strategy=strat,
        indexing_tier=tier,
        enable_motion_sampling=motion_on,
        unload_after_index=unload_on,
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
    """Publish indexing evidence and completion atomically, fenced by lease.

    For Gate D.2 engines exposing ``prepare_index_bundle`` / ``persist_index_bundle``,
    inference executes OUTSIDE the PostgreSQL transaction with cooperative per-burst GPU
    preemption (eliminating 100s+ DB row locks and interactive search 503s), then commits
    all rows + ``finish_fg_job`` (using ``clock_timestamp()``) in one atomic <300ms transaction.
    Legacy engines preserve the single-transaction path.
    """
    import copy
    from src.stage12 import app_setting, configured_path

    t_start_wall = time.time()
    t_start_mono = time.perf_counter()
    started_at_utc = datetime.now(timezone.utc).isoformat()
    created_epoch = float(job.get("created_at_epoch") or t_start_wall)
    claimed_epoch = float(job.get("claimed_at_epoch") or t_start_wall)
    queue_wait_s = max(0.0, claimed_epoch - created_epoch)

    payload = job.get("payload") or {}
    root = configured_path(app_setting("JARVISTRACE_STORAGE_ROOT", "scene-search-prototype/videos/managed"))

    if hasattr(engine, "prepare_index_bundle") and hasattr(engine, "persist_index_bundle"):
        # Step 1: Fast read-only recording binding & managed-path verification (closes DB immediately)
        with store._connect() as conn:
            row = conn.execute(
                """SELECT v.local_video_path FROM video_recordings v
                   JOIN app_recordings a USING(video_id)
                   WHERE v.video_id=%s AND v.camera_id=%s AND a.source_sha256=%s""",
                (job["video_id"], job["camera_id"], job["source_sha256"]),
            ).fetchone()
        if not row:
            raise ValueError("Recording binding mismatch")
        path = Path(row["local_video_path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("Unmanaged recording")

        # Step 2: Run indexing outside any open DB transaction with cooperative sub-second GPU bursts
        enable_ocr = bool(payload.get("enable_ocr", True))
        bundle = engine.prepare_index_bundle(
            path,
            video_id=job["video_id"],
            camera_id=job["camera_id"],
            sample_every_seconds=float(payload.get("sample_every_seconds", 2.0)),
            enable_tiles=True,
            enable_ocr=enable_ocr,
            max_frames=int(payload.get("max_frames", 120)),
            expected_sha256=job["source_sha256"],
            gpu_burst_cm=background_gpu_burst,
        )

        # Step 3: Single short atomic commit transaction fenced by FOR KEY SHARE + worker lease
        with store._connect() as conn:
            recheck = conn.execute(
                """SELECT v.local_video_path FROM video_recordings v
                   JOIN app_recordings a USING(video_id)
                   WHERE v.video_id=%s AND v.camera_id=%s AND a.source_sha256=%s
                   FOR KEY SHARE OF v, a""",
                (job["video_id"], job["camera_id"], job["source_sha256"]),
            ).fetchone()
            if not recheck:
                raise ValueError("Recording binding changed before commit")
            writer = copy.copy(store)
            writer._connect = lambda **kw: nullcontext(conn)
            report = engine.persist_index_bundle(bundle, store=writer)
            finished_wall = time.time()
            active_index_s = round(time.perf_counter() - t_start_mono, 4)
            report["job_timing"] = {
                "created_at_epoch": round(created_epoch, 4),
                "claimed_at_epoch": round(claimed_epoch, 4),
                "started_at_utc": started_at_utc,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "queue_wait_s": round(queue_wait_s, 4),
                "active_index_s": active_index_s,
                "total_delay_s": round(max(active_index_s, finished_wall - created_epoch), 4),
            }
            if not report.get("frames_sampled") or not writer.finish_fg_job(
                job["job_id"], worker_id, status="ready", result=report
            ):
                raise RuntimeError("Empty index or expired lease")
            return report

    # Legacy / test engine single-transaction fallback (preserves atomic rollback semantics)
    with GPUPrioritySlot(), store._connect() as conn:
        row = conn.execute("""SELECT v.local_video_path FROM video_recordings v
            JOIN app_recordings a USING(video_id)
            WHERE v.video_id=%s AND v.camera_id=%s AND a.source_sha256=%s
            FOR KEY SHARE OF v,a""", (job["video_id"], job["camera_id"], job["source_sha256"])).fetchone()
        if not row:
            raise ValueError("Recording binding mismatch")
        path = Path(row["local_video_path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("Unmanaged recording")
        writer = copy.copy(store)
        writer._connect = lambda **kw: nullcontext(conn)
        scoped = copy.copy(engine)
        scoped.store = writer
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
