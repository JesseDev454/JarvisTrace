"""Dedicated Single-GPU Vision Worker HTTP RPC + Durable Job Consumer (M-02).

Runs inside the Docker ``vision-worker`` container (or standalone on Windows/Linux GPU hosts)
so that:
1. Only ONE process holds the NVIDIA CUDA context and ``GPUResourceManager`` budget (5,800 MiB).
2. Interactive fine-grained search & reference-image requests preempt background indexing cleanly.
3. Durable PostgreSQL ``fg_inference_jobs`` are processed asynchronously with lease recovery and
   bounded retries without ever blocking or crashing live MediaMTX video recording.

Launch: ``uvicorn src.fine_grained.vision_worker_app:create_vision_worker_app --factory --host 0.0.0.0 --port 8780``
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hmac
from io import BytesIO
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from src.fine_grained.gpu_manager import get_gpu_manager, read_nvml_stats
from src.fine_grained.worker_integration import (
    GPUPrioritySlot,
    build_default_hybrid_engine,
    open_observation_store,
)

logger = logging.getLogger(__name__)


class InternalSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, max_length=1000)
    camera_ids: list[str] | None = None
    video_ids: list[str] | None = None
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, ge=0.0)
    limit: int = Field(default=10, ge=1, le=50)
    use_reranker: bool = True
    enable_deep_fallback: bool = False


class InternalReferenceImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_png_b64: str = Field(..., min_length=16, max_length=20_000_000)
    camera_ids: list[str] | None = None
    video_ids: list[str] | None = None
    limit: int = Field(default=10, ge=1, le=50)


class InternalIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video_id: str = Field(..., min_length=1, max_length=256)
    camera_id: str = Field(..., min_length=1, max_length=128)
    source_video_path: str = Field(..., min_length=1, max_length=1024)
    source_sha256: str = Field(default="", max_length=128)
    sample_every_seconds: float = Field(default=2.0, ge=0.25, le=30.0)
    max_frames: int = Field(default=120, ge=1, le=1000)
    synchronous: bool = False


def create_vision_worker_app(
    *,
    store: Any | None = None,
    engine: Any | None = None,
    internal_token: str | None = None,
    start_background_loop: bool = False,
) -> FastAPI:
    """Create the authenticated single-GPU vision-worker FastAPI service."""
    app = FastAPI(title="JARVIS Trace Vision Worker (Internal RPC)", docs_url=None, redoc_url=None)
    token = internal_token if internal_token is not None else os.environ.get("JARVISTRACE_INTERNAL_WORKER_TOKEN", "")
    fg_store = store or open_observation_store()
    engine_lock = threading.Lock()
    engine_holder: dict[str, Any] = {"engine": engine}
    stop_event = threading.Event()

    def _get_engine() -> Any:
        with engine_lock:
            if engine_holder["engine"] is None:
                engine_holder["engine"] = build_default_hybrid_engine(fg_store)
            return engine_holder["engine"]

    def _verify_internal_auth(request: Request) -> None:
        if not token:
            host = request.client.host if request.client else ""
            if host not in {"127.0.0.1", "::1", "testclient"}:
                raise HTTPException(403, "Internal worker token required for non-loopback requests")
            return
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer ") or not hmac.compare_digest(auth[7:], token):
            raise HTTPException(401, "Invalid internal vision-worker bearer token")

    def _job_loop() -> None:
        worker_id = f"vision-worker-{os.getpid()}"
        while not stop_event.is_set():
            if not hasattr(fg_store, "claim_fg_job"):
                stop_event.wait(5.0)
                continue
            try:
                job = fg_store.claim_fg_job(worker_id)
                if job is None:
                    stop_event.wait(2.0)
                    continue
                payload = job["payload"]
                eng = _get_engine()
                with GPUPrioritySlot(high_priority=False):
                    report = eng.index_video(
                        payload["source_video_path"],
                        video_id=job["video_id"],
                        camera_id=job["camera_id"],
                        sample_every_seconds=float(payload.get("sample_every_seconds", 2.0)),
                        enable_tiles=True,
                        enable_ocr=bool(payload.get("enable_ocr", False)),
                        max_frames=int(payload.get("max_frames", 120)),
                    )
                fg_store.finish_fg_job(job["job_id"], worker_id, status="ready", result=report)
            except Exception as exc:
                logger.exception("Background vision-worker job failed: %s", type(exc).__name__)
                try:
                    if "job" in locals() and job is not None:
                        fg_store.finish_fg_job(
                            job["job_id"], worker_id, status="failed", error_message=f"{type(exc).__name__}: {exc}"
                        )
                except Exception:
                    pass
                stop_event.wait(2.0)

    if start_background_loop or os.environ.get("JARVISTRACE_VISION_JOB_LOOP") == "1":
        t = threading.Thread(target=_job_loop, name="fg-vision-job-loop", daemon=True)
        t.start()

    @app.get("/internal/health")
    def internal_health(request: Request) -> dict[str, Any]:
        _verify_internal_auth(request)
        root = Path(__file__).resolve().parents[2]
        disk = shutil.disk_usage(root)
        return {
            "status": "ok",
            "service": "vision-worker",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "offline_mode": os.environ.get("HF_HUB_OFFLINE") == "1",
            "gpu_manager": get_gpu_manager().status(),
            "gpu_nvml": read_nvml_stats(),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "fine_grained_index": fg_store.stats(),
        }

    @app.post("/internal/search/fine-grained")
    def internal_search(body: InternalSearchRequest, request: Request) -> dict[str, Any]:
        _verify_internal_auth(request)
        eng = _get_engine()
        with GPUPrioritySlot(high_priority=True):
            return eng.search_text(
                body.query,
                camera_ids=body.camera_ids,
                video_ids=body.video_ids,
                start_seconds=body.start_seconds,
                end_seconds=body.end_seconds,
                limit=body.limit,
                use_reranker=body.use_reranker,
                enable_deep_fallback=body.enable_deep_fallback,
            )

    @app.post("/internal/search/reference-image")
    def internal_reference_image(body: InternalReferenceImageRequest, request: Request) -> dict[str, Any]:
        _verify_internal_auth(request)
        try:
            raw = base64.b64decode(body.image_png_b64)
            with Image.open(BytesIO(raw)) as im:
                rgb = np.asarray(im.convert("RGB"))
        except Exception:
            raise HTTPException(422, "Invalid encoded reference image") from None
        eng = _get_engine()
        with GPUPrioritySlot(high_priority=True):
            return eng.search_reference_image(
                rgb,
                camera_ids=body.camera_ids,
                video_ids=body.video_ids,
                limit=body.limit,
            )

    @app.post("/internal/index/recording")
    def internal_index_recording(body: InternalIndexRequest, request: Request) -> dict[str, Any]:
        _verify_internal_auth(request)
        if not body.synchronous and hasattr(fg_store, "enqueue_fg_job"):
            queued = fg_store.enqueue_fg_job(
                job_type="index_recording",
                video_id=body.video_id,
                camera_id=body.camera_id,
                source_sha256=body.source_sha256,
                payload={
                    "source_video_path": body.source_video_path,
                    "sample_every_seconds": body.sample_every_seconds,
                    "max_frames": body.max_frames,
                },
            )
            return {"mode": "queued", **queued}
        eng = _get_engine()
        with GPUPrioritySlot(high_priority=False):
            report = eng.index_video(
                body.source_video_path,
                video_id=body.video_id,
                camera_id=body.camera_id,
                sample_every_seconds=body.sample_every_seconds,
                enable_tiles=True,
                enable_ocr=False,
                max_frames=body.max_frames,
            )
        return {"mode": "synchronous", **report}

    return app
