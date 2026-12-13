"""Dedicated Single-GPU Vision Worker HTTP RPC + Durable Job Consumer (M-02).

Runs inside the Docker ``vision-worker`` container (or standalone on Windows/Linux GPU hosts)
so that:
1. One worker owns the fine-grained model pool. Other processes may retain CUDA allocations.
2. Interactive fine-grained search & reference-image requests take priority at job boundaries.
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
from typing import Any, Literal
import inspect

from contextlib import contextmanager
from src.fine_grained.admission import Busy, admission, admission_or_idle
from fastapi import FastAPI, HTTPException, Request
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from src.fine_grained.gpu_manager import get_gpu_manager, read_nvml_stats
from src.fine_grained.worker_integration import (
    GPUPrioritySlot,
    build_active_engine,
    build_default_hybrid_engine,
    get_gpu_scheduler_stats,
    interactive_demand,
    is_interactive_pending,
    open_observation_store,
)

logger = logging.getLogger(__name__)


class InternalSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, max_length=1000)
    camera_ids: list[str] = Field(min_length=1)
    video_ids: list[str] | None = None
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, ge=0.0)
    limit: int = Field(default=10, ge=1, le=50)
    use_reranker: bool = True
    enable_deep_fallback: bool = False
    verification_strategy: Literal["hybrid_staged", "fixed4_diverse", "adaptive_d1"] | None = None
    bypass_cache: bool = False


class InternalReferenceImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_png_b64: str = Field(..., min_length=16, max_length=20_000_000)
    camera_ids: list[str] = Field(min_length=1)
    video_ids: list[str] | None = None
    limit: int = Field(default=10, ge=1, le=50)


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
                engine_holder["engine"] = build_active_engine(fg_store)
            return engine_holder["engine"]

    def _verify_internal_auth(request: Request) -> None:
        if not token or token.startswith("CHANGE_ME"):
            raise HTTPException(503, "Worker authentication unavailable")
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer ") or not hmac.compare_digest(auth[7:], token):
            raise HTTPException(401, "Invalid internal vision-worker bearer token")

    search_slots = max(1, int(os.environ.get("JARVISTRACE_SEARCH_CONCURRENCY", "8")))
    interactive_wait_s = max(1.0, float(os.environ.get("JARVISTRACE_INTERACTIVE_WAIT_S", "15.0")))
    queue = threading.BoundedSemaphore(search_slots)
    warm: dict[str, Any] = {"state": "disabled"}

    @contextmanager
    def interactive():
        if not queue.acquire(blocking=False):
            raise HTTPException(503, "Inference busy", headers={"Retry-After": "2"})
        try:
            # Advertise in-process interactive demand FIRST so background GPU bursts yield in <400ms
            with interactive_demand(), admission(interactive_wait_s), GPUPrioritySlot(high_priority=True):
                yield _get_engine()
        except Busy:
            raise HTTPException(503, "Inference busy", headers={"Retry-After": "2"}) from None
        finally:
            queue.release()

    if os.getenv("JARVISTRACE_WARM_CLIP") == "1" or os.getenv("JARVISTRACE_WARM_VLM") == "1":
        @app.on_event("startup")
        def prewarm():
            started = time.monotonic()
            try:
                with admission(15), GPUPrioritySlot():
                    eng = _get_engine()
                    t_clip = time.monotonic()
                    eng._acquire_adapter("embedder", eng.embedder, estimated_vram_mb=850.0)
                    eng.embedder.encode_texts(["object"])
                    warm["warm_clip_s"] = round(time.monotonic() - t_clip, 4)
                    if os.getenv("JARVISTRACE_WARM_VLM") == "1" and hasattr(eng, "models") and hasattr(eng.models, "verifier"):
                        t_vlm = time.monotonic()
                        eng.models.verifier()
                        warm["warm_vlm_s"] = round(time.monotonic() - t_vlm, 4)
                warm.update(state="ready")
            except Exception as exc:
                warm.update(state="deferred", reason=type(exc).__name__)
            warm.update(seconds=round(time.monotonic() - started, 4))

    def _job_loop() -> None:
        import uuid
        worker_id = uuid.uuid4().hex
        while not stop_event.is_set():
            if not hasattr(fg_store, "claim_fg_job"):
                stop_event.wait(5.0)
                continue
            if is_interactive_pending():
                stop_event.wait(0.15)
                continue
            job = None
            try:
                eng = _get_engine()
                if hasattr(eng, "prepare_index_bundle") and hasattr(eng, "persist_index_bundle"):
                    # Briefly gate job claiming on cross-process admission, then release so
                    # publish_claim() yields cooperatively at every ~250-450ms GPU micro-burst!
                    with admission_or_idle() as allowed:
                        if not allowed:
                            stop_event.wait(0.25)
                            continue
                        job = fg_store.claim_fg_job(worker_id)
                    if job is not None:
                        from src.fine_grained.worker_integration import publish_claim
                        publish_claim(fg_store, eng, job, worker_id)
                else:
                    with admission():
                        job = fg_store.claim_fg_job(worker_id)
                        if job is not None:
                            from src.fine_grained.worker_integration import publish_claim
                            publish_claim(fg_store, eng, job, worker_id)
                if job is None:
                    stop_event.wait(1.0)
            except Busy:
                stop_event.wait(0.5)
            except Exception as exc:
                logger.error("Background vision-worker job %s failed: %s", job and job["job_id"], type(exc).__name__)
                try:
                    if job is not None:
                        fg_store.finish_fg_job(
                            job["job_id"], worker_id, status="failed", error_message=type(exc).__name__
                        )
                except Exception as failure:
                    logger.error("Lease recovery required: %s", type(failure).__name__)
                stop_event.wait(2.0)

    if start_background_loop or os.environ.get("JARVISTRACE_VISION_JOB_LOOP") == "1":
        t = threading.Thread(target=_job_loop, name="fg-vision-job-loop", daemon=True)
        @app.on_event("startup")
        def start():
            t.start()

        @app.on_event("shutdown")
        def stop():
            stop_event.set()
            t.join(timeout=10)
            if t.is_alive():
                logger.warning('Shutdown deadline reached, pending jobs require lease recovery')

    @app.get("/internal/health")
    def internal_health(request: Request) -> dict[str, Any]:
        _verify_internal_auth(request)
        root = Path(__file__).resolve().parents[2]
        disk = shutil.disk_usage(root)
        d2_index = fg_store.d2_stats() if hasattr(fg_store, "d2_stats") else {}
        return {
            "status": "ok", "warmup": dict(warm),
            "service": "vision-worker",
            "retrieval_stack": os.environ.get("JARVISTRACE_RETRIEVAL_STACK", "d2"),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "offline_mode": os.environ.get("HF_HUB_OFFLINE") == "1",
            "gpu_manager": get_gpu_manager().status(),
            "gpu_scheduler": get_gpu_scheduler_stats(),
            "gpu_nvml": read_nvml_stats(),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "fine_grained_index": fg_store.stats(),
            "d2_vector_index": d2_index,
        }

    @app.post("/internal/search/fine-grained")
    def internal_search(body: InternalSearchRequest, request: Request) -> dict[str, Any]:
        _verify_internal_auth(request)
        with interactive() as eng:
            kwargs: dict[str, Any] = dict(
                camera_ids=body.camera_ids,
                video_ids=body.video_ids,
                start_seconds=body.start_seconds,
                end_seconds=body.end_seconds,
                limit=body.limit,
                use_reranker=body.use_reranker,
                enable_deep_fallback=body.enable_deep_fallback,
            )
            sig = inspect.signature(eng.search_text)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if body.verification_strategy is not None and (has_var_kw or "verification_strategy" in sig.parameters):
                kwargs["verification_strategy"] = body.verification_strategy
            if body.bypass_cache and (has_var_kw or "bypass_cache" in sig.parameters):
                kwargs["bypass_cache"] = True
            return eng.search_text(body.query, **kwargs)

    @app.post("/internal/search/reference-image")
    def internal_reference_image(body: InternalReferenceImageRequest, request: Request) -> dict[str, Any]:
        _verify_internal_auth(request)
        with interactive() as eng:
            try:
                raw = base64.b64decode(body.image_png_b64, validate=True)
                with Image.open(BytesIO(raw)) as im:
                    if im.width * im.height > 16000000:
                        raise ValueError("Reference too large")
                    rgb = np.asarray(im.convert("RGB"))
            except Exception:
                raise HTTPException(422, "Invalid encoded reference image") from None
            return eng.search_reference_image(
                rgb,
                camera_ids=body.camera_ids,
                video_ids=body.video_ids,
                limit=body.limit,
            )

    return app
