"""FastAPI router for Fine-Grained Retrieval, Reference-Image Search, Health & Security Audit (R11).

Integrates HybridCCTVRetrievalEngine into src/stage12.py with:
- Session authentication and per-camera RBAC scope enforcement
- Sliding-window per-actor rate limiting (Section 15)
- Structured JSONL audit logging (never logging credentials, tokens, or raw footage bytes)
- Strict input & upload validation (<= 10 MB reference image, PIL integrity verification)
"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import threading
from contextlib import nullcontext
import time
import inspect
from typing import Any, Callable, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from src.fine_grained.gpu_manager import get_gpu_manager, read_nvml_stats
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.query_parser import parse_query
from src.fine_grained.vision_rpc import RemoteVisionEngineClient
from src.fine_grained.worker_integration import (
    GPUPrioritySlot,
    build_active_engine,
    build_default_hybrid_engine,
    open_observation_store,
)

MAX_REF_IMAGE_BYTES = 10 * 1024 * 1024


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-user/IP rate limiter for GPU-backed search routes."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                raise HTTPException(429, "Search rate limit exceeded. Wait briefly before retrying.")
            q.append(now)


class AuditLogger:
    """Append-only structured security audit logger (PostgreSQL fg_security_audit_logs + JSONL)."""

    def __init__(self, log_path: Path, *, pg_store: Any | None = None) -> None:
        self.log_path = Path(log_path)
        self.pg_store = pg_store
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(
        self,
        *,
        actor_user_id: str | None,
        actor_role: str | None,
        action: str,
        outcome: str,
        camera_scope: list[str] | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        if self.pg_store is not None and hasattr(self.pg_store, "record_audit_log"):
            try:
                self.pg_store.record_audit_log(
                    actor_user_id=actor_user_id,
                    actor_role=actor_role,
                    action=action,
                    outcome=outcome,
                    camera_scope=camera_scope,
                    detail=detail,
                )
            except Exception:
                pass
        entry = {
            "occurred_at_utc": datetime.now(timezone.utc).isoformat(),
            "actor_user_id": actor_user_id,
            "actor_role": actor_role,
            "action": action,
            "camera_scope": sorted(camera_scope) if camera_scope is not None else ["all_authorized"],
            "outcome": outcome,
            "detail": detail or {},
        }
        line = json.dumps(entry, separators=(",", ":")) + "\n"
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line)

    def tail(self, limit: int = 100) -> list[dict[str, Any]]:
        if self.pg_store is not None and hasattr(self.pg_store, "tail_audit_logs"):
            try:
                rows = self.pg_store.tail_audit_logs(limit=limit)
                if rows:
                    return rows
            except Exception:
                pass
        if not self.log_path.is_file():
            return []
        with self._lock:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()[-limit:]
        out = []
        for ln in reversed(lines):
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
        return out


class FineGrainedSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, max_length=1000)
    camera_id: str | None = Field(default=None, max_length=128)
    video_id: str | None = Field(default=None, max_length=128)
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, ge=0.0)
    limit: int = Field(default=10, ge=1, le=50)
    use_reranker: bool = Field(default=True)
    enable_deep_fallback: bool = Field(default=False)
    verification_strategy: Literal["hybrid_staged", "fixed4_diverse", "adaptive_d1"] | None = Field(default=None)
    bypass_cache: bool = Field(default=False)


def build_fine_grained_router(
    *,
    current_user_fn: Callable[[Request], dict[str, Any]],
    allowed_cameras_fn: Callable[[dict[str, Any]], list[str] | None],
    engine_factory: Callable[[], Any] | None = None,
    fg_db_path: Path | None = None,
    audit_log_path: Path | None = None,
    rate_limit_per_min: int = 30,
    vision_worker_url: str | None = None,
    pg_store: Any | None = None,
) -> APIRouter:
    """Create the authenticated fine-grained retrieval, reference-image, health & audit router."""
    router = APIRouter()
    root = Path(__file__).resolve().parents[2]
    db_path = fg_db_path or Path(os.environ.get("JARVISTRACE_FG_DB", str(root / "outputs" / "fine_grained" / "observations.sqlite3")))
    worker_url = (
        vision_worker_url
        if vision_worker_url is not None
        else os.environ.get("JARVISTRACE_VISION_WORKER_URL", "").strip()
    )
    active_pg_store = pg_store
    if active_pg_store is None and os.environ.get("JARVISTRACE_FG_BACKEND", "").strip().lower() == "postgres":
        try:
            active_pg_store = open_observation_store(db_path=db_path, backend="postgres")
        except Exception:
            active_pg_store = None

    audit = AuditLogger(audit_log_path or (db_path.parent / "security_audit.jsonl"), pg_store=active_pg_store)
    limiter = SlidingWindowRateLimiter(max_requests=rate_limit_per_min, window_seconds=60.0)
    _engine_lock = threading.Lock()
    _engine_holder: dict[str, Any] = {"engine": None}

    def _get_engine():
        if engine_factory is not None:
            return engine_factory()
        with _engine_lock:
            if _engine_holder["engine"] is None:
                if worker_url:
                    _engine_holder["engine"] = RemoteVisionEngineClient(
                        worker_url,
                        internal_token=os.environ.get("JARVISTRACE_INTERNAL_WORKER_TOKEN", ""),
                    )
                else:
                    store = active_pg_store or open_observation_store(db_path=db_path)
                    _engine_holder["engine"] = build_active_engine(store)
            return _engine_holder["engine"]

    def _resolve_scope(user: dict[str, Any], requested_camera: str | None) -> list[str] | None:
        allowed = allowed_cameras_fn(user)
        if allowed is not None:
            if len(allowed) == 0:
                raise HTTPException(403, "No authorized cameras are assigned to your account")
            if requested_camera:
                if requested_camera not in allowed:
                    raise HTTPException(403, "Requested camera is outside your authorized camera scope")
                return [requested_camera]
            return list(allowed)
        return [requested_camera] if requested_camera else None

    @router.get("/api/system/health")
    def system_health(request: Request) -> dict[str, Any]:
        """Liveness check; detailed GPU/disk/index telemetry requires an authenticated administrator."""
        payload: dict[str, Any] = {
            "status": "ok",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            user = current_user_fn(request)
        except HTTPException:
            return payload
        if user.get("role") != "administrator":
            return payload
        if worker_url and engine_factory is None:
            try:
                remote = _get_engine().health()
                payload.update({k: v for k, v in remote.items() if k not in {"status", "timestamp_utc"}})
                payload["execution_mode"] = "remote_vision_worker"
                return payload
            except HTTPException as exc:
                payload["execution_mode"] = "remote_vision_worker_degraded"
                payload["vision_worker_error"] = exc.detail
                return payload
        mgr = get_gpu_manager()
        nvml = read_nvml_stats()
        disk = shutil.disk_usage(db_path.parent if db_path.parent.exists() else root)
        if active_pg_store is not None:
            idx_stats = active_pg_store.stats()
        elif db_path.is_file():
            idx_stats = ObservationStore(db_path).stats()
        else:
            idx_stats = {"observations": 0, "frame_tiles": 0, "tracks": 0, "videos": 0}
        payload.update({
            "execution_mode": "in_process",
            "offline_mode": os.environ.get("HF_HUB_OFFLINE") == "1",
            "gpu_manager": mgr.status(),
            "gpu_nvml": nvml,
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "fine_grained_index": idx_stats,
        })
        return payload

    @router.post("/api/search/parse-query")
    def parse_search_query(body: FineGrainedSearchRequest, request: Request) -> dict[str, Any]:
        """Preview structured query normalization (category, attributes, OCR, spatial, temporal)."""
        user = current_user_fn(request)
        _ = user
        return {"parsed": parse_query(body.query).to_dict()}

    @router.post("/api/search/fine-grained")
    def fine_grained_search(body: FineGrainedSearchRequest, request: Request) -> dict[str, Any]:
        user = current_user_fn(request)
        actor_id = str(user.get("id") or user.get("user_id") or "unknown")
        actor_role = str(user.get("role") or "investigator")
        limiter.check(f"fg:{actor_id}")

        try:
            cam_scope = _resolve_scope(user, body.camera_id)
        except HTTPException:
            audit.record(
                actor_user_id=actor_id, actor_role=actor_role, action="fine_grained_search",
                outcome="denied_camera_scope", camera_scope=[], detail={"requested_camera": body.camera_id},
            )
            raise

        video_scope = [body.video_id] if body.video_id else None
        eng = _get_engine()
        with (nullcontext() if isinstance(eng, RemoteVisionEngineClient) else GPUPrioritySlot(high_priority=True)):
            search_kwargs: dict[str, Any] = dict(
                camera_ids=cam_scope,
                video_ids=video_scope,
                start_seconds=body.start_seconds,
                end_seconds=body.end_seconds,
                limit=body.limit,
                use_reranker=body.use_reranker,
                enable_deep_fallback=body.enable_deep_fallback,
            )
            sig = inspect.signature(eng.search_text)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if body.verification_strategy is not None and (has_var_kw or "verification_strategy" in sig.parameters):
                search_kwargs["verification_strategy"] = body.verification_strategy
            if body.bypass_cache and (has_var_kw or "bypass_cache" in sig.parameters):
                search_kwargs["bypass_cache"] = True
            result = eng.search_text(body.query, **search_kwargs)
        audit.record(
            actor_user_id=actor_id,
            actor_role=actor_role,
            action="fine_grained_search",
            outcome=result["overall_outcome"],
            camera_scope=cam_scope,
            detail={
                "complexity": result["parsed_query"]["complexity"],
                "accepted_count": result["accepted_count"],
                "latency_ms": result["latency_ms"],
            },
        )
        return _public_result(result)

    @router.post("/api/search/reference-image")
    async def reference_image_search(
        request: Request,
        image: UploadFile = File(...),
        camera_id: str | None = Form(default=None),
        video_id: str | None = Form(default=None),
        limit: int = Form(default=10),
    ) -> dict[str, Any]:
        user = current_user_fn(request)
        actor_id = str(user.get("id") or user.get("user_id") or "unknown")
        actor_role = str(user.get("role") or "investigator")
        limiter.check(f"ref:{actor_id}")

        if not 1 <= limit <= 50:
            raise HTTPException(422, "limit must be between 1 and 50")
        try:
            cam_scope = _resolve_scope(user, camera_id)
        except HTTPException:
            audit.record(
                actor_user_id=actor_id, actor_role=actor_role, action="reference_image_search",
                outcome="denied_camera_scope", camera_scope=[], detail={"requested_camera": camera_id},
            )
            raise

        raw = await image.read(MAX_REF_IMAGE_BYTES + 1)
        if len(raw) > MAX_REF_IMAGE_BYTES:
            raise HTTPException(413, "Reference image exceeds 10 MB size limit")
        if not raw:
            raise HTTPException(422, "Reference image file is empty")
        try:
            with Image.open(BytesIO(raw)) as pil_im:
                if pil_im.width * pil_im.height > 16000000:
                    raise ValueError("Reference too large")
                pil_im.verify()
            with Image.open(BytesIO(raw)) as pil_im:
                rgb = np.asarray(pil_im.convert("RGB"))
        except Exception:
            raise HTTPException(422, "Uploaded file is not a valid readable image") from None

        if min(rgb.shape[:2]) < 24:
            raise HTTPException(422, "Reference image resolution is too small (minimum 24x24 pixels)")

        eng = _get_engine()
        video_scope = [video_id] if video_id else None
        with (nullcontext() if isinstance(eng, RemoteVisionEngineClient) else GPUPrioritySlot(high_priority=True)):
            result = eng.search_reference_image(rgb, camera_ids=cam_scope, video_ids=video_scope, limit=limit)
        audit.record(
            actor_user_id=actor_id,
            actor_role=actor_role,
            action="reference_image_search",
            outcome=result["overall_outcome"],
            camera_scope=cam_scope,
            detail={
                "image_dimensions": [int(rgb.shape[1]), int(rgb.shape[0])],
                "accepted_count": result["accepted_count"],
                "latency_ms": result["latency_ms"],
            },
        )
        return _public_result(result)

    @router.get("/api/fine-grained/audit-logs")
    def get_audit_logs(request: Request, limit: int = 50) -> dict[str, Any]:
        user = current_user_fn(request)
        if user.get("role") != "administrator":
            raise HTTPException(403, "Administrator access required to inspect security audit logs")
        bounded = max(1, min(200, int(limit)))
        return {"entries": audit.tail(bounded)}

    return router


def _public_result(value):
    if isinstance(value, list):
        return [_public_result(v) for v in value]
    if isinstance(value, dict):
        return {k: _public_result(v) for k, v in value.items() if not k.endswith("_path")}
    return value
