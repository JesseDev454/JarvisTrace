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
import time
from typing import Any, Callable

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from src.fine_grained.gpu_manager import get_gpu_manager, read_nvml_stats
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.query_parser import parse_query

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
    """Append-only structured security audit logger without credential or footage leakage."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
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


def build_fine_grained_router(
    *,
    current_user_fn: Callable[[Request], dict[str, Any]],
    allowed_cameras_fn: Callable[[dict[str, Any]], list[str] | None],
    engine_factory: Callable[[], Any] | None = None,
    fg_db_path: Path | None = None,
    audit_log_path: Path | None = None,
    rate_limit_per_min: int = 30,
) -> APIRouter:
    """Create the authenticated fine-grained retrieval, reference-image, health & audit router."""
    router = APIRouter()
    root = Path(__file__).resolve().parents[2]
    db_path = fg_db_path or Path(os.environ.get("JARVISTRACE_FG_DB", str(root / "outputs" / "fine_grained" / "observations.sqlite3")))
    audit = AuditLogger(audit_log_path or (db_path.parent / "security_audit.jsonl"))
    limiter = SlidingWindowRateLimiter(max_requests=rate_limit_per_min, window_seconds=60.0)
    _engine_lock = threading.Lock()
    _engine_holder: dict[str, Any] = {"engine": None}

    def _get_engine():
        if engine_factory is not None:
            return engine_factory()
        with _engine_lock:
            if _engine_holder["engine"] is None:
                from src.eval_lab.adapters.attributes_ocr import OpenCVAttributeAdapter
                from src.eval_lab.adapters.detectors import UltralyticsDetectorAdapter
                from src.eval_lab.adapters.embeddings import OpenCLIPAdapter, Qwen3VLRerankerAdapter
                from src.eval_lab.adapters.matching_seg_track import OpenCVLocalMatcher
                from src.fine_grained.hybrid_engine import HybridCCTVRetrievalEngine

                store = ObservationStore(db_path)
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
                _engine_holder["engine"] = HybridCCTVRetrievalEngine(
                    store,
                    detector=det,
                    embedder=emb,
                    attribute_extractor=OpenCVAttributeAdapter(),
                    reranker=reranker,
                    local_matcher=OpenCVLocalMatcher("sift"),
                )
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
        mgr = get_gpu_manager()
        nvml = read_nvml_stats()
        disk = shutil.disk_usage(db_path.parent if db_path.parent.exists() else root)
        idx_stats = ObservationStore(db_path).stats() if db_path.is_file() else {
            "observations": 0, "frame_tiles": 0, "tracks": 0, "videos": 0
        }
        payload.update({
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
                outcome="denied_camera_scope", detail={"requested_camera": body.camera_id},
            )
            raise

        video_scope = [body.video_id] if body.video_id else None
        eng = _get_engine()
        result = eng.search_text(
            body.query,
            camera_ids=cam_scope,
            video_ids=video_scope,
            start_seconds=body.start_seconds,
            end_seconds=body.end_seconds,
            limit=body.limit,
            use_reranker=body.use_reranker,
            enable_deep_fallback=body.enable_deep_fallback,
        )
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
        return result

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
                pil_im.verify()
            with Image.open(BytesIO(raw)) as pil_im:
                rgb = np.asarray(pil_im.convert("RGB"))
        except Exception:
            raise HTTPException(422, "Uploaded file is not a valid readable image") from None

        if min(rgb.shape[:2]) < 24:
            raise HTTPException(422, "Reference image resolution is too small (minimum 24x24 pixels)")

        eng = _get_engine()
        video_scope = [video_id] if video_id else None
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
        return result

    @router.get("/api/fine-grained/audit-logs")
    def get_audit_logs(request: Request, limit: int = 50) -> dict[str, Any]:
        user = current_user_fn(request)
        if user.get("role") != "administrator":
            raise HTTPException(403, "Administrator access required to inspect security audit logs")
        bounded = max(1, min(200, int(limit)))
        return {"entries": audit.tail(bounded)}

    return router
