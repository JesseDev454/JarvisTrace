"""Authenticated HTTP RPC client connecting the lightweight FastAPI backend to the GPU vision-worker.

Used automatically when ``JARVISTRACE_VISION_WORKER_URL`` is set (e.g. ``http://vision-worker:8780``
in Docker Compose or split-process Windows/Linux deployments), keeping PyTorch, CUDA, and
model weights strictly isolated inside the single-GPU ``vision-worker`` process.
"""
from __future__ import annotations

import base64
from io import BytesIO
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from fastapi import HTTPException
import numpy as np
from PIL import Image


class RemoteVisionEngineClient:
    """Drop-in engine proxy forwarding fine-grained search & indexing calls to vision-worker."""

    def __init__(
        self,
        base_url: str,
        *,
        internal_token: str = "",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.internal_token = internal_token
        self.timeout_seconds = float(timeout_seconds)
        self._opener = build_opener(ProxyHandler({}))

    def _headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.internal_token:
            hdrs["Authorization"] = f"Bearer {self.internal_token}"
        return hdrs

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = Request(url, data=body, headers=self._headers(), method=method)
        try:
            with self._opener.open(req, timeout=self.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.reason
            try:
                err_body = json.loads(exc.read().decode("utf-8"))
                detail = err_body.get("detail", detail)
            except Exception:
                pass
            raise HTTPException(status_code=exc.code, detail=f"Vision worker error: {detail}") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Vision worker unavailable ({type(exc).__name__}); recording and playback remain unaffected.",
            ) from None

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/internal/health")

    def search_text(
        self,
        query: str,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        limit: int = 10,
        use_reranker: bool = True,
        enable_deep_fallback: bool = False,
    ) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/internal/search/fine-grained",
            {
                "query": query,
                "camera_ids": camera_ids,
                "video_ids": video_ids,
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "limit": int(limit),
                "use_reranker": bool(use_reranker),
                "enable_deep_fallback": bool(enable_deep_fallback),
            },
        )

    def search_reference_image(
        self,
        reference_image_rgb: np.ndarray,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        buf = BytesIO()
        Image.fromarray(reference_image_rgb).convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return self._request_json(
            "POST",
            "/internal/search/reference-image",
            {
                "image_png_b64": b64,
                "camera_ids": camera_ids,
                "video_ids": video_ids,
                "limit": int(limit),
            },
        )

    def enqueue_or_index_recording(
        self,
        *,
        video_id: str,
        camera_id: str,
        source_video_path: str,
        source_sha256: str,
        synchronous: bool = False,
    ) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/internal/index/recording",
            {
                "video_id": video_id,
                "camera_id": camera_id,
                "source_video_path": source_video_path,
                "source_sha256": source_sha256,
                "synchronous": bool(synchronous),
            },
        )
