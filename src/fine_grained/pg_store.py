"""PostgreSQL runtime persistence for fine-grained observations, frames, tracks, audit logs, and durable jobs.

Implements the exact same interface as SQLite ``ObservationStore`` (including fail-closed
C-01 RBAC scoping for empty ``camera_ids=[]`` / ``video_ids=[]``) backed by the Alembic
``0011_fine_grained_retrieval`` PostgreSQL schema.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.fine_grained.observation_store import IndexedObservation


class PostgresObservationStore:
    """PostgreSQL-backed fine-grained multi-channel observation, track, audit & durable job store."""

    def __init__(
        self,
        connect: Callable[..., Any] | None = None,
        *,
        schema: str = "public",
        artifacts_root: Path | None = None,
    ) -> None:
        if connect is None:
            from src.pg_config import open_database
            self._connect = lambda **kw: open_database(schema=schema, **kw)
        else:
            self._connect = connect
        self.schema = schema
        self.db_path = (artifacts_root or Path("outputs/fine_grained")) / "pg_artifacts.marker"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _pack_vec(vec: list[float] | np.ndarray | None) -> bytes | None:
        if vec is None:
            return None
        return np.asarray(vec, dtype=np.float32).tobytes()

    @staticmethod
    def _unpack_vec(blob: bytes | memoryview | None) -> np.ndarray | None:
        if blob is None:
            return None
        raw = bytes(blob) if isinstance(blob, memoryview) else blob
        if not raw:
            return None
        return np.frombuffer(raw, dtype=np.float32).copy()

    @staticmethod
    def _vector512(vec):
        if vec is None or len(vec) != 512:
            return None
        return np.asarray(vec, dtype=np.float32)

    @staticmethod
    def _vector768(vec):
        if vec is None or len(vec) != 768:
            return None
        return np.asarray(vec, dtype=np.float32)

    def upsert_observation(self, obs: IndexedObservation) -> None:
        ocr_flat = " ".join(
            str(s.get("text", "")).strip() for s in obs.ocr_spans if str(s.get("text", "")).strip()
        )
        ev_json = json.dumps(obs.evidence or {})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fg_observations (
                    observation_id, camera_id, video_id, source_sha256, source_video_path,
                    frame_idx, timestamp_seconds, duration_seconds, track_id, category,
                    detector_confidence, detector_model, bbox_json, crop_path, mask_ref,
                    quality_json, attributes_json, ocr_flat_text, ocr_json, spatial_json,
                    semantic_model, semantic_vec, appearance_model, appearance_vec,
                    embedding_512, embedding_768, evidence_json
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s
                )
                ON CONFLICT(observation_id) DO UPDATE SET
                    category = EXCLUDED.category,
                    detector_confidence = EXCLUDED.detector_confidence,
                    quality_json = EXCLUDED.quality_json,
                    attributes_json = EXCLUDED.attributes_json,
                    ocr_flat_text = EXCLUDED.ocr_flat_text,
                    ocr_json = EXCLUDED.ocr_json,
                    spatial_json = EXCLUDED.spatial_json,
                    semantic_model = EXCLUDED.semantic_model,
                    semantic_vec = EXCLUDED.semantic_vec,
                    appearance_model = EXCLUDED.appearance_model,
                    appearance_vec = EXCLUDED.appearance_vec,
                    embedding_512 = EXCLUDED.embedding_512,
                    embedding_768 = EXCLUDED.embedding_768,
                    evidence_json = EXCLUDED.evidence_json
                """,
                (
                    obs.observation_id, obs.camera_id, obs.video_id, obs.source_sha256, obs.source_video_path,
                    int(obs.frame_idx), float(obs.timestamp_s), float(obs.duration_s), int(obs.track_id),
                    obs.category, float(obs.detector_confidence), obs.detector_model,
                    json.dumps(obs.bbox_xyxy), obs.crop_path, obs.mask_path,
                    json.dumps(obs.quality), json.dumps(obs.attributes), ocr_flat,
                    json.dumps(obs.ocr_spans), json.dumps(obs.spatial_relations),
                    obs.semantic_model, self._pack_vec(obs.semantic_embedding),
                    obs.appearance_model, self._pack_vec(obs.appearance_embedding),
                    self._vector512(obs.semantic_embedding),
                    self._vector768(obs.semantic_embedding),
                    ev_json,
                ),
            )

    def upsert_frame_embedding(
        self,
        *,
        frame_id: str,
        camera_id: str,
        video_id: str,
        source_sha256: str,
        source_video_path: str,
        frame_idx: int,
        timestamp_s: float,
        duration_s: float,
        frame_path: str,
        tile_id: str,
        tile_bbox_xyxy: list[float],
        semantic_model: str,
        semantic_vec: np.ndarray,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fg_frames (
                    frame_id, camera_id, video_id, source_sha256, source_video_path,
                    frame_idx, timestamp_seconds, duration_seconds, frame_path, tile_id,
                    tile_bbox_json, semantic_model, semantic_vec, embedding_512, embedding_768
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(frame_id) DO UPDATE SET
                    semantic_model = EXCLUDED.semantic_model,
                    semantic_vec = EXCLUDED.semantic_vec,
                    embedding_512 = EXCLUDED.embedding_512,
                    embedding_768 = EXCLUDED.embedding_768
                """,
                (
                    frame_id, camera_id, video_id, source_sha256, source_video_path,
                    int(frame_idx), float(timestamp_s), float(duration_s), frame_path, tile_id,
                    json.dumps(tile_bbox_xyxy), semantic_model, self._pack_vec(semantic_vec),
                    self._vector512(semantic_vec), self._vector768(semantic_vec),
                ),
            )

    def upsert_track_history(self, history: dict[str, Any]) -> None:
        key = f"{history['video_id']}::t{history['track_id']}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fg_track_histories (
                    track_key, video_id, camera_id, track_id, category,
                    first_seen_seconds, last_seen_seconds, status, history_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(track_key) DO UPDATE SET
                    first_seen_seconds = EXCLUDED.first_seen_seconds,
                    last_seen_seconds = EXCLUDED.last_seen_seconds,
                    status = EXCLUDED.status,
                    history_json = EXCLUDED.history_json,
                    updated_at = now()
                """,
                (
                    key, history["video_id"], history["camera_id"], int(history["track_id"]),
                    history["category"], float(history["first_seen_s"]), float(history["last_seen_s"]),
                    history["status"], json.dumps(history),
                ),
            )
            # Also persist normalized events into fg_track_events idempotently
            for idx, ev in enumerate(history.get("events", [])):
                ev_id = hashlib.sha256(
                    f"{key}:{ev.get('event_type')}:{ev.get('start_seconds')}:{idx}".encode()
                ).hexdigest()[:32]
                conn.execute(
                    """
                    INSERT INTO fg_track_events (
                        event_id, camera_id, video_id, track_id, category, event_type,
                        start_seconds, end_seconds, displacement_px, confidence, uncertainty_note
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(event_id) DO UPDATE SET
                        displacement_px = EXCLUDED.displacement_px,
                        confidence = EXCLUDED.confidence,
                        uncertainty_note = EXCLUDED.uncertainty_note
                    """,
                    (
                        ev_id, history["camera_id"], history["video_id"], int(history["track_id"]),
                        history["category"], str(ev.get("event_type", "unknown")),
                        float(ev.get("start_seconds", 0.0)), float(ev.get("end_seconds", 0.0)),
                        float(ev.get("displacement_px", 0.0)), float(ev.get("confidence", 0.0)),
                        str(ev.get("uncertainty_note", "")),
                    ),
                )

    def load_observations(
        self,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
    ) -> list[dict[str, Any]]:
        if camera_ids is not None and len(camera_ids) == 0:
            return []
        if video_ids is not None and len(video_ids) == 0:
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if camera_ids is not None:
            clauses.append("camera_id = ANY(%s)")
            params.append(list(camera_ids))
        if video_ids is not None:
            clauses.append("video_id = ANY(%s)")
            params.append(list(video_ids))
        if start_seconds is not None:
            clauses.append("timestamp_seconds >= %s")
            params.append(float(start_seconds))
        if end_seconds is not None:
            clauses.append("timestamp_seconds <= %s")
            params.append(float(end_seconds))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect(readonly=True) as conn:
            rows = conn.execute(f"SELECT * FROM fg_observations {where}", params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append({
                "observation_id": r["observation_id"],
                "camera_id": r["camera_id"],
                "video_id": r["video_id"],
                "source_sha256": r["source_sha256"],
                "source_video_path": r["source_video_path"],
                "frame_idx": int(r["frame_idx"]),
                "timestamp_s": float(r["timestamp_seconds"]),
                "duration_s": float(r["duration_seconds"]),
                "track_id": int(r["track_id"]),
                "category": r["category"],
                "detector_confidence": float(r["detector_confidence"]),
                "detector_model": r["detector_model"],
                "bbox_xyxy": json.loads(r["bbox_json"]),
                "crop_path": r["crop_path"],
                "mask_path": r["mask_ref"],
                "quality": json.loads(r["quality_json"]),
                "attributes": json.loads(r["attributes_json"]),
                "ocr_spans": json.loads(r["ocr_json"]),
                "ocr_flat_text": r["ocr_flat_text"],
                "spatial_relations": json.loads(r["spatial_json"]),
                "semantic_model": r["semantic_model"],
                "semantic_vec": self._unpack_vec(r["semantic_vec"]),
                "appearance_model": r["appearance_model"],
                "appearance_vec": self._unpack_vec(r["appearance_vec"]),
                "evidence": json.loads(r["evidence_json"]) if ("evidence_json" in r and r["evidence_json"]) else {},
            })
        return out

    def load_frames(
        self,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
    ) -> list[dict[str, Any]]:
        if camera_ids is not None and len(camera_ids) == 0:
            return []
        if video_ids is not None and len(video_ids) == 0:
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if camera_ids is not None:
            clauses.append("camera_id = ANY(%s)")
            params.append(list(camera_ids))
        if video_ids is not None:
            clauses.append("video_id = ANY(%s)")
            params.append(list(video_ids))
        if start_seconds is not None:
            clauses.append("timestamp_seconds >= %s")
            params.append(float(start_seconds))
        if end_seconds is not None:
            clauses.append("timestamp_seconds <= %s")
            params.append(float(end_seconds))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect(readonly=True) as conn:
            rows = conn.execute(f"SELECT * FROM fg_frames {where}", params).fetchall()
        return [
            {
                "frame_id": r["frame_id"],
                "camera_id": r["camera_id"],
                "video_id": r["video_id"],
                "source_sha256": r["source_sha256"],
                "source_video_path": r["source_video_path"],
                "frame_idx": int(r["frame_idx"]),
                "timestamp_s": float(r["timestamp_seconds"]),
                "duration_s": float(r["duration_seconds"]),
                "frame_path": r["frame_path"],
                "tile_id": r["tile_id"],
                "tile_bbox_xyxy": json.loads(r["tile_bbox_json"]),
                "semantic_model": r["semantic_model"],
                "semantic_vec": self._unpack_vec(r["semantic_vec"]),
            }
            for r in rows
        ]

    def load_track_histories(self, *, video_ids: list[str] | None = None) -> dict[str, dict[str, Any]]:
        if video_ids is not None and len(video_ids) == 0:
            return {}
        where = ""
        params: list[Any] = []
        if video_ids is not None:
            where = "WHERE video_id = ANY(%s)"
            params.append(list(video_ids))
        with self._connect(readonly=True) as conn:
            rows = conn.execute(f"SELECT track_key, history_json FROM fg_track_histories {where}", params).fetchall()
        return {r["track_key"]: json.loads(r["history_json"]) for r in rows}

    def stats(self) -> dict[str, int]:
        with self._connect(readonly=True) as conn:
            obs_n = conn.execute("SELECT COUNT(*) AS n FROM fg_observations").fetchone()["n"]
            fr_n = conn.execute("SELECT COUNT(*) AS n FROM fg_frames").fetchone()["n"]
            tr_n = conn.execute("SELECT COUNT(*) AS n FROM fg_track_histories").fetchone()["n"]
            vid_n = conn.execute("SELECT COUNT(DISTINCT video_id) AS n FROM fg_frames").fetchone()["n"]
        return {"observations": int(obs_n), "frame_tiles": int(fr_n), "tracks": int(tr_n), "videos": int(vid_n)}

    def d2_stats(self) -> dict[str, int]:
        with self._connect(readonly=True) as conn:
            obs_768 = conn.execute("SELECT COUNT(embedding_768) AS n FROM fg_observations").fetchone()["n"]
            fr_768 = conn.execute("SELECT COUNT(embedding_768) AS n FROM fg_frames").fetchone()["n"]
            obs_512 = conn.execute("SELECT COUNT(embedding_512) AS n FROM fg_observations").fetchone()["n"]
        return {
            "observations_embedding_768": int(obs_768),
            "frames_embedding_768": int(fr_768),
            "observations_embedding_512": int(obs_512),
        }

    def load_observations_by_ids(
        self,
        observation_ids: list[str],
        *,
        camera_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Hydrate a bounded list of observation IDs with optional defense-in-depth camera RBAC scoping."""
        if not observation_ids or (camera_ids is not None and len(camera_ids) == 0):
            return []
        clauses = ["observation_id = ANY(%s)"]
        params: list[Any] = [list(observation_ids)]
        if camera_ids is not None:
            clauses.append("camera_id = ANY(%s)")
            params.append(list(camera_ids))
        where = " AND ".join(clauses)
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM fg_observations
                WHERE {where}
                ORDER BY video_id, frame_idx, observation_id
                """,
                params,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append({
                "observation_id": r["observation_id"],
                "camera_id": r["camera_id"],
                "video_id": r["video_id"],
                "source_sha256": r["source_sha256"],
                "source_video_path": r["source_video_path"],
                "frame_idx": int(r["frame_idx"]),
                "timestamp_s": float(r["timestamp_seconds"]),
                "duration_s": float(r["duration_seconds"]),
                "track_id": int(r["track_id"]),
                "category": r["category"],
                "detector_confidence": float(r["detector_confidence"]),
                "detector_model": r["detector_model"],
                "bbox_xyxy": json.loads(r["bbox_json"]),
                "crop_path": r["crop_path"],
                "mask_path": r["mask_ref"],
                "quality": json.loads(r["quality_json"]),
                "attributes": json.loads(r["attributes_json"]),
                "ocr_spans": json.loads(r["ocr_json"]),
                "ocr_flat_text": r["ocr_flat_text"],
                "spatial_relations": json.loads(r["spatial_json"]),
                "semantic_model": r["semantic_model"],
                "semantic_vec": self._unpack_vec(r["semantic_vec"]),
                "appearance_model": r["appearance_model"],
                "appearance_vec": self._unpack_vec(r["appearance_vec"]),
                "evidence": json.loads(r["evidence_json"]) if ("evidence_json" in r and r["evidence_json"]) else {},
            })
        return out

    def search_observations_vector_768(
        self,
        query_vec: np.ndarray,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        categories: list[str] | None = None,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Scoped pgvector HNSW cosine nearest-neighbor lookup for 768-dim SigLIP 2 embeddings."""
        if (camera_ids is not None and len(camera_ids) == 0) or (video_ids is not None and len(video_ids) == 0):
            return []
        q = self._vector768(query_vec)
        if q is None:
            return []
        clauses = ["embedding_768 IS NOT NULL"]
        params: list[Any] = [q]
        if camera_ids is not None:
            clauses.append("camera_id = ANY(%s)")
            params.append(list(camera_ids))
        if video_ids is not None:
            clauses.append("video_id = ANY(%s)")
            params.append(list(video_ids))
        if categories:
            clauses.append("LOWER(category) = ANY(%s)")
            params.append([c.lower() for c in categories])
        params.extend([q, int(limit)])
        where = " AND ".join(clauses)
        ef = max(100, min(1000, int(limit) * 2))
        with self._connect(readonly=True) as conn:
            # Ensure pgvector HNSW explores >= limit*2 neighbors + relaxed iterative scan for filtered queries
            conn.execute(f"SET LOCAL hnsw.ef_search = {ef}")
            try:
                conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            except Exception:
                pass
            rows = conn.execute(
                f"""
                SELECT observation_id, video_id, camera_id, timestamp_seconds,
                       1.0 - (embedding_768 <=> %s) AS cosine_similarity
                FROM fg_observations
                WHERE {where}
                ORDER BY embedding_768 <=> %s ASC
                LIMIT %s
                """,
                params,
            ).fetchall()
        return [
            {
                "observation_id": r["observation_id"],
                "video_id": r["video_id"],
                "camera_id": r["camera_id"],
                "timestamp_s": float(r["timestamp_seconds"]),
                "cosine_similarity": float(r["cosine_similarity"]),
            }
            for r in rows
        ]

    # ---- PostgreSQL Security Audit Logging ----
    def record_audit_log(
        self,
        *,
        actor_user_id: str | None,
        actor_role: str | None,
        action: str,
        outcome: str,
        camera_scope: list[str] | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        scope_val = json.dumps(sorted(camera_scope) if camera_scope is not None else ["all_authorized"])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fg_security_audit_logs (
                    actor_user_id, actor_role, action, resource_scope, outcome, detail_json
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (actor_user_id, actor_role, action, scope_val, outcome, json.dumps(detail or {})),
            )

    def tail_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                """
                SELECT audit_id, occurred_at, actor_user_id, actor_role, action,
                       resource_scope, outcome, detail_json
                FROM fg_security_audit_logs
                ORDER BY audit_id DESC LIMIT %s
                """,
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            try:
                scope = json.loads(r["resource_scope"])
            except Exception:
                scope = [r["resource_scope"]]
            out.append({
                "audit_id": int(r["audit_id"]),
                "occurred_at_utc": r["occurred_at"].isoformat() if hasattr(r["occurred_at"], "isoformat") else str(r["occurred_at"]),
                "actor_user_id": r["actor_user_id"],
                "actor_role": r["actor_role"],
                "action": r["action"],
                "camera_scope": scope,
                "outcome": r["outcome"],
                "detail": json.loads(r["detail_json"] or "{}"),
            })
        return out

    # ---- Durable, Retry-Safe Fine-Grained Job Queue ----
    def enqueue_fg_job(
        self,
        *,
        job_type: str,
        video_id: str,
        camera_id: str,
        source_sha256: str,
        payload: dict[str, Any] | None = None,
        priority: int = 10,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        """Idempotently enqueue a fine-grained indexing or inference job."""
        job_id = hashlib.sha256(f"{job_type}:{video_id}:{source_sha256}".encode()).hexdigest()[:32]
        with self._connect() as conn:
            row = conn.execute(
                """
                INSERT INTO fg_inference_jobs (
                    job_id, job_type, video_id, camera_id, source_sha256,
                    status, priority, attempt_count, max_attempts, payload_json,
                    created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, 'queued', %s, 0, %s, %s, clock_timestamp(), clock_timestamp())
                ON CONFLICT(job_id) DO UPDATE SET updated_at = clock_timestamp()
                RETURNING job_id, status, attempt_count
                """,
                (job_id, job_type, video_id, camera_id, source_sha256, int(priority), int(max_attempts), json.dumps(payload or {})),
            ).fetchone()
        return {"job_id": row["job_id"], "status": row["status"], "attempt_count": int(row["attempt_count"])}

    def claim_fg_job(self, worker_id: str, *, lease_seconds: int = 600) -> dict[str, Any] | None:
        """Atomically claim the next queued or lease-expired job using SKIP LOCKED."""
        if lease_seconds <= 0:
            raise ValueError("Invalid lease")
        with self._connect() as conn:
            conn.execute("""UPDATE fg_inference_jobs SET status='failed', lease_owner=NULL,
                lease_expires_at=NULL, error_message='Final lease expired', updated_at=clock_timestamp()
                WHERE status='running' AND attempt_count >= max_attempts AND lease_expires_at <= clock_timestamp()""")
            row = conn.execute(
                """
                WITH candidate AS (
                    SELECT job_id FROM fg_inference_jobs
                    WHERE (status = 'queued' OR (status = 'running' AND lease_expires_at <= clock_timestamp()))
                      AND attempt_count < max_attempts
                    ORDER BY priority ASC, created_at ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE fg_inference_jobs j
                SET status = 'running',
                    attempt_count = j.attempt_count + 1,
                    lease_owner = %s,
                    lease_expires_at = clock_timestamp() + %s * interval '1 second',
                    updated_at = clock_timestamp()
                FROM candidate
                WHERE j.job_id = candidate.job_id
                RETURNING j.*,
                          EXTRACT(EPOCH FROM j.created_at) AS created_at_epoch,
                          EXTRACT(EPOCH FROM j.updated_at) AS claimed_at_epoch
                """,
                (worker_id, lease_seconds),
            ).fetchone()
        if row is None:
            return None
        return {
            "job_id": row["job_id"],
            "job_type": row["job_type"],
            "video_id": row["video_id"],
            "camera_id": row["camera_id"],
            "source_sha256": row["source_sha256"],
            "attempt_count": int(row["attempt_count"]),
            "max_attempts": int(row["max_attempts"]),
            "created_at_epoch": float(row["created_at_epoch"]) if row.get("created_at_epoch") is not None else None,
            "claimed_at_epoch": float(row["claimed_at_epoch"]) if row.get("claimed_at_epoch") is not None else None,
            "payload": json.loads(row["payload_json"] or "{}"),
        }

    def finish_fg_job(
        self,
        job_id: str,
        worker_id: str,
        *,
        status: str,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> bool:
        """Complete or retry-schedule a claimed job while respecting lease ownership."""
        with self._connect() as conn:
            if status == "failed":
                row = conn.execute(
                    """
                    UPDATE fg_inference_jobs
                    SET status = CASE WHEN attempt_count < max_attempts THEN 'queued' ELSE 'failed' END,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        error_message = %s,
                        updated_at = clock_timestamp()
                    WHERE job_id = %s AND lease_owner = %s AND status='running' AND lease_expires_at > clock_timestamp()
                    RETURNING status
                    """,
                    (error_message, job_id, worker_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    UPDATE fg_inference_jobs
                    SET status = %s,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        result_json = %s,
                        error_message = NULL,
                        updated_at = clock_timestamp()
                    WHERE job_id = %s AND lease_owner = %s AND status='running' AND lease_expires_at > clock_timestamp()
                    RETURNING status
                    """,
                    (status, json.dumps(result or {}), job_id, worker_id),
                ).fetchone()
        return row is not None
