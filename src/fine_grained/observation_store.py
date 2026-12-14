"""Structured multi-channel observation store for object-centric + frame-fallback CCTV indexing."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

import numpy as np


@dataclass
class IndexedObservation:
    observation_id: str
    camera_id: str
    video_id: str
    source_sha256: str
    source_video_path: str
    frame_idx: int
    timestamp_s: float
    duration_s: float
    track_id: int
    category: str
    detector_confidence: float
    detector_model: str
    bbox_xyxy: list[float]
    crop_path: str
    quality: dict[str, Any]
    attributes: dict[str, Any]
    ocr_spans: list[dict[str, Any]] = field(default_factory=list)
    spatial_relations: list[dict[str, Any]] = field(default_factory=list)
    semantic_embedding: list[float] | None = None
    semantic_model: str = ""
    appearance_embedding: list[float] | None = None
    appearance_model: str = ""
    mask_path: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_vectors: bool = False) -> dict[str, Any]:
        d = {
            "observation_id": self.observation_id,
            "camera_id": self.camera_id,
            "video_id": self.video_id,
            "source_sha256": self.source_sha256,
            "source_video_path": self.source_video_path,
            "frame_idx": self.frame_idx,
            "timestamp_s": round(float(self.timestamp_s), 4),
            "duration_s": round(float(self.duration_s), 4),
            "track_id": self.track_id,
            "category": self.category,
            "detector_confidence": round(float(self.detector_confidence), 5),
            "detector_model": self.detector_model,
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "crop_path": self.crop_path,
            "mask_path": self.mask_path,
            "quality": self.quality,
            "attributes": self.attributes,
            "ocr_spans": self.ocr_spans,
            "spatial_relations": self.spatial_relations,
            "semantic_model": self.semantic_model,
            "appearance_model": self.appearance_model,
            "evidence": self.evidence,
        }
        if include_vectors:
            d["semantic_embedding"] = self.semantic_embedding
            d["appearance_embedding"] = self.appearance_embedding
        return d


class ObservationStore:
    """SQLite + NumPy vector index supporting object observations, frame fallbacks, OCR FTS, and tracks.

    Provides idempotent upserts keyed by deterministic observation IDs so interrupted
    indexing jobs can retry safely without duplicate records (Section 18).
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS fg_observations (
                    observation_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    source_video_path TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    timestamp_s REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    track_id INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    detector_confidence REAL NOT NULL,
                    detector_model TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    crop_path TEXT NOT NULL,
                    mask_path TEXT,
                    quality_json TEXT NOT NULL,
                    attributes_json TEXT NOT NULL,
                    ocr_json TEXT NOT NULL,
                    ocr_flat_text TEXT NOT NULL,
                    spatial_json TEXT NOT NULL,
                    semantic_model TEXT NOT NULL,
                    semantic_vec BLOB,
                    appearance_model TEXT NOT NULL,
                    appearance_vec BLOB,
                    evidence_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_fg_obs_video ON fg_observations(video_id, timestamp_s);
                CREATE INDEX IF NOT EXISTS idx_fg_obs_cam ON fg_observations(camera_id, category);

                CREATE TABLE IF NOT EXISTS fg_frames (
                    frame_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    source_video_path TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    timestamp_s REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    frame_path TEXT NOT NULL,
                    tile_id TEXT NOT NULL,
                    tile_bbox_json TEXT NOT NULL,
                    semantic_model TEXT NOT NULL,
                    semantic_vec BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_fg_frames_video ON fg_frames(video_id, timestamp_s);

                CREATE TABLE IF NOT EXISTS fg_track_histories (
                    track_key TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    first_seen_s REAL NOT NULL,
                    last_seen_s REAL NOT NULL,
                    status TEXT NOT NULL,
                    history_json TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(fg_observations)").fetchall()}
            if "evidence_json" not in cols:
                conn.execute("ALTER TABLE fg_observations ADD COLUMN evidence_json TEXT NOT NULL DEFAULT '{}'")

    @staticmethod
    def _pack_vec(vec: list[float] | np.ndarray | None) -> bytes | None:
        if vec is None:
            return None
        return np.asarray(vec, dtype=np.float32).tobytes()

    @staticmethod
    def _unpack_vec(blob: bytes | None) -> np.ndarray | None:
        if not blob:
            return None
        return np.frombuffer(blob, dtype=np.float32).copy()

    def upsert_observation(self, obs: IndexedObservation) -> None:
        ocr_flat = " ".join(sp.get("text", "") for sp in obs.ocr_spans if sp.get("text")).strip()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fg_observations (
                    observation_id, camera_id, video_id, source_sha256, source_video_path,
                    frame_idx, timestamp_s, duration_s, track_id, category,
                    detector_confidence, detector_model, bbox_json, crop_path, mask_path,
                    quality_json, attributes_json, ocr_json, ocr_flat_text, spatial_json,
                    semantic_model, semantic_vec, appearance_model, appearance_vec, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(observation_id) DO UPDATE SET
                    quality_json=excluded.quality_json,
                    attributes_json=excluded.attributes_json,
                    ocr_json=excluded.ocr_json,
                    ocr_flat_text=excluded.ocr_flat_text,
                    spatial_json=excluded.spatial_json,
                    semantic_model=excluded.semantic_model,
                    semantic_vec=excluded.semantic_vec,
                    appearance_model=excluded.appearance_model,
                    appearance_vec=excluded.appearance_vec,
                    evidence_json=excluded.evidence_json
                """,
                (
                    obs.observation_id, obs.camera_id, obs.video_id, obs.source_sha256, obs.source_video_path,
                    obs.frame_idx, obs.timestamp_s, obs.duration_s, obs.track_id, obs.category,
                    obs.detector_confidence, obs.detector_model, json.dumps(obs.bbox_xyxy), obs.crop_path, obs.mask_path,
                    json.dumps(obs.quality), json.dumps(obs.attributes), json.dumps(obs.ocr_spans), ocr_flat,
                    json.dumps(obs.spatial_relations), obs.semantic_model, self._pack_vec(obs.semantic_embedding),
                    obs.appearance_model, self._pack_vec(obs.appearance_embedding), json.dumps(obs.evidence or {}),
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
                    frame_idx, timestamp_s, duration_s, frame_path, tile_id,
                    tile_bbox_json, semantic_model, semantic_vec
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(frame_id) DO UPDATE SET
                    semantic_model=excluded.semantic_model,
                    semantic_vec=excluded.semantic_vec
                """,
                (
                    frame_id, camera_id, video_id, source_sha256, source_video_path,
                    frame_idx, timestamp_s, duration_s, frame_path, tile_id,
                    json.dumps(tile_bbox_xyxy), semantic_model, self._pack_vec(semantic_vec),
                ),
            )

    def upsert_track_history(self, history: dict[str, Any]) -> None:
        key = f"{history['video_id']}::t{history['track_id']}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fg_track_histories (
                    track_key, video_id, camera_id, track_id, category,
                    first_seen_s, last_seen_s, status, history_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_key) DO UPDATE SET
                    first_seen_s=excluded.first_seen_s,
                    last_seen_s=excluded.last_seen_s,
                    status=excluded.status,
                    history_json=excluded.history_json
                """,
                (
                    key, history["video_id"], history["camera_id"], int(history["track_id"]),
                    history["category"], float(history["first_seen_s"]), float(history["last_seen_s"]),
                    history["status"], json.dumps(history),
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
            clauses.append(f"camera_id IN ({','.join('?' for _ in camera_ids)})")
            params.extend(camera_ids)
        if video_ids is not None:
            clauses.append(f"video_id IN ({','.join('?' for _ in video_ids)})")
            params.extend(video_ids)
        if start_seconds is not None:
            clauses.append("timestamp_s >= ?")
            params.append(float(start_seconds))
        if end_seconds is not None:
            clauses.append("timestamp_s <= ?")
            params.append(float(end_seconds))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM fg_observations {where}", params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append({
                "observation_id": r["observation_id"],
                "camera_id": r["camera_id"],
                "video_id": r["video_id"],
                "source_sha256": r["source_sha256"],
                "source_video_path": r["source_video_path"],
                "frame_idx": r["frame_idx"],
                "timestamp_s": float(r["timestamp_s"]),
                "duration_s": float(r["duration_s"]),
                "track_id": int(r["track_id"]),
                "category": r["category"],
                "detector_confidence": float(r["detector_confidence"]),
                "detector_model": r["detector_model"],
                "bbox_xyxy": json.loads(r["bbox_json"]),
                "crop_path": r["crop_path"],
                "mask_path": r["mask_path"],
                "quality": json.loads(r["quality_json"]),
                "attributes": json.loads(r["attributes_json"]),
                "ocr_spans": json.loads(r["ocr_json"]),
                "ocr_flat_text": r["ocr_flat_text"],
                "spatial_relations": json.loads(r["spatial_json"]),
                "semantic_model": r["semantic_model"],
                "semantic_vec": self._unpack_vec(r["semantic_vec"]),
                "appearance_model": r["appearance_model"],
                "appearance_vec": self._unpack_vec(r["appearance_vec"]),
                "evidence": json.loads(r["evidence_json"]) if ("evidence_json" in r.keys() and r["evidence_json"]) else {},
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
            clauses.append(f"camera_id IN ({','.join('?' for _ in camera_ids)})")
            params.extend(camera_ids)
        if video_ids is not None:
            clauses.append(f"video_id IN ({','.join('?' for _ in video_ids)})")
            params.extend(video_ids)
        if start_seconds is not None:
            clauses.append("timestamp_s >= ?")
            params.append(float(start_seconds))
        if end_seconds is not None:
            clauses.append("timestamp_s <= ?")
            params.append(float(end_seconds))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM fg_frames {where}", params).fetchall()
        return [
            {
                "frame_id": r["frame_id"],
                "camera_id": r["camera_id"],
                "video_id": r["video_id"],
                "source_sha256": r["source_sha256"],
                "source_video_path": r["source_video_path"],
                "frame_idx": int(r["frame_idx"]),
                "timestamp_s": float(r["timestamp_s"]),
                "duration_s": float(r["duration_s"]),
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
            where = f"WHERE video_id IN ({','.join('?' for _ in video_ids)})"
            params.extend(video_ids)
        with self._connect() as conn:
            rows = conn.execute(f"SELECT track_key, history_json FROM fg_track_histories {where}", params).fetchall()
        return {r["track_key"]: json.loads(r["history_json"]) for r in rows}

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            obs_n = conn.execute("SELECT COUNT(*) FROM fg_observations").fetchone()[0]
            fr_n = conn.execute("SELECT COUNT(*) FROM fg_frames").fetchone()[0]
            tr_n = conn.execute("SELECT COUNT(*) FROM fg_track_histories").fetchone()[0]
            vid_n = conn.execute("SELECT COUNT(DISTINCT video_id) FROM fg_frames").fetchone()[0]
        return {"observations": obs_n, "frame_tiles": fr_n, "tracks": tr_n, "videos": vid_n}
