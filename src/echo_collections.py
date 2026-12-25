"""Private references only. Playback and preview bytes stay on protected routes."""
from contextlib import contextmanager
from decimal import Decimal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Rename(Payload):
    name: str = Field(min_length=1, max_length=100)


class Create(Rename):
    request_id: UUID


class Save(Payload):
    request_id: UUID
    media_id: str = Field(min_length=1, max_length=128)
    start_ms: int = Field(strict=True, ge=0)
    end_ms: int = Field(strict=True, gt=0)
    note: str = Field(default="", max_length=2000)


class Edit(Payload):
    collection_id: UUID | None = None
    note: str | None = Field(default=None, max_length=2000)


def router(store, current_user, catalog, refresh_catalog):
    routes = APIRouter(prefix="/api/collections")

    @contextmanager
    def scope(request, *, write=False):
        user = current_user(request)
        owner = user["id"]
        with store.connect() as db:
            # Serialize concurrent retries and moves for this owner only.
            if write:
                db.execute("SELECT user_id FROM app_users WHERE user_id=%s FOR UPDATE", (owner,))
            yield db, owner, user["cameras"]

    def folder(db, owner, key):
        row = db.execute("SELECT id,name FROM echo_collections WHERE owner=%s AND id=%s",
                         (owner, key)).fetchone()
        if not row:
            raise HTTPException(404, "Collection unavailable")
        return row

    def source(key, cameras):
        item = catalog.items.get(key)
        if item and item["camera_id"] in cameras and catalog.file_present(item):
            return item
        return None

    @routes.get("")
    def listing(request: Request):
        with scope(request) as (db, owner, cameras):
            return db.execute("""
                SELECT f.id,f.name,count(c.id) AS count FROM echo_collections f
                LEFT JOIN echo_clips c ON c.owner=f.owner AND c.collection_id=f.id
                    AND c.camera_id=ANY(%s)
                WHERE f.owner=%s GROUP BY f.owner,f.id ORDER BY f.created_at DESC,f.id
            """, (cameras, owner)).fetchall()

    @routes.post("")
    def create(body: Create, request: Request):
        with scope(request, write=True) as (db, owner, _):
            db.execute("INSERT INTO echo_collections(owner,id,name) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                       (owner, body.request_id, body.name))
            row = folder(db, owner, body.request_id)
            if row["name"] != body.name:
                raise HTTPException(409, "This request already created a different collection")
            return row

    @routes.patch("/{key}")
    def rename(key: UUID, body: Rename, request: Request):
        with scope(request, write=True) as (db, owner, _):
            folder(db, owner, key)
            db.execute("UPDATE echo_collections SET name=%s WHERE owner=%s AND id=%s",
                       (body.name, owner, key))
            return {"id": key, "name": body.name}

    @routes.delete("/{key}")
    def remove(key: UUID, request: Request):
        with scope(request, write=True) as (db, owner, _):
            folder(db, owner, key)
            db.execute("DELETE FROM echo_collections WHERE owner=%s AND id=%s", (owner, key))
            return {"removed": True}

    @routes.get("/{key}")
    def detail(key: UUID, request: Request):
        with scope(request) as (db, owner, cameras):
            result = folder(db, owner, key)
            refresh_catalog()
            rows = db.execute("""
                SELECT c.id,c.media_id,c.video_id,c.camera_id,c.start_ms,c.end_ms,c.note,
                       a.name AS camera_name,r.capture_start_utc AS capture_start,
                       v.duration_seconds
                FROM echo_clips c JOIN app_cameras a ON a.camera_id=c.camera_id AND a.enabled
                LEFT JOIN video_recordings v ON v.video_id=c.video_id AND v.camera_id=c.camera_id
                LEFT JOIN app_recordings r ON r.video_id=v.video_id
                WHERE c.owner=%s AND c.collection_id=%s AND c.camera_id=ANY(%s)
                ORDER BY r.capture_start_utc + c.start_ms * interval '1 millisecond' NULLS LAST,
                         c.created_at,c.id
            """, (owner, key, cameras)).fetchall()
            for row in rows:
                item = source(row["media_id"], cameras)
                duration = row.pop("duration_seconds")
                row["available"] = bool(item and duration and item["video_id"] == row["video_id"]
                    and item["camera_id"] == row["camera_id"]
                    and row["end_ms"] <= 1000 * Decimal(str(min(duration, item["duration_seconds"]))))
                if not row["available"]:
                    row["media_id"] = row["capture_start"] = None
            return {**result, "clips": rows}

    @routes.post("/{key}/clips")
    def save(key: UUID, body: Save, request: Request):
        with scope(request, write=True) as (db, owner, cameras):
            folder(db, owner, key)
            refresh_catalog()
            item = source(body.media_id, cameras)
            if not item:
                raise HTTPException(404, "Recording unavailable")
            row = db.execute("""SELECT duration_seconds FROM video_recordings
                WHERE video_id=%s AND camera_id=%s FOR SHARE""",
                (item["video_id"], item["camera_id"])).fetchone()
            if not row:
                raise HTTPException(404, "Recording unavailable")
            duration = Decimal(str(min(row["duration_seconds"], item["duration_seconds"])))
            if not duration.is_finite() or not body.start_ms < body.end_ms <= duration * 1000:
                raise HTTPException(422, "Choose a valid interval inside the recording")
            values = dict(collection_id=key, media_id=body.media_id, video_id=item["video_id"],
                          camera_id=item["camera_id"], start_ms=body.start_ms,
                          end_ms=body.end_ms, note=body.note)
            existing = db.execute("""SELECT collection_id,media_id,video_id,camera_id,start_ms,end_ms,note
                FROM echo_clips WHERE owner=%s AND id=%s""", (owner, body.request_id)).fetchone()
            if existing and existing != values:
                raise HTTPException(409, "This request already saved a different clip")
            if not existing:
                db.execute("""INSERT INTO echo_clips
                    (owner,id,collection_id,media_id,video_id,camera_id,start_ms,end_ms,note)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""", (owner, body.request_id, *values.values()))
            return {"id": body.request_id}

    @routes.patch("/{key}/clips/{clip}")
    def edit(key: UUID, clip: UUID, body: Edit, request: Request):
        with scope(request, write=True) as (db, owner, cameras):
            folder(db, owner, body.collection_id or key)
            changed = db.execute("""UPDATE echo_clips SET collection_id=%s,note=COALESCE(%s,note)
                WHERE owner=%s AND collection_id=%s AND id=%s AND camera_id=ANY(%s)""",
                (body.collection_id or key, body.note, owner, key, clip, cameras))
            if not changed.rowcount:
                raise HTTPException(404, "Clip unavailable")
            return {"id": clip}

    @routes.delete("/{key}/clips/{clip}")
    def remove_clip(key: UUID, clip: UUID, request: Request):
        with scope(request, write=True) as (db, owner, cameras):
            removed = db.execute("""DELETE FROM echo_clips
                WHERE owner=%s AND collection_id=%s AND id=%s AND camera_id=ANY(%s)""",
                (owner, key, clip, cameras))
            if not removed.rowcount:
                raise HTTPException(404, "Clip unavailable")
            return {"removed": True}

    return routes
