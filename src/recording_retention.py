"""Preview or expire original footage for one explicitly selected stream camera."""
import argparse
import json
from pathlib import Path
import re
import stat
import os
import shutil

from src.pg_config import open_database
from src.stage12_ingest import sha256_file


def file_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def expire_recording(row, root, *, held=(), apply=False):
    video_id = row["video_id"]
    if video_id in held:
        return "held"
    if not re.fullmatch(r"mtx_[a-f0-9]{32}", video_id):
        return "outside_managed_root"
    expected = root.resolve() / (video_id + ".mp4")
    if Path(row["local_video_path"]) != expected:
        return "outside_managed_root"
    try:
        original = expected.lstat()
        if not stat.S_ISREG(original.st_mode):
            return "outside_managed_root"
        if (sha256_file(expected) != row["source_sha256"]
                or file_identity(expected.lstat()) != file_identity(original)):
            return "changed"
        if apply:
            expected.unlink()
        return "expired" if apply else "would_expire"
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "filesystem_error"


def retention_candidates(camera_id, days, *, connect=open_database):
    with connect(readonly=True) as conn:
        return conn.execute("""SELECT v.video_id,v.local_video_path,r.source_sha256
            FROM video_recordings v JOIN app_recordings r USING(video_id)
            JOIN indexing_jobs j USING(video_id)
            WHERE v.camera_id=%s AND r.source_type IN ('mediamtx','rtsp')
              AND r.status='ready' AND j.status='ready'
              AND r.capture_start_utc + v.duration_seconds * interval '1 second'
                  <= now() - %s * interval '1 day'
            ORDER BY r.capture_start_utc,v.video_id""", (camera_id, days)).fetchall()


def expire_with_index(row, root, *, held=(), apply=False, connect=open_database):
    """Expire a managed original and remove its searchable vector lineage."""
    if not apply or row['video_id'] in held:
        return expire_recording(row, root, held=held, apply=apply), 0
    with connect() as conn:
        current = conn.execute("""SELECT v.local_video_path,r.source_sha256
            FROM video_recordings v JOIN app_recordings r USING(video_id)
            JOIN indexing_jobs j USING(video_id)
            WHERE v.video_id=%s AND r.status='ready' AND j.status='ready'
                AND r.source_type IN ('mediamtx','rtsp') FOR UPDATE OF v,r,j""",
            (row['video_id'],)).fetchone()
        if not current or any(current[key]!=row[key] for key in current):
            return 'changed', 0
        result = expire_recording(row, root, apply=True)
        if result not in {'expired','missing'}:
            return result, 0
        removed = conn.execute('DELETE FROM visual_embeddings WHERE video_id=%s AND source_sha256=%s',
                               (row['video_id'],row['source_sha256'])).rowcount
        conn.execute('DELETE FROM protected_derivatives WHERE video_id=%s AND source_sha256=%s',
                     (row['video_id'],row['source_sha256']))
        for table in ("fg_inference_jobs", "fg_track_events", "fg_track_histories",
                      "fg_frames", "fg_observations"):
            conn.execute(f"DELETE FROM {table} WHERE video_id=%s", (row["video_id"],))
        # Holding the recording lock fences publication. Missing originals are
        # eligible for another cleanup pass if a prior filesystem action failed.
        if not remove_fg_files(row["video_id"]):
            result = "derivative_cleanup_pending"
    return result, removed


def remove_fg_files(video_id):
    if not re.fullmatch(r"mtx_[a-f0-9]{32}", video_id):
        return False
    base = Path(os.environ.get("JARVISTRACE_FG_ARTIFACTS", "outputs/fine_grained")).resolve()
    directory = base / "crops_and_frames" / video_id
    try:
        if directory.resolve() != directory or directory.is_symlink():
            return False
        if directory.exists():
            shutil.rmtree(directory)
        return True
    except (OSError, RuntimeError):
        return False


def main():
    from src.stage12 import app_setting, configured_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--hold", action="append", default=[], metavar="VIDEO_ID")
    parser.add_argument("--apply", action="store_true", help="Remove verified managed originals")
    args = parser.parse_args()
    if not 1 <= args.days <= 3650:
        parser.error("--days must be from 1 to 3650")
    root = configured_path(app_setting("JARVISTRACE_STORAGE_ROOT", "scene-search-prototype/videos/managed"))
    rows = retention_candidates(args.camera, args.days)
    held = set(args.hold)
    outcomes = []
    for row in rows:
        status, removed = expire_with_index(row, root, held=held, apply=args.apply)
        outcomes.append(dict(video_id=row['video_id'], status=status, removed_vectors=removed))
    print(json.dumps({"camera_id": args.camera, "dry_run": not args.apply, "recordings": outcomes}, indent=2))
    return int(any(row["status"] == "filesystem_error" for row in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
