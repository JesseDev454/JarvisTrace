import hashlib

from src.recording_retention import expire_recording


def test_retention_is_dry_run_first_and_keeps_explicit_holds(tmp_path):
    video_id = "mtx_" + "a" * 32
    path = tmp_path / (video_id + ".mp4")
    path.write_bytes(b"verified managed footage")
    row = dict(video_id=video_id, local_video_path=str(path),
               source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    assert expire_recording(row, tmp_path) == "would_expire"
    assert expire_recording(row, tmp_path, held={video_id}, apply=True) == "held"
    assert path.exists()
    assert expire_recording(row, tmp_path, apply=True) == "expired"
    assert expire_recording(row, tmp_path, apply=True) == "missing"


def test_retention_preserves_unmanaged_and_changed_files(tmp_path):
    root = tmp_path / "managed"
    root.mkdir()
    video_id = "mtx_" + "a" * 32
    external = tmp_path / (video_id + ".mp4")
    external.write_bytes(b"outside the managed root")
    row = dict(video_id=video_id, local_video_path=str(external), source_sha256="a" * 64)
    assert expire_recording(row, root, apply=True) == "outside_managed_root"
    assert external.exists()

    managed = root / external.name
    managed.write_bytes(b"changed bytes")
    assert expire_recording({**row, "local_video_path": str(managed)}, root, apply=True) == "changed"
    assert managed.exists()
