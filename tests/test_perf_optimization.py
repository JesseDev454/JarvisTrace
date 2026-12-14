"""Unit & PostgreSQL integration tests for Parallel Performance Optimizations (Tasks 1-6).

Verifies:
  1. Task 3 — MotionAwareFrameSelector skips static frames, detects small localized object placement,
     enforces first/last/heartbeat frames, and auto-disables on short <=3-frame clips.
  2. Task 2 — StationaryOCRCache collision safety (requires camera + label + IoU + SigLIP cos + 32x32 MAD).
  3. Task 4 — Cooperative background_gpu_burst() yields immediately when interactive_demand() arrives
     with zero deadlocks and sub-second interactive turnaround.
  4. Task 6 — Reconciled frame & 5x tile row counters + decoupled atomic publish_claim() rollback
     on lease expiry and PostgreSQL clock_timestamp() delay accuracy (queue_wait + active ~= total).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np
import pytest

from src.eval_lab.interfaces import Detection
from src.fine_grained.d2_indexing_service import GateD2IndexingService, StationaryOCRCache
from src.fine_grained.d2_models import GateD2ModelPool, SIGLIP2_384_VERSION
from src.fine_grained.d2_search_service import GateD2RuntimeEngine
from src.fine_grained.gpu_manager import GPUResourceManager, assert_adapter_on_cuda
from src.fine_grained.motion_sampler import MotionAwareFrameSelector
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.worker_integration import (
    GPUPrioritySlot,
    background_gpu_burst,
    get_gpu_scheduler_stats,
    interactive_demand,
)


def _solid_frame(h: int = 360, w: int = 640, val: int = 120) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def test_motion_selector_skips_static_catches_small_object_and_heartbeats() -> None:
    sel = MotionAwareFrameSelector(
        block_motion_threshold=12.0,
        global_motion_threshold=4.5,
        heartbeat_seconds=8.0,
    )
    base = _solid_frame(360, 640, 120)
    with_small_obj = base.copy()
    # Place a small ~48x48 object (~0.9% of frame area — global mean diff < 1.5, local block diff >> 12!)
    with_small_obj[160:208, 280:328] = (230, 30, 30)

    sampled = [
        {"frame_idx": 0, "timestamp_s": 0.0, "rgb": base},           # keep: first
        {"frame_idx": 30, "timestamp_s": 2.0, "rgb": base.copy()},   # skip: static
        {"frame_idx": 60, "timestamp_s": 4.0, "rgb": base.copy()},   # skip: static
        {"frame_idx": 90, "timestamp_s": 6.0, "rgb": with_small_obj},  # keep: small-object local block trigger!
        {"frame_idx": 120, "timestamp_s": 8.0, "rgb": with_small_obj.copy()},  # skip: unchanged after object placed
        {"frame_idx": 150, "timestamp_s": 10.0, "rgb": with_small_obj.copy()}, # skip
        {"frame_idx": 180, "timestamp_s": 12.0, "rgb": with_small_obj.copy()}, # skip
        {"frame_idx": 210, "timestamp_s": 14.0, "rgb": with_small_obj.copy()}, # keep: heartbeat (14-6 = 8.0s!)
        {"frame_idx": 240, "timestamp_s": 16.0, "rgb": with_small_obj.copy()}, # skip
        {"frame_idx": 270, "timestamp_s": 18.0, "rgb": with_small_obj.copy()}, # keep: last
    ]
    active, decisions = sel.select_frames(sampled)
    kept_idxs = [f["frame_idx"] for f in active]
    assert kept_idxs == [0, 90, 210, 270]
    assert len(decisions) == 10
    assert decisions[3].reason.startswith("local_block_motion")
    assert decisions[7].reason.startswith("heartbeat")

    # Short <= 3-frame clips must NEVER skip frames
    short_active, short_dec = sel.select_frames(sampled[:3])
    assert len(short_active) == 3
    assert all(d.keep for d in short_dec)


def test_stationary_ocr_cache_collision_safety() -> None:
    cache = StationaryOCRCache()
    v1 = np.zeros(768, dtype=np.float32)
    v1[0] = 1.0
    crop_a = np.full((64, 64, 3), 100, dtype=np.uint8)
    crop_b = np.full((64, 64, 3), 180, dtype=np.uint8)

    cache.store(camera_id="cam1", label="book", box=[10, 10, 110, 110], vec=v1, crop_rgb=crop_a, text="SEN 403")
    # Exact stationary match -> hit
    assert cache.lookup(camera_id="cam1", label="book", box=[11, 10, 110, 110], vec=v1, crop_rgb=crop_a) == "SEN 403"
    # Different camera -> miss
    assert cache.lookup(camera_id="cam2", label="book", box=[10, 10, 110, 110], vec=v1, crop_rgb=crop_a) is None
    # Different label -> miss
    assert cache.lookup(camera_id="cam1", label="laptop", box=[10, 10, 110, 110], vec=v1, crop_rgb=crop_a) is None
    # Moved box (low IoU) -> miss
    assert cache.lookup(camera_id="cam1", label="book", box=[50, 50, 150, 150], vec=v1, crop_rgb=crop_a) is None
    # Different visual appearance (MAD > 4.5) -> miss
    assert cache.lookup(camera_id="cam1", label="book", box=[10, 10, 110, 110], vec=v1, crop_rgb=crop_b) is None


def test_cooperative_gpu_burst_yields_to_interactive_search_without_deadlock() -> None:
    """Interactive search must preempt background indexing bursts immediately with zero starvation."""
    events: list[str] = []
    bg_started_burst1 = threading.Event()
    interactive_done = threading.Event()

    def background_worker() -> None:
        for i in range(4):
            with background_gpu_burst(f"burst_{i}", use_cross_process_admission=False):
                events.append(f"bg_{i}_start")
                if i == 0:
                    bg_started_burst1.set()
                time.sleep(0.08)
                events.append(f"bg_{i}_end")

    t_bg = threading.Thread(target=background_worker)
    t_bg.start()
    assert bg_started_burst1.wait(timeout=3.0)

    t0 = time.monotonic()
    with interactive_demand(), GPUPrioritySlot(high_priority=True):
        events.append("interactive_ran")
        time.sleep(0.05)
    interactive_ms = (time.monotonic() - t0) * 1000.0
    interactive_done.set()
    t_bg.join(timeout=5.0)
    assert not t_bg.is_alive()

    # Interactive search MUST run right after burst 0 (before bursts 2 & 3 finish) and quickly (< 400 ms)!
    idx_int = events.index("interactive_ran")
    assert idx_int <= events.index("bg_1_start"), f"Interactive search was not prioritized: {events}"
    assert interactive_ms < 400.0
    stats = get_gpu_scheduler_stats()
    assert stats["bursts_executed"] >= 4
    assert stats["interactive_yields"] >= 1


def test_reconciled_frame_and_tile_counters_in_tiered_indexing(tmp_path: Path) -> None:
    clip = tmp_path / "static_10s.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    frame = np.full((240, 320, 3), 170, dtype=np.uint8)
    frame[50:150, 60:180] = (40, 60, 190)
    for _ in range(50):  # 10s @ 5fps -> 5 sampled frames @ 2.0s stride (0, 10, 20, 30, 40)
        writer.write(frame)
    writer.release()

    class _Det:
        model_id = "stub-det"
        def load(self): pass
        def unload(self): pass
        def detect(self, rgb, prompts=(), conf_threshold=0.18):
            return [
                Detection(bbox_xyxy=(60.0, 50.0, 180.0, 150.0), confidence=0.92, label="notebook", source_model="stub-det"),
                Detection(bbox_xyxy=(200.0, 20.0, 300.0, 220.0), confidence=0.88, label="person", source_model="stub-det"),
            ]

    class _Seg:
        model_id = "stub-sam2"
        def load(self): pass
        def unload(self): pass
        def segment_boxes_batched(self, rgb, boxes):
            out = []
            for b in boxes:
                m = np.zeros(rgb.shape[:2], dtype=bool)
                x1, y1, x2, y2 = [int(v) for v in b]
                m[y1:y2, x1:x2] = True
                out.append((m, 0.95))
            return out

    class _Emb:
        model_id = SIGLIP2_384_VERSION
        embedding_dim = 768
        def load(self): pass
        def unload(self): pass
        def encode_images(self, images, batch_size=16):
            a = np.zeros((len(images), 768), dtype=np.float32)
            a[:, 0] = 1.0
            return a

    class _OCR:
        model_id = "stub-ocr"
        def load(self): pass
        def read_text(self, rgb): return "SEN 403"

    store = ObservationStore(tmp_path / "obs.sqlite3")
    pool = GateD2ModelPool(
        gpu_manager=GPUResourceManager(vram_budget_mb=4096.0),
        detector_primary=_Det(),
        detector_specialist=_Det(),
        segmenter=_Seg(),
        embedder=_Emb(),
        ocr=_OCR(),
    )
    eng = GateD2RuntimeEngine(
        store,
        models=pool,
        artifacts_root=tmp_path / "art",
        indexing_tier="tiered_realtime",
        enable_motion_sampling=True,
        enable_raft=False,
    )
    rep = eng.index_video(clip, video_id="vid_static", camera_id="cam1", sample_every_seconds=2.0)

    # 5 frames sampled at 2.0s stride; static frames skipped -> 3 active frames (t=0s, heartbeat 8s, last)
    assert rep["frames_sampled_at_stride"] == 5
    assert rep["active_frames_processed"] < 5
    assert rep["active_frames_processed"] + rep["static_frames_skipped"] == rep["frames_sampled_at_stride"]
    assert rep["frame_tile_rows_indexed"] == 5 * rep["active_frames_processed"]
    assert rep["person_obs_skipped"] == rep["active_frames_processed"]  # person skipped from portable index!
    assert rep["observations_indexed"] == rep["active_frames_processed"]  # only notebook persisted!


@pytest.mark.skipif(os.getenv("GROUP8_TEST_POSTGRES") != "1", reason="PostgreSQL required")
def test_postgres_clock_timestamp_delay_math_and_decoupled_rollback(tmp_path: Path, monkeypatch) -> None:
    """Verify PostgreSQL clock_timestamp() fixes Task 6 delay drift AND decoupled publish_claim rolls back on lease loss."""
    import psycopg
    from psycopg import sql
    from src.fine_grained.pg_store import PostgresObservationStore
    from src.fine_grained.worker_integration import publish_claim
    from src.pg_config import connection_parameters, migrate, open_database

    schema = f"perf_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(**connection_parameters()) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        with open_database(schema=schema) as conn:
            conn.execute("""CREATE TABLE video_recordings (
                video_id TEXT PRIMARY KEY, local_video_path TEXT NOT NULL, camera_id TEXT NOT NULL,
                fps DOUBLE PRECISION NOT NULL, duration_seconds DOUBLE PRECISION NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
            conn.execute("""CREATE TABLE scenes (id BIGSERIAL PRIMARY KEY, video_id TEXT NOT NULL,
                camera_id TEXT NOT NULL, start_seconds NUMERIC NOT NULL, end_seconds NUMERIC NOT NULL,
                description TEXT NOT NULL, embedding_model TEXT NOT NULL, embedding vector(384) NOT NULL)""")
            conn.execute("""CREATE TABLE frame_candidates (id BIGSERIAL PRIMARY KEY,
                video_id TEXT REFERENCES video_recordings(video_id), timestamp_seconds NUMERIC, frame_path TEXT)""")
            conn.execute("""CREATE TABLE temporal_window_index (video_id TEXT REFERENCES video_recordings(video_id),
                scene_id BIGINT REFERENCES scenes(id))""")
        migrate(schema=schema)
        store = PostgresObservationStore(
            connect=lambda **kw: open_database(schema=schema, **kw),
            schema=schema,
            artifacts_root=tmp_path / "art",
        )
        clip = tmp_path / "pg_clip.mp4"
        clip.write_bytes(b"dummy-video-bytes")
        sha = hashlib.sha256(clip.read_bytes()).hexdigest()
        vid = f"perf_vid_{uuid.uuid4().hex[:8]}"
        cam = f"perf_cam_{uuid.uuid4().hex[:6]}"

        with store._connect() as db:
            db.execute(
                "INSERT INTO video_recordings(video_id, local_video_path, camera_id, fps, duration_seconds) VALUES (%s, %s, %s, 15, 4)",
                (vid, str(clip), cam),
            )
            db.execute(
                "INSERT INTO app_recordings(video_id, filename, source_type, source_sha256, status, coverage_end_seconds) "
                "VALUES (%s, 'pg_clip.mp4', 'upload', %s, 'queued', 0)",
                (vid, sha),
            )

        store.enqueue_fg_job(job_type="index_recording", video_id=vid, camera_id=cam, source_sha256=sha)
        time.sleep(0.35)  # measurable queue wait
        job = store.claim_fg_job("owner-worker")
        assert job is not None
        assert job["claimed_at_epoch"] - job["created_at_epoch"] >= 0.25

        class _DecoupledFakeD2:
            def prepare_index_bundle(self, *args, **kwargs):
                time.sleep(0.35)  # measurable active indexing OUTSIDE DB transaction!
                return {"video_id": vid, "camera_id": cam, "sha": sha, "path": str(clip)}

            def persist_index_bundle(self, bundle, *, store):
                store.upsert_frame_embedding(
                    frame_id=f"fr_{uuid.uuid4().hex[:12]}",
                    camera_id=cam,
                    video_id=vid,
                    source_sha256=sha,
                    source_video_path=str(clip),
                    frame_idx=0,
                    timestamp_s=0.0,
                    duration_s=4.0,
                    frame_path="frame_0.png",
                    tile_id="full",
                    tile_bbox_xyxy=[0.0, 0.0, 10.0, 10.0],
                    semantic_model=SIGLIP2_384_VERSION,
                    semantic_vec=np.ones(768, dtype=np.float32),
                )
                return {"frames_sampled": 1, "active_frames_processed": 1, "frame_tile_rows_indexed": 1}

        monkeypatch.setenv("JARVISTRACE_STORAGE_ROOT", str(tmp_path))

        # 1. Wrong worker lease MUST fail and roll back the frame row atomically
        with pytest.raises(RuntimeError, match="expired lease"):
            publish_claim(store, _DecoupledFakeD2(), job, "wrong-worker")
        with store._connect() as db:
            cnt = db.execute("SELECT COUNT(*) AS n FROM fg_frames WHERE video_id=%s", (vid,)).fetchone()["n"]
        assert cnt == 0
        # Complete job1 cleanly with owner
        publish_claim(store, _DecoupledFakeD2(), job, "owner-worker")

        # 2. Fresh job2 without a prior failed attempt proves exact clock_timestamp() delay math!
        vid2 = f"perf_vid2_{uuid.uuid4().hex[:8]}"
        with store._connect() as db:
            db.execute(
                "INSERT INTO video_recordings(video_id, local_video_path, camera_id, fps, duration_seconds) VALUES (%s, %s, %s, 15, 4)",
                (vid2, str(clip), cam),
            )
            db.execute(
                "INSERT INTO app_recordings(video_id, filename, source_type, source_sha256, status, coverage_end_seconds) "
                "VALUES (%s, 'pg_clip.mp4', 'upload', %s, 'queued', 0)",
                (vid2, sha),
            )
        store.enqueue_fg_job(job_type="index_recording", video_id=vid2, camera_id=cam, source_sha256=sha)
        time.sleep(0.35)  # measurable queue wait
        job2 = store.claim_fg_job("owner-worker")
        assert job2 is not None

        class _DecoupledFakeD2Job2(_DecoupledFakeD2):
            def persist_index_bundle(self, bundle, *, store):
                store.upsert_frame_embedding(
                    frame_id=f"fr2_{uuid.uuid4().hex[:12]}",
                    camera_id=cam, video_id=vid2, source_sha256=sha, source_video_path=str(clip),
                    frame_idx=0, timestamp_s=0.0, duration_s=4.0, frame_path="frame_0.png",
                    tile_id="full", tile_bbox_xyxy=[0.0, 0.0, 10.0, 10.0],
                    semantic_model=SIGLIP2_384_VERSION, semantic_vec=np.ones(768, dtype=np.float32),
                )
                return {"frames_sampled": 1, "active_frames_processed": 1, "frame_tile_rows_indexed": 1}

        rep = publish_claim(store, _DecoupledFakeD2Job2(), job2, "owner-worker")
        jt = rep["job_timing"]
        with store._connect() as db:
            row = db.execute(
                "SELECT EXTRACT(EPOCH FROM (updated_at - created_at)) AS db_total_s FROM fg_inference_jobs WHERE job_id=%s",
                (job2["job_id"],),
            ).fetchone()
        db_total_s = float(row["db_total_s"])
        assert db_total_s >= 0.65
        assert abs((jt["queue_wait_s"] + jt["active_index_s"]) - db_total_s) < 0.20

        # 3. Verify pgvector HNSW ef_search + category-filtered search_observations_vector_768 + load_observations_by_ids
        from src.fine_grained.observation_store import IndexedObservation
        vec_bp = np.zeros(768, dtype=np.float32)
        vec_bp[0] = 1.0
        vec_bk = np.zeros(768, dtype=np.float32)
        vec_bk[1] = 1.0
        oid_bp = f"obs_bp_{uuid.uuid4().hex[:10]}"
        oid_bk = f"obs_bk_{uuid.uuid4().hex[:10]}"
        for oid, cat, vec in ((oid_bp, "backpack", vec_bp), (oid_bk, "book", vec_bk)):
            store.upsert_observation(
                IndexedObservation(
                    observation_id=oid, camera_id=cam, video_id=vid, source_sha256=sha,
                    source_video_path=str(clip), frame_idx=0, timestamp_s=0.0, duration_s=4.0,
                    track_id=1, category=cat, detector_confidence=0.9, detector_model="test",
                    bbox_xyxy=[10.0, 10.0, 100.0, 100.0], crop_path="c.png", mask_path="m.png",
                    quality={}, attributes={}, ocr_spans=[], spatial_relations=[],
                    semantic_embedding=vec.tolist(), semantic_model=SIGLIP2_384_VERSION,
                    appearance_embedding=vec.tolist(), appearance_model=f"{SIGLIP2_384_VERSION}:tight",
                    evidence={"is_child_component": False},
                )
            )
        hits_cat = store.search_observations_vector_768(vec_bp, camera_ids=[cam], categories=["backpack"], limit=10)
        assert [h["observation_id"] for h in hits_cat] == [oid_bp]
        hydrated = store.load_observations_by_ids([oid_bp], camera_ids=[cam])
        assert len(hydrated) == 1
        assert hydrated[0]["observation_id"] == oid_bp
        assert hydrated[0]["mask_path"] == "m.png"
        assert hydrated[0]["evidence"] == {"is_child_component": False}
        # Defense-in-depth RBAC scoping on load_observations_by_ids
        assert store.load_observations_by_ids([oid_bp], camera_ids=["unauthorized-cam"]) == []
        assert store.load_observations_by_ids([oid_bp], camera_ids=[]) == []
    finally:
        with psycopg.connect(**connection_parameters()) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def test_gpu_fail_fast_cpu_fallback_guard() -> None:
    """Verify GPUResourceManager(allow_cpu_fallback=False) and assert_adapter_on_cuda fail fast on CPU fallback."""
    class _FakeCpuAdapter:
        device = "cpu"
        _model = None

    with pytest.raises(RuntimeError, match="FAIL-FAST CPU FALLBACK GUARD"):
        assert_adapter_on_cuda(_FakeCpuAdapter(), "test_vlm")

    # Tight budget must raise MemoryError immediately when allow_cpu_fallback=False instead of silently running on CPU
    gm = GPUResourceManager(vram_budget_mb=100.0, allow_cpu_fallback=False, headroom_mb=0.0)
    with pytest.raises(MemoryError, match="VRAM budget exceeded"):
        gm.acquire("huge_model", lambda dev: object(), estimated_vram_mb=5000.0, prefer_device="cuda:0")


def test_physical_camera_benchmark_zero_ffmpeg_and_credential_redaction(tmp_path: Path, monkeypatch) -> None:
    """Verify physical-camera bench pulls directly via MediaMTX with zero local FFmpeg encoding and zero secret leaks."""
    from tools.perf_physical_camera_bench import (
        build_mediamtx_pull_config,
        parse_camera_specs,
        redact_rtsp_url,
        run_physical_camera_benchmark,
    )

    secret = "TopSecretTapoPass99!"
    monkeypatch.setenv("TEST_TAPO_CAM1_RTSP", f"rtsp://camadmin:{secret}@192.168.1.77:554/stream1")
    red = redact_rtsp_url(f"rtsp://camadmin:{secret}@192.168.1.77:554/stream1")
    assert secret not in red and "camadmin" not in red and "192.168.1.77:554/stream1" in red

    specs = parse_camera_specs(["CAM-TAPO-1=env:TEST_TAPO_CAM1_RTSP"])
    assert len(specs) == 1 and specs[0].camera_id == "CAM-TAPO-1" and specs[0].mediamtx_path == "cam-tapo-1"

    with pytest.raises(ValueError, match="rtsp://"):
        parse_camera_specs(["CAM-BAD=http://192.168.1.77/video"])

    yml = build_mediamtx_pull_config(
        specs,
        rtsp_port=18554,
        recordings_dir=tmp_path / "recs",
        hook_cmd_template='python hook.py "{camera_id}" "$MTX_SEGMENT_PATH"',
        segment_duration_s=20,
    )
    assert "sourceProtocol: tcp" in yml
    assert "recordFormat: fmp4" in yml
    assert "recordSegmentDuration: 20s" in yml
    assert "ffmpeg" not in yml.lower()

    out_json = tmp_path / "dryrun.json"
    rep = run_physical_camera_benchmark(
        specs,
        run_dir=tmp_path / "work",
        out_json=out_json,
        dry_run=True,
    )
    assert rep["mode"] == "dry_run"
    assert rep["local_ffmpeg_encoders_spawned"] == 0
    raw_report = out_json.read_text(encoding="utf-8")
    assert secret not in raw_report and "camadmin" not in raw_report


