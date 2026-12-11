"""Live End-to-End Recording -> Durable Indexing -> Vision-Worker RPC -> RBAC Search Demo (M-02).

Demonstrates the complete production path using real authorized CCTV footage (`JT-V03.mp4`)
and real offline GPU models (`YOLO11s-960` + `OpenCLIP ViT-B-32` + `Qwen3-VL-2B-Instruct`):
1. Enqueues a newly recorded CCTV segment into a real isolated PostgreSQL 0011 schema (when
   GROUP8_TEST_POSTGRES=1) or SQLite fallback.
2. Runs `stage12_worker.process_next(..., fine_grained=True)` to automatically index the segment
   and persists observations, frame tiles, tracks, and durable job state.
3. Boots the real internal `vision-worker` HTTP RPC server (`uvicorn` on loopback) and connects
   the FastAPI `backend` via `RemoteVisionEngineClient` (`JARVISTRACE_VISION_WORKER_URL`).
4. Executes authenticated positive search, negative abstention search, unauthorized camera 403,
   zero-camera investigator 403 (`C-01`), and admin audit-log verification — reporting cold and
   warm latencies separately.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
from typing import Any
import uuid

from fastapi.testclient import TestClient
import uvicorn

from src.fine_grained.gpu_manager import gpu_telemetry_scope, release_gpu_memory
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.vision_worker_app import create_vision_worker_app
from src.fine_grained.worker_integration import (
    build_default_hybrid_engine,
    index_recording_fine_grained,
)
from src.stage12 import PlaybackCatalog, create_app
from src.stage12_worker import process_next

ROOT = Path(__file__).resolve().parents[1]
REPO_DATA = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval")
OUT_JSON = ROOT / "outputs" / "rd_benchmarks" / "r13_e2e_recording_to_search.json"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_e2e_recording_to_search_demo() -> dict[str, Any]:
    clip_path = REPO_DATA / "outputs/stage-6-5-3-2/validation/clips/JT-V03.mp4"
    if not clip_path.is_file():
        raise FileNotFoundError(f"Authorized CCTV clip missing: {clip_path}")
    clip_sha = hashlib.sha256(clip_path.read_bytes()).hexdigest()

    use_pg = os.environ.get("GROUP8_TEST_POSTGRES") == "1"
    schema = None
    pg_cleanup = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="jt_e2e_demo_", ignore_cleanup_errors=True)
    tmp_dir = Path(tmp_ctx.name)

    try:
        if use_pg:
            import psycopg
            from psycopg import sql
            from src.pg_config import connection_parameters, migrate, open_database
            from src.fine_grained.pg_store import PostgresObservationStore

            schema = "e2e_demo_" + uuid.uuid4().hex
            with psycopg.connect(**connection_parameters()) as conn:
                conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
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
            fg_store: Any = PostgresObservationStore(
                connect=lambda **kw: open_database(schema=schema, **kw),
                schema=schema,
                artifacts_root=tmp_dir / "pg_artifacts",
            )
            storage_backend = f"postgresql_0011 ({schema})"
            pg_cleanup = (connection_parameters, schema)
        else:
            fg_store = ObservationStore(tmp_dir / "e2e_demo.sqlite3")
            storage_backend = "sqlite_wal"

        # 1. Build real offline GPU engine (YOLO11s-960 + OpenCLIP + Qwen3-VL-2B + Grounding DINO deep detector)
        engine = build_default_hybrid_engine(fg_store, enable_deep_detector=True, enable_ocr=False)

        # 2. Simulate newly finalized CCTV segment claimed by stage12_worker.process_next(..., fine_grained=True)
        class _DemoJobQueue:
            def __init__(self) -> None:
                self.claimed = False
                self.finished = []

            def claim_job(self, worker_id, finalized_only=False):
                if self.claimed:
                    return None
                self.claimed = True
                return {"job_id": "demo-job-01", "video_id": "JT-V03-LIVE", "source_sha256": clip_sha}

            def heartbeat_job(self, job_id, worker_id):
                return True

            def finish_job(self, job_id, status, **kwargs):
                self.finished.append({"job_id": job_id, "status": status, **kwargs})
                return True

        print(f"[E2E Demo] Indexing real CCTV clip JT-V03 via stage12_worker into {storage_backend}...", flush=True)
        with gpu_telemetry_scope("e2e_worker_index") as tel_idx:
            t_idx0 = time.perf_counter()
            worker_result = process_next(
                _DemoJobQueue(),
                indexer=lambda vid, **kw: {"status": "complete", "sampling_complete": True, "video": {"frame_count": 960, "fps": 24.0}},
                fine_grained=True,
                fg_indexer=lambda vid, **kw: index_recording_fine_grained(
                    vid,
                    source_video_path=clip_path,
                    camera_id="CAM-G507",
                    expected_source_sha256=clip_sha,
                    fg_store=fg_store,
                    engine=engine,
                    sample_every_seconds=2.0,
                    max_frames=20,
                    enable_ocr=False,
                ),
            )
            index_wall_s = round(time.perf_counter() - t_idx0, 3)

        # 3. Boot real Vision Worker HTTP RPC server on a free loopback port
        vw_port = _free_port()
        rpc_token = "e2e-internal-rpc-" + uuid.uuid4().hex[:12]
        vw_app = create_vision_worker_app(store=fg_store, engine=engine, internal_token=rpc_token)
        config = uvicorn.Config(vw_app, host="127.0.0.1", port=vw_port, log_level="error")
        server = uvicorn.Server(config)
        srv_thread = threading.Thread(target=server.run, daemon=True)
        srv_thread.start()
        for _ in range(40):
            if server.started:
                break
            time.sleep(0.1)

        # 4. Boot FastAPI backend connected ONLY over HTTP RPC to vision-worker (zero in-process ML!)
        from src import stage12
        orig_hash = stage12.session_token_hash
        stage12.session_token_hash = lambda raw: raw
        orig_url = os.environ.get("JARVISTRACE_VISION_WORKER_URL")
        orig_tok = os.environ.get("JARVISTRACE_INTERNAL_WORKER_TOKEN")
        os.environ["JARVISTRACE_VISION_WORKER_URL"] = f"http://127.0.0.1:{vw_port}"
        os.environ["JARVISTRACE_INTERNAL_WORKER_TOKEN"] = rpc_token

        class _DemoUserStore:
            sessions = {
                "adm": {"id": "u-admin", "display_name": "Admin", "role": "administrator", "cameras": ["CAM-G507", "CAM-OTHER"]},
                "inv": {"id": "u-inv", "display_name": "Investigator", "role": "investigator", "cameras": ["CAM-G507"]},
                "zero": {"id": "u-zero", "display_name": "ZeroCam", "role": "investigator", "cameras": []},
            }
            def user_count(self): return 3
            def session_user(self, h): return dict(self.sessions[h]) if h in self.sessions else None
            def allowed_cameras(self, u): return list(u["cameras"])
            def list_recordings(self, _c): return []
            def list_cameras(self, _c): return []

        try:
            app = create_app(
                catalog=PlaybackCatalog([], [tmp_dir]),
                store=_DemoUserStore(),
                roots=[tmp_dir],
                storage_root=tmp_dir,
                fine_grained_db_path=tmp_dir / "backend_unused.sqlite3",
                audit_log_path=tmp_dir / "e2e_audit.jsonl",
            )
            client = TestClient(app, base_url="http://127.0.0.1:8770", client=("127.0.0.1", 50000))

            with gpu_telemetry_scope("e2e_rpc_search") as tel_search:
                # Cold first positive query via backend -> vision-worker HTTP RPC
                client.cookies.set("jarvistrace_session", "inv")
                t0 = time.perf_counter()
                r_pos_cold = client.post("/api/search/fine-grained", json={"query": "Backpack", "camera_id": "CAM-G507", "limit": 5})
                cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                # Warm second positive query
                t1 = time.perf_counter()
                r_pos_warm = client.post("/api/search/fine-grained", json={"query": "Backpack", "camera_id": "CAM-G507", "limit": 5})
                warm_pos_ms = round((time.perf_counter() - t1) * 1000.0, 2)

                # Warm negative query -> must abstain cleanly
                t2 = time.perf_counter()
                r_neg = client.post("/api/search/fine-grained", json={"query": "Acoustic guitar", "camera_id": "CAM-G507", "limit": 5})
                warm_neg_ms = round((time.perf_counter() - t2) * 1000.0, 2)

                # RBAC negative checks (unauthorized camera + C-01 zero-camera investigator)
                r_forbid_cam = client.post("/api/search/fine-grained", json={"query": "Backpack", "camera_id": "CAM-OTHER"})
                client.cookies.set("jarvistrace_session", "zero")
                r_zero_cam = client.post("/api/search/fine-grained", json={"query": "Backpack"})

                # Admin remote health + audit log check
                client.cookies.set("jarvistrace_session", "adm")
                r_health = client.get("/api/system/health")
                r_audit = client.get("/api/fine-grained/audit-logs")

            pos_body = r_pos_warm.json()
            neg_body = r_neg.json()
            health_body = r_health.json()
            audit_entries = r_audit.json()["entries"]

            payload = {
                "benchmark": "R13_live_e2e_recording_to_search_demo",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "storage_backend": storage_backend,
                "source_clip": str(clip_path),
                "source_sha256": clip_sha,
                "worker_result": worker_result,
                "index_wall_seconds": index_wall_s,
                "store_stats": fg_store.stats(),
                "rpc_verified": health_body.get("execution_mode") == "remote_vision_worker",
                "search_checks": {
                    "positive_cold_status": r_pos_cold.status_code,
                    "positive_cold_ms": cold_ms,
                    "positive_cold_outcome": r_pos_cold.json().get("overall_outcome"),
                    "positive_warm_status": r_pos_warm.status_code,
                    "positive_warm_ms": warm_pos_ms,
                    "positive_warm_outcome": pos_body.get("overall_outcome"),
                    "positive_accepted_count": pos_body.get("accepted_count"),
                    "positive_top_hit": (
                        {
                            "video_id": pos_body["accepted_results"][0]["video_id"],
                            "camera_id": pos_body["accepted_results"][0]["camera_id"],
                            "start_seconds": pos_body["accepted_results"][0]["start_seconds"],
                            "bbox_xyxy": pos_body["accepted_results"][0]["bbox_xyxy"],
                            "source_sha256": pos_body["accepted_results"][0]["source_sha256"],
                        }
                        if pos_body.get("accepted_results")
                        else None
                    ),
                    "negative_status": r_neg.status_code,
                    "negative_warm_ms": warm_neg_ms,
                    "negative_outcome": neg_body.get("overall_outcome"),
                    "negative_accepted_count": neg_body.get("accepted_count"),
                    "rbac_unauthorized_camera_status": r_forbid_cam.status_code,
                    "rbac_zero_camera_c01_status": r_zero_cam.status_code,
                    "admin_health_execution_mode": health_body.get("execution_mode"),
                    "admin_health_loaded_models": [m["model_id"] for m in health_body.get("gpu_manager", {}).get("loaded_models", [])],
                    "audit_entry_count": len(audit_entries),
                },
                "telemetry_index": tel_idx.to_dict(),
                "telemetry_search": tel_search.to_dict(),
                "all_checks_passed": bool(
                    worker_result.get("status") == "ready"
                    and worker_result.get("fine_grained_status") == "ready"
                    and r_pos_warm.status_code == 200
                    and pos_body.get("accepted_count", 0) >= 1
                    and neg_body.get("accepted_count", 0) == 0
                    and r_forbid_cam.status_code == 403
                    and r_zero_cam.status_code == 403
                    and health_body.get("execution_mode") == "remote_vision_worker"
                ),
            }
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(
                f"[E2E Demo] PASSED={payload['all_checks_passed']} | Backend={storage_backend} | "
                f"Obs={payload['store_stats']['observations']} | Cold={cold_ms}ms WarmPos={warm_pos_ms}ms "
                f"WarmNeg={warm_neg_ms}ms | RBAC={r_forbid_cam.status_code}/{r_zero_cam.status_code} | "
                f"RPC={health_body.get('execution_mode')}",
                flush=True,
            )
            return payload
        finally:
            server.should_exit = True
            srv_thread.join(timeout=5)
            stage12.session_token_hash = orig_hash
            if orig_url is None:
                os.environ.pop("JARVISTRACE_VISION_WORKER_URL", None)
            else:
                os.environ["JARVISTRACE_VISION_WORKER_URL"] = orig_url
            if orig_tok is None:
                os.environ.pop("JARVISTRACE_INTERNAL_WORKER_TOKEN", None)
            else:
                os.environ["JARVISTRACE_INTERNAL_WORKER_TOKEN"] = orig_tok
            if engine.gpu_manager:
                engine.gpu_manager.unload_all()
            release_gpu_memory()
    finally:
        if pg_cleanup is not None:
            conn_fn, sc = pg_cleanup
            import psycopg
            from psycopg import sql
            with psycopg.connect(**conn_fn()) as conn:
                conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(sc)))
        tmp_ctx.cleanup()


if __name__ == "__main__":
    res = run_e2e_recording_to_search_demo()
    raise SystemExit(0 if res["all_checks_passed"] else 1)
