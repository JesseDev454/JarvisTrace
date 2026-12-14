"""Gate D.2 Native Windows Full Real-Service End-to-End Verification (Section 4).

Exercises the complete live application stack natively on Windows against a disposable
PostgreSQL 17 (pgvector 0.8.7) container migrated to ``0013_d2_siglip768_and_association``:
  RTSP (FFmpeg) -> MediaMTX (native Windows) -> segment completion hook (with vision offline)
  -> duplicate hook idempotency -> crashed-worker lease recovery -> Gate D.2 vision-worker
  (OmDet+GDINO, SAM 2.1, SigLIP 2 384 768-dim pgvector, PP-OCRv6, RAFT, Qwen3-VL)
  -> concurrent search during indexing -> authenticated natural-language searches
  (OCR, spatial, temporal, negative) -> SHA-256 original playback + FFprobe PTS frame parity
  -> RBAC denial + mid-session revocation + audit log verification -> recording independence
  with vision-worker stopped.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

import httpx

DEFAULT_CLIP = Path("datasets_rd/controlled_fine_grained/clips/ctrl_01_desk_laptops_clean.mp4")
DEFAULT_MEDIAMTX = Path(r"C:\Users\hp\Downloads\mediamtx_v1.21.3_windows_amd64\mediamtx.exe")
OUT_DIR = Path("outputs/GateD2/native_windows_e2e")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for(fn, timeout: float = 180.0, interval: float = 0.5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        val = fn()
        if val:
            return val
        time.sleep(interval)
    raise TimeoutError(f"Timed out waiting for {getattr(fn, '__name__', 'condition')}")


def run_native_windows_e2e(
    clip: Path = DEFAULT_CLIP,
    mediamtx_exe: Path = DEFAULT_MEDIAMTX,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    clip = clip.resolve()
    if not clip.is_file():
        raise FileNotFoundError(f"Clip missing: {clip}")
    if not mediamtx_exe.is_file():
        raise FileNotFoundError(f"MediaMTX binary missing: {mediamtx_exe}")

    target_out = Path(out_dir)
    if target_out.exists():
        shutil.rmtree(target_out)
    target_out.mkdir(parents=True, exist_ok=True)
    run_dir = target_out.resolve()
    (run_dir / "managed").mkdir(exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)

    pg_port = _free_port()
    api_port = _free_port()
    rpc_port = _free_port()
    rtsp_port = _free_port()
    cname = "jt_d2_native_pg_" + secrets.token_hex(4)
    pg_pw = secrets.token_hex(16)
    hook_tok = secrets.token_hex(24)
    rpc_tok = secrets.token_hex(24)
    cam_key = "d2win" + secrets.token_hex(3)
    inv_pw = secrets.token_hex(16) + "xA9!"
    inv_email = f"{cam_key}@example.org"

    evidence: dict[str, Any] = {
        "mode": "native_windows_e2e",
        "clip": clip.name,
        "camera_id": cam_key,
        "events": [],
    }

    def log_ev(name: str, **kw: Any) -> None:
        entry = {"event": name, "t": round(time.time(), 3), **kw}
        evidence["events"].append(entry)
        print(f"[D2 Native] {name}: {kw}", flush=True)

    try:
        # 1. Start disposable PostgreSQL 17 (pgvector 0.8.7) container and run bootstrap + 0013 migration
        subprocess.run(
            [
                "docker", "run", "-d", "--name", cname,
                "-p", f"127.0.0.1:{pg_port}:5432",
                "-e", "POSTGRES_USER=gateb",
                "-e", f"POSTGRES_PASSWORD={pg_pw}",
                "-e", "POSTGRES_DB=gateb",
                "pgvector/pgvector:0.8.7-pg17",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        _wait_for(
            lambda: subprocess.run(
                ["docker", "exec", cname, "pg_isready", "-U", "gateb", "-d", "gateb"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ).returncode == 0,
            timeout=45.0,
        )
        with Path("deploy/bootstrap.sql").open("rb") as sql_fh:
            subprocess.run(
                ["docker", "exec", "-i", cname, "psql", "-U", "gateb", "-d", "gateb", "-v", "ON_ERROR_STOP=1"],
                stdin=sql_fh, check=True, stdout=subprocess.DEVNULL,
            )

        env_vars = {
            "DB_HOST": "127.0.0.1",
            "DB_PORT": str(pg_port),
            "DB_NAME": "gateb",
            "DB_USER": "gateb",
            "DB_PASSWORD": pg_pw,
            "JARVISTRACE_STORAGE_ROOT": str(run_dir / "managed"),
            "JARVISTRACE_MEDIAMTX_RECORDINGS_ROOT": str(run_dir / "recordings"),
            "JARVISTRACE_MEDIAMTX_TOKEN": hook_tok,
            "JARVISTRACE_MEDIAMTX_HOOK_PORT": str(api_port),
            "JARVISTRACE_FG_ARTIFACTS": str(run_dir / "artifacts"),
            "JARVISTRACE_FG_BACKEND": "postgres",
            "JARVISTRACE_RETRIEVAL_STACK": "d2",
            "JARVISTRACE_VERIFICATION_STRATEGY": "hybrid_staged",
            "JARVISTRACE_AUX_MODELS_DIR": str(Path("outputs/GateC").resolve()),
            "JARVISTRACE_VISION_WORKER_URL": f"http://127.0.0.1:{rpc_port}",
            "JARVISTRACE_INTERNAL_WORKER_TOKEN": rpc_tok,
            "JARVISTRACE_ENABLE_FINE_GRAINED_INDEXING": "1",
            "JARVISTRACE_VISION_JOB_LOOP": "1",
            "JARVISTRACE_WARM_CLIP": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "YOLO_AUTOINSTALL": "false",
        }
        os.environ.update(env_vars)
        (run_dir / "recordings").mkdir(exist_ok=True)

        from src.pg_config import migrate, open_database
        from src.stage12_workspace import PostgresWorkspaceStore

        migrate()
        with open_database(readonly=True) as conn:
            ver = conn.execute("SELECT version_num FROM alembic_version").fetchone()["version_num"]
        assert ver == "0013_d2_siglip768_assoc", f"Unexpected alembic version: {ver}"
        log_ev("migrated", alembic_version=ver)

        ws = PostgresWorkspaceStore()
        ws.create_camera(cam_key, "Gate D.2 Native Loopback", mtx_path=cam_key)
        ws.create_user("Gate D.2 Investigator", inv_email, inv_pw, "investigator", [cam_key])

        mtx_cfg = run_dir / "mediamtx.yml"
        mtx_cfg.write_text(
            f"""rtspAddress: 127.0.0.1:{rtsp_port}
rtspTransports: [tcp]
readTimeout: 30s
rtmp: no
hls: no
webrtc: no
srt: no
moq: no
pathDefaults:
  record: yes
  recordPath: {(run_dir / 'recordings').as_posix()}/%path/%s-%f
  recordSegmentDuration: 60s
  recordDeleteAfter: 0s
  runOnRecordSegmentComplete: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/mediamtx_segment_hook.ps1
paths:
  {cam_key}: {{}}
""",
            encoding="utf-8",
        )

        with ExitStack() as stack:
            def launch(name: str, args: list[str], listen_port: int) -> subprocess.Popen:
                lf = stack.enter_context((run_dir / f"{name}.log").open("wb"))
                proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, env=os.environ.copy())

                def _close() -> None:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()

                stack.callback(_close)

                def _ready() -> bool:
                    if proc.poll() is not None:
                        raise RuntimeError(f"{name} exited early ({proc.returncode}); check {run_dir / (name + '.log')}")
                    with socket.socket() as s:
                        return s.connect_ex(("127.0.0.1", listen_port)) == 0

                _wait_for(_ready, timeout=60.0)
                return proc

            # 2. Launch API and MediaMTX while vision-worker is OFFLINE!
            launch("api", [sys.executable, "-m", "src.stage12", "--port", str(api_port)], api_port)
            launch("mtx", [str(mediamtx_exe), str(mtx_cfg)], rtsp_port)

            client = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{api_port}", trust_env=False, timeout=180.0))
            client.post("/api/login", json={"email": inv_email, "password": inv_pw}).raise_for_status()

            # 3. Publish authorized clip over real RTSP -> MediaMTX recording (vision-worker still OFFLINE!)
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-re", "-i", str(clip), "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-bf", "0", "-g", "16",
                    "-f", "rtsp", "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:{rtsp_port}/{cam_key}",
                ],
                check=True,
            )
            _wait_for(lambda: "recording stopped" in (run_dir / "mtx.log").read_text(errors="ignore").lower(), timeout=20.0)
            time.sleep(1.5)
            segs = list((run_dir / "recordings" / cam_key).glob("*.mp4"))
            assert len(segs) == 1, f"Expected 1 segment, got {segs}"
            segment = segs[0]
            seg_sha = hashlib.sha256(segment.read_bytes()).hexdigest()

            # Wait for automatic Windows MediaMTX hook registration
            def _registered():
                with open_database(readonly=True) as conn:
                    return conn.execute("SELECT video_id FROM mediamtx_segment_events WHERE camera_id=%s", (cam_key,)).fetchone()

            _wait_for(_registered, timeout=35.0)

            # Duplicate notification checks idempotency!
            dup1 = client.post(
                "/api/mediamtx/segment",
                json={"path": cam_key, "segment_path": str(segment)},
                headers={"Authorization": f"Bearer {hook_tok}"},
            )
            assert dup1.status_code == 202 and dup1.json().get("duplicate") is True
            vid = dup1.json()["video_id"]
            log_ev("recorded_and_idempotent_hook_vision_offline", video_id=vid, segment_sha256=seg_sha[:16])

            def _fg_job():
                with open_database(readonly=True) as conn:
                    rows = conn.execute(
                        "SELECT job_id, status, attempt_count, error_message, result_json FROM fg_inference_jobs WHERE video_id=%s",
                        (vid,),
                    ).fetchall()
                    assert len(rows) == 1, f"Expected 1 durable job, got {len(rows)}"
                    return rows[0]

            assert _fg_job()["status"] == "queued"

            # Run Stage 12 worker in isolated subprocess so legacy GPU lifetime ends before vision-worker starts
            s12_out = subprocess.check_output(
                [sys.executable, "-c", "from src.stage12_worker import process_next; import json; print(json.dumps(process_next()))"],
                text=True, timeout=180, env=os.environ.copy(),
            )
            s12_res = json.loads(s12_out.splitlines()[-1])
            assert s12_res["status"] == "ready" and s12_res["fine_grained_status"] == "queued"
            log_ev("stage12_ready", video_id=vid, fg_status=s12_res["fine_grained_status"])

            # 4. Simulate interrupted/crashed worker (lease_seconds=1, exits without finishing)
            subprocess.run(
                [
                    sys.executable, "-c",
                    "from src.fine_grained.pg_store import PostgresObservationStore as S; "
                    f"j = S().claim_fg_job('crashed-worker-d2', lease_seconds=1); assert j['video_id'] == {vid!r}",
                ],
                check=True, env=os.environ.copy(),
            )
            assert _fg_job()["status"] == "running" and _fg_job()["attempt_count"] == 1
            log_ev("simulated_worker_crash_lease_active", attempt=1)

            # 5. Launch real Gate D.2 vision-worker (recovers expired lease on attempt 2!)
            t_vw0 = time.monotonic()
            vw_proc = launch(
                "vision",
                [
                    sys.executable, "-m", "uvicorn",
                    "src.fine_grained.vision_worker_app:create_vision_worker_app",
                    "--factory", "--host", "127.0.0.1", "--port", str(rpc_port),
                ],
                rpc_port,
            )
            # Unauthorized internal RPC must return 401
            assert client.get(f"http://127.0.0.1:{rpc_port}/internal/health").status_code == 401
            vw_health = client.get(
                f"http://127.0.0.1:{rpc_port}/internal/health",
                headers={"Authorization": f"Bearer {rpc_tok}"},
            ).raise_for_status().json()
            assert vw_health.get("retrieval_stack") == "d2"
            log_ev("vision_worker_started", warmup=vw_health.get("warmup"), retrieval_stack=vw_health.get("retrieval_stack"))

            # Wait for lease recovery attempt 2 to start, then issue concurrent search!
            _wait_for(lambda: _fg_job()["attempt_count"] == 2, timeout=60.0)
            t_conc = time.monotonic()
            conc_resp = client.post(
                "/api/search/fine-grained",
                json={"query": "Find a laptop with a NASA sticker", "camera_id": cam_key, "video_id": vid, "use_reranker": True},
            )
            conc_ms = round((time.monotonic() - t_conc) * 1000.0, 2)
            assert conc_resp.status_code in (200, 503), f"Unexpected concurrent status: {conc_resp.status_code}"
            log_ev("concurrent_search_during_indexing", status=conc_resp.status_code, ms=conc_ms)

            # Wait for Gate D.2 indexing job completion
            _wait_for(lambda: _fg_job()["status"] in ("ready", "failed"), timeout=420.0, interval=1.0)
            job_final = _fg_job()
            assert job_final["status"] == "ready", f"D.2 indexing job failed: {job_final}"
            index_wall_s = round(time.monotonic() - t_vw0, 2)

            with open_database(readonly=True) as conn:
                obs_cnt = conn.execute(
                    "SELECT COUNT(*) AS total, COUNT(embedding_768) AS emb768 FROM fg_observations WHERE video_id=%s", (vid,)
                ).fetchone()
                fr_cnt = conn.execute(
                    "SELECT COUNT(*) AS total, COUNT(embedding_768) AS emb768 FROM fg_frames WHERE video_id=%s", (vid,)
                ).fetchone()
                tr_cnt = conn.execute("SELECT COUNT(*) AS total FROM fg_track_histories WHERE video_id=%s", (vid,)).fetchone()
            assert obs_cnt["total"] == obs_cnt["emb768"] > 0
            assert fr_cnt["total"] == fr_cnt["emb768"] > 0
            log_ev(
                "d2_indexed_postgres_768",
                wall_s=index_wall_s,
                observations=obs_cnt["total"],
                frames=fr_cnt["total"],
                tracks=tr_cnt["total"],
                attempt_count=job_final["attempt_count"],
                result=json.loads(job_final["result_json"] or "{}"),
            )

            # 6. Execute live authenticated D.2 natural-language searches (OCR, spatial, temporal, negative)
            # Restricted camera must return 403!
            assert client.post(
                "/api/search/fine-grained",
                json={"query": "Find a laptop", "camera_id": "unauthorized_cam"},
            ).status_code == 403

            search_checks = [
                ("ocr_nasa", "Find a laptop with a NASA sticker", True),
                ("spatial_bottle_laptop", "Find a bottle beside a laptop", True),
                ("temporal_bottle_moved", "Find when a bottle was moved", True),
                ("negative_umbrella", "Find an umbrella", False),
            ]
            search_outputs: dict[str, Any] = {}
            first_hit = None
            for tag, qtext, expect_confirmed in search_checks:
                ts0 = time.monotonic()
                r = client.post(
                    "/api/search/fine-grained",
                    json={
                        "query": qtext,
                        "camera_id": cam_key,
                        "video_id": vid,
                        "use_reranker": True,
                        "verification_strategy": "hybrid_staged",
                        "bypass_cache": True,
                    },
                ).raise_for_status().json()
                el_ms = round((time.monotonic() - ts0) * 1000.0, 2)
                assert "crop_path" not in json.dumps(r) and "source_video_path" not in json.dumps(r)
                if expect_confirmed:
                    assert r["product_outcome"] == "confirmed_match" and r["confirmed_count"] >= 1, f"{tag} failed: {r}"
                    if first_hit is None:
                        first_hit = r["confirmed_results"][0]
                else:
                    assert r["confirmed_count"] == 0, f"Negative {tag} falsely confirmed: {r}"
                search_outputs[tag] = {
                    "query": qtext,
                    "wall_ms": el_ms,
                    "product_outcome": r["product_outcome"],
                    "confirmed_count": r["confirmed_count"],
                    "review_mode_count": r["review_mode_count"],
                    "vlm_calls": r.get("vlm_calls"),
                    "stage_used": r.get("verification_stage_used"),
                    "top_hit": r["confirmed_results"][0] if r["confirmed_results"] else None,
                }
                log_ev(f"search_{tag}", wall_ms=el_ms, outcome=r["product_outcome"], confirmed=r["confirmed_count"], vlm_calls=r.get("vlm_calls"))

            evidence["searches"] = search_outputs
            # Inspect post-search GPU manager status to confirm SigLIP 2 + Qwen3-VL co-residence (QA-02)
            vw_post = client.get(
                f"http://127.0.0.1:{rpc_port}/internal/health",
                headers={"Authorization": f"Bearer {rpc_tok}"},
            ).raise_for_status().json()
            evidence["post_search_gpu_manager"] = vw_post.get("gpu_manager")
            log_ev("post_search_gpu_status", loaded=[m["model_id"] for m in (vw_post.get("gpu_manager") or {}).get("loaded_models", [])], evictions=(vw_post.get("gpu_manager") or {}).get("eviction_count"))

            # 7. Verify original playback SHA-256 + FFprobe exact sequential PTS frame match
            recs = client.get("/api/recordings").raise_for_status().json()["recordings"]
            rec = next(x for x in recs if x["video_id"] == vid)
            video_bytes = client.get(rec["playback_url"]).raise_for_status().content
            pb_sha = hashlib.sha256(video_bytes).hexdigest()
            assert pb_sha == seg_sha, "Playback SHA-256 differs from recorded segment"
            pb_path = run_dir / "playback.mp4"
            pb_path.write_bytes(video_bytes)
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(pb_path),
            ], text=True))
            pts = [float(f["best_effort_timestamp_time"]) for f in probe["frames"]]
            target_t = float(first_hit["best_timestamp_s"])
            f_idx = next(i for i, t in enumerate(pts) if (t - pts[0]) >= target_t - 1e-6)
            pts_err = round(abs((pts[f_idx] - pts[0]) - target_t), 6)
            assert pts_err <= 0.5
            hit_png = run_dir / "verified_hit_frame.png"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", str(target_t), "-i", str(pb_path), "-frames:v", "1", str(hit_png)], check=True)
            seq_png = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(pb_path), "-vf", f"select=eq(n\\,{f_idx})",
                "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-",
            ])
            assert hit_png.read_bytes() == seq_png
            pb_path.unlink(missing_ok=True)
            log_ev("playback_verified", sha256=pb_sha[:16], target_s=target_t, pts_err_s=pts_err)

            # 8. Stop vision-worker and verify playback remains completely operational (recording/playback independence!)
            vw_proc.terminate()
            vw_proc.wait(timeout=15)
            assert client.get(rec["playback_url"]).status_code == 200
            fail_search = client.post(
                "/api/search/fine-grained",
                json={"query": "Find a laptop", "camera_id": cam_key, "video_id": vid},
            )
            assert fail_search.status_code == 503
            log_ev("playback_independent_of_vision_worker_outage", playback_status=200, search_status=fail_search.status_code)

            # 9. Mid-session permission revocation -> immediate 403 on BOTH search and previously authorized playback + audit log!
            with open_database() as conn:
                deleted = conn.execute("DELETE FROM app_camera_access WHERE camera_id=%s", (cam_key,)).rowcount
                assert deleted == 1
            assert client.post("/api/search/fine-grained", json={"query": "Find a laptop", "camera_id": cam_key}).status_code == 403
            assert client.get(rec["playback_url"]).status_code == 403
            with open_database(readonly=True) as conn:
                denied_audits = conn.execute(
                    "SELECT COUNT(*) AS n FROM fg_security_audit_logs WHERE outcome='denied_camera_scope'"
                ).fetchone()["n"]
            assert denied_audits >= 2
            log_ev("permission_revocation_verified", revoked_search=403, revoked_playback=403, denied_audit_rows=denied_audits)

        evidence["status"] = "PASS"
    finally:
        subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Clean managed mp4 copies to avoid bloat while keeping evidence JSON + verified PNG
        for sub in ("managed", "recordings"):
            p = run_dir / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)

    out_json = run_dir / "evidence.json"
    out_json.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"[D2 Native] COMPLETE: {out_json}", flush=True)
    return evidence


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    run_native_windows_e2e(out_dir=Path(args.out_dir))
