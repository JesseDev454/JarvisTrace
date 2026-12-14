"""Gate D.2 Docker Compose Full Real-Service End-to-End Verification (Section 4).

Builds two thin local code-overlay images (zero downloads — layering updated ``src/``,
``migrations/``, and ``deploy/`` onto cached ``jtgateb384-backend:latest`` and
``jtgateb384-vision-worker:latest``), launches a disposable Compose project via
``deploy/docker-compose.yml``, and executes:
  1. PostgreSQL 17 + pgvector migration to ``0013_d2_siglip768_and_association``
  2. Live FFmpeg RTSP publish -> Linux MediaMTX recording while vision-worker is offline
  3. Authenticated RTX 4060 GPU vision-worker startup (``JARVISTRACE_RETRIEVAL_STACK=d2``)
  4. Automatic Gate D.2 indexing -> verified ``embedding_768`` rows in PostgreSQL
  5. Authenticated fine-grained searches through Caddy proxy -> backend -> vision-worker
     (positive OCR, positive attribute, absent negative, worker stop/restart recovery)
  6. Playback independence when vision-worker is stopped + exact SHA-256 & FFprobe PTS frame match
  7. RBAC denial (403) and mid-session permission revocation (403 search + 403 playback)
  8. Complete disposable Compose project & volume teardown.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import time
from typing import Any

import httpx

DEFAULT_CLIP = Path("datasets_rd/controlled_fine_grained/clips/ctrl_01_desk_laptops_clean.mp4")
OUT_DIR = Path("outputs/GateD2/docker_compose_e2e")


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def _until(probe, timeout: float = 420.0, interval: float = 2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        val = probe()
        if val:
            return val
        time.sleep(interval)
    raise TimeoutError(f"Timeout waiting for {getattr(probe, '__name__', 'probe')}")


def _build_d2_overlays(work_dir: Path) -> None:
    """Layer current src/, migrations/, deploy/ onto cached Gate B images offline (~3s, zero downloads)."""
    for base_img, tag in (
        ("jtgateb384-backend:latest", "jtd2-backend:latest"),
        ("jtgateb384-vision-worker:latest", "jtd2-vision-worker:latest"),
    ):
        df = work_dir / f"Dockerfile.{tag.split(':')[0]}"
        df.write_text(
            f"""FROM {base_img}
COPY src/ /app/src/
COPY migrations/ /app/migrations/
COPY deploy/ /app/deploy/
""",
            encoding="utf-8",
        )
        subprocess.run(["docker", "build", "-q", "-t", tag, "-f", str(df), "."], check=True)


def run_docker_compose_e2e(clip: Path = DEFAULT_CLIP, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    clip = clip.resolve()
    _require(clip.is_file(), f"Missing clip: {clip}")
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    aux = Path("outputs/GateC").resolve()
    _require(hub.is_dir(), f"Missing HF cache: {hub}")
    _require(aux.is_dir(), f"Missing aux models dir: {aux}")

    target_out = Path(out_dir)
    if target_out.exists():
        shutil.rmtree(target_out)
    target_out.mkdir(parents=True, exist_ok=True)
    _build_d2_overlays(target_out)

    project = "jtd2verify" + secrets.token_hex(4)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        http_port = int(sock.getsockname()[1])

    env = dict(
        os.environ,
        DB_USER="gateb",
        DB_NAME="gateb",
        DB_PASSWORD=secrets.token_hex(24),
        JARVISTRACE_HTTP_PORT=str(http_port),
        JARVISTRACE_HF_HUB=str(hub),
        JARVISTRACE_AUX_MODELS=str(aux),
        JARVISTRACE_RETRIEVAL_STACK="d2",
        JARVISTRACE_VERIFICATION_STRATEGY="hybrid_staged",
        JARVISTRACE_INTERNAL_WORKER_TOKEN=secrets.token_hex(24),
        JARVISTRACE_MEDIAMTX_TOKEN=secrets.token_hex(24),
    )

    override = target_out / "images.json"
    override.write_text(
        json.dumps({
            "services": {
                "backend": {"image": "jtd2-backend:latest"},
                "finalizations": {"image": "jtd2-backend:latest"},
                "legacy-indexer": {"image": "jtd2-backend:latest"},
                "vision-worker": {"image": "jtd2-vision-worker:latest"},
                "mediamtx": {"image": "jtgateb384-mediamtx:latest"},
            }
        }, indent=2),
        encoding="utf-8",
    )

    evidence: dict[str, Any] = {
        "mode": "docker_compose_e2e",
        "project": project,
        "clip": clip.name,
        "events": [],
    }

    def log_ev(name: str, **kw: Any) -> None:
        entry = {"event": name, "t": round(time.time(), 3), **kw}
        evidence["events"].append(entry)
        with (target_out / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        print(f"[D2 Docker] {name}: {kw}", flush=True)

    def compose(*args: str) -> str:
        res = subprocess.run(
            ["docker", "compose", "-p", project, "-f", "deploy/docker-compose.yml", "-f", str(override), *args],
            env=env, capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"compose {' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
        return res.stdout.strip()

    def sql(query: str) -> str:
        return compose("exec", "-T", "postgres", "psql", "-U", "gateb", "-d", "gateb", "-v", "ON_ERROR_STOP=1", "-Atc", query)

    url = f"http://127.0.0.1:{http_port}"
    try:
        # 1. Start core stack WITHOUT vision-worker (proves recording independence!)
        compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "240", "proxy", "mediamtx", "finalizations", "legacy-indexer", "backend")
        ver = sql("select version_num from alembic_version")
        _require(ver == "0013_d2_siglip768_assoc", f"Unexpected alembic version: {ver}")
        pgv = sql("select extversion from pg_extension where extname='vector'")
        _require(bool(pgv), "pgvector missing")
        log_ev("migrated", alembic_version=ver, pgvector=pgv)

        cam_key = "d2cam" + secrets.token_hex(3)
        inv_login = {"email": "d2inv@example.org", "password": secrets.token_hex(16) + "xA9!"}

        with httpx.Client(base_url=url, timeout=240.0, trust_env=False) as admin, \
             httpx.Client(base_url=url, timeout=240.0, trust_env=False) as client:
            admin.post(
                "/api/setup/admin",
                json={"display_name": "D2 Admin", "email": "d2admin@example.org", "password": secrets.token_hex(16) + "xA9!"},
            ).raise_for_status()
            admin.post("/api/cameras", json={"camera_id": cam_key, "name": "Gate D.2 Docker Cam", "mtx_path": cam_key}).raise_for_status()
            admin.post("/api/users", json={**inv_login, "display_name": "D2 Investigator", "role": "investigator", "cameras": [cam_key]}).raise_for_status()
            client.post("/api/login", json=inv_login).raise_for_status()

            # 2. Publish real RTSP clip to Linux MediaMTX while vision-worker is OFFLINE
            compose("cp", str(clip), "backend:/tmp/d2_clip.mp4")
            compose(
                "exec", "-T", "backend", "ffmpeg", "-v", "error", "-re", "-i", "/tmp/d2_clip.mp4",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-bf", "0", "-g", "16",
                "-f", "rtsp", "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:8554/{cam_key}",
            )
            log_ev("published_rtsp_vision_offline", camera=cam_key)

            def _job_status() -> str:
                st = sql("select status from fg_inference_jobs")
                _require(st in ("", "queued", "running", "ready"), f"Unexpected job state: {st}")
                return st

            _require(_until(_job_status, timeout=90.0) == "queued", "Job not queued while vision offline")
            job_id = sql("select job_id from fg_inference_jobs")
            log_ev("queued_vision_offline", job_id=job_id)

            # 3. Bring up GPU vision-worker running Gate D.2 stack
            def _start_vision() -> None:
                compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "240", "vision-worker")
                st = admin.get("/api/system/health").raise_for_status().json()
                _require(st.get("execution_mode") == "remote_vision_worker", f"Unexpected exec mode: {st}")
                _require(st.get("retrieval_stack") == "d2", f"Expected d2 stack: {st}")
                unauth = compose(
                    "exec", "-T", "backend", "python", "-c",
                    "import http.client as h; c=h.HTTPConnection('vision-worker',8780,timeout=10); "
                    "c.request('GET','/internal/health'); print(c.getresponse().status)",
                )
                _require(unauth == "401", f"Expected 401 on unauth RPC, got {unauth}")
                gpu_name = compose("exec", "-T", "vision-worker", "python3", "-c", "import torch; print(torch.cuda.get_device_name(0))")
                _require("4060" in gpu_name, f"Unexpected GPU: {gpu_name}")
                log_ev("vision_worker_ready", gpu=gpu_name, stack=st.get("retrieval_stack"))

            t_idx0 = time.monotonic()
            _start_vision()
            _until(lambda: _job_status() == "ready", timeout=480.0, interval=2.0)
            idx_wall_s = round(time.monotonic() - t_idx0, 2)

            counts: dict[str, int] = {}
            for tbl in ("fg_frames", "fg_observations"):
                tot, emb768 = map(int, sql(f"select count(*), count(embedding_768) from {tbl}").split("|"))
                _require(tot == emb768 > 0, f"{tbl} embedding_768 mismatch: {tot} vs {emb768}")
                counts[tbl] = tot
            log_ev("indexed_d2_pgvector_768", wall_s=idx_wall_s, **counts)

            rec, = client.get("/api/recordings").raise_for_status().json()["recordings"]
            vid = rec["video_id"]
            _require(rec["camera_id"] == cam_key and vid == sql("select video_id from fg_inference_jobs"), "recording scope mismatch")

            # 4. Authenticated searches: scope denial, OCR positive, spatial positive, negative absent, restart recovery
            endpoint = "/api/search/fine-grained"
            _require(client.post(endpoint, json={"query": "Find a laptop", "camera_id": "restricted"}).status_code == 403, "403 denial")

            searches: dict[str, Any] = {}
            for tag, qtext, expect_pos in [
                ("ocr_nasa_first", "Find a laptop with a NASA sticker", True),
                ("ocr_nasa_cached", "Find a laptop with a NASA sticker", True),
                ("spatial_bottle_laptop", "Find a bottle beside a laptop", True),
                ("temporal_bottle_moved", "Find when a bottle was moved", True),
                ("negative_umbrella", "Find an umbrella", False),
            ]:
                t0 = time.monotonic()
                body = {
                    "query": qtext,
                    "camera_id": cam_key,
                    "video_id": vid,
                    "use_reranker": True,
                    "verification_strategy": "hybrid_staged",
                    "bypass_cache": (tag != "ocr_nasa_cached"),
                }
                resp = client.post(endpoint, json=body)
                if resp.status_code != 200:
                    raise RuntimeError(f"{tag} HTTP {resp.status_code}: {resp.text[:400]}")
                r = resp.json()
                ms = round((time.monotonic() - t0) * 1000.0, 2)
                _require("crop_path" not in json.dumps(r), "private path leaked")
                if expect_pos:
                    _require(r["confirmed_count"] >= 1 and r["product_outcome"] == "confirmed_match", f"{tag} missed: {r}")
                else:
                    _require(r["confirmed_count"] == 0, f"negative false accept: {r}")
                searches[tag] = {
                    "wall_ms": ms,
                    "product_outcome": r["product_outcome"],
                    "confirmed_count": r["confirmed_count"],
                    "vlm_calls": r.get("vlm_calls"),
                    "vlm_cache_hits": r.get("vlm_cache_hits"),
                    "top_hit": r["confirmed_results"][0] if r["confirmed_results"] else None,
                }
                log_ev(f"search_{tag}", ms=ms, outcome=r["product_outcome"], confirmed=r["confirmed_count"], vlm=r.get("vlm_calls"))

            # 5. Stop vision-worker -> verify playback still 200 (recording/playback independence!) -> restart -> search again!
            compose("stop", "-t", "30", "vision-worker")
            exit_code = compose("ps", "-a", "--format", "{{.ExitCode}}", "vision-worker")
            _require(exit_code in ("0", "143"), f"Unexpected worker stop code: {exit_code}")
            _require(client.get(rec["playback_url"]).status_code == 200, "playback failed while vision-worker stopped")
            log_ev("playback_independent_with_worker_stopped", exit_code=exit_code, playback=200)

            _start_vision()
            t0 = time.monotonic()
            r_restart = client.post(
                endpoint,
                json={"query": "Find a laptop with a NASA sticker", "camera_id": cam_key, "video_id": vid, "use_reranker": True},
            ).raise_for_status().json()
            restart_ms = round((time.monotonic() - t0) * 1000.0, 2)
            _require(r_restart["confirmed_count"] >= 1, "post-restart search failed")
            searches["post_restart_ocr_nasa"] = {
                "wall_ms": restart_ms,
                "product_outcome": r_restart.get("product_outcome"),
                "confirmed_count": r_restart["confirmed_count"],
                "vlm_calls": r_restart.get("vlm_calls"),
                "vlm_cache_hits": r_restart.get("vlm_cache_hits"),
                "top_hit": r_restart["confirmed_results"][0],
            }
            st_post = admin.get("/api/system/health").raise_for_status().json()
            evidence["post_search_gpu_manager"] = st_post.get("gpu_manager")
            log_ev("post_restart_search", ms=restart_ms, confirmed=r_restart["confirmed_count"], vlm_calls=r_restart.get("vlm_calls"))
            evidence["searches"] = searches

            # 6. Verify original playback SHA-256 + FFprobe exact sequential PTS frame match
            video_bytes = client.get(rec["playback_url"]).raise_for_status().content
            pb_sha = hashlib.sha256(video_bytes).hexdigest()
            _require(pb_sha == sql("select source_sha256 from fg_inference_jobs"), "playback SHA mismatch")
            pb_file = target_out / "playback.mp4"
            pb_file.write_bytes(video_bytes)
            try:
                probe = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                    "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(pb_file),
                ], text=True))
                pts = [float(f["best_effort_timestamp_time"]) for f in probe["frames"]]
                hit_t = float(r_restart["confirmed_results"][0]["best_timestamp_s"])
                f_idx = next(i for i, t in enumerate(pts) if (t - pts[0]) >= hit_t - 1e-6)
                pts_err = round(abs((pts[f_idx] - pts[0]) - hit_t), 6)
                _require(pts_err <= 0.5, f"PTS error too high: {pts_err}")
                hit_png = target_out / "verified_docker_hit.png"
                subprocess.run(["ffmpeg", "-v", "error", "-ss", str(hit_t), "-i", str(pb_file), "-frames:v", "1", str(hit_png)], check=True)
                seq_png = subprocess.check_output([
                    "ffmpeg", "-v", "error", "-i", str(pb_file), "-vf", f"select=eq(n\\,{f_idx})",
                    "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-",
                ])
                _require(hit_png.read_bytes() == seq_png, "seek vs sequential frame mismatch")
                log_ev("playback_and_frame_parity_verified", sha256=pb_sha[:16], hit_t=hit_t, pts_err_s=pts_err)
            finally:
                pb_file.unlink(missing_ok=True)

            # 7. Mid-session camera permission revocation -> 403 on BOTH search and playback!
            _require(sql(f"delete from app_camera_access where camera_id='{cam_key}'") == "DELETE 1", "revocation delete")
            _require(client.post(endpoint, json={"query": "Find a laptop", "camera_id": cam_key}).status_code == 403, "revoked search")
            _require(client.get(rec["playback_url"]).status_code == 403, "revoked playback")
            log_ev("permission_revocation_verified", revoked_search=403, revoked_playback=403)

        evidence["status"] = "PASS"
    except Exception:
        try:
            (target_out / "vision_worker_failure.log").write_text(
                compose("logs", "--tail", "80", "vision-worker"), encoding="utf-8"
            )
        except Exception:
            pass
        raise
    finally:
        subprocess.run(
            ["docker", "compose", "-p", project, "-f", "deploy/docker-compose.yml", "-f", str(override), "down", "-v", "--remove-orphans"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    out_json = target_out / "evidence.json"
    out_json.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"[D2 Docker] COMPLETE: {out_json}", flush=True)
    return evidence


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    run_docker_compose_e2e(out_dir=Path(args.out_dir))
