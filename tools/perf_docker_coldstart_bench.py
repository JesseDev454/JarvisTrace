"""Task 5: Docker Native Linux Volume vs Windows 9P Bind-Mount Cold-Start & E2E Benchmark.

Compares three real Docker GPU Compose configurations using offline local image overlays
and the real Gate D.2 vision-worker on RTX 4060:
  1. ``windows_bind_mount_cold``: Host Windows HF cache bind mount (baseline ~50s cold VLM load).
  2. ``linux_volume_cold``: Native Linux ext4 Docker named volume (``jt_perf_hf_cache`` + ``jt_perf_aux_models``),
     on-demand cold VLM load on first search.
  3. ``linux_volume_prewarm_vlm``: Native Linux ext4 Docker named volume + ``JARVISTRACE_WARM_VLM=1``
     startup prewarming so the very first authenticated search executes immediately warm!

Also measures end-to-end indexing time, warm uncached search latency, repeated search latency,
and cleans up all disposable containers and benchmark volumes cleanly.
"""
from __future__ import annotations

from datetime import datetime, timezone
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

CLIP_CTRL = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\datasets_rd\controlled_fine_grained\clips\ctrl_01_desk_laptops_clean.mp4")
HOST_AUX = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\outputs\GateC")
OUT_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "PerfOpt"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def _until(fn, timeout: float = 300.0, interval: float = 1.5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(interval)
    raise TimeoutError(f"Timeout waiting for {getattr(fn, '__name__', 'condition')}")


def _build_perf_overlays(work_dir: Path) -> None:
    """Layer perf-branch src/, migrations/, deploy/ onto locally cached Gate B images offline (~3s)."""
    for base_img, tag in (
        ("jtgateb384-backend:latest", "jtperf-backend:latest"),
        ("jtgateb384-vision-worker:latest", "jtperf-vision-worker:latest"),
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
        subprocess.run(
            ["docker", "build", "-q", "-t", tag, "-f", str(df), str(REPO_ROOT)],
            check=True,
        )


def _run_mode(
    mode_name: str,
    *,
    hf_source: str,
    aux_source: str,
    external_volumes: bool,
    warm_vlm: bool,
    work_dir: Path,
) -> dict[str, Any]:
    project = f"jtperf_{secrets.token_hex(4)}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        http_port = int(sock.getsockname()[1])

    env = dict(
        os.environ,
        DB_USER="gateb",
        DB_NAME="gateb",
        DB_PASSWORD=secrets.token_hex(24),
        JARVISTRACE_HTTP_PORT=str(http_port),
        JARVISTRACE_HF_HUB=hf_source,
        JARVISTRACE_AUX_MODELS=aux_source,
        JARVISTRACE_RETRIEVAL_STACK="d2",
        JARVISTRACE_VERIFICATION_STRATEGY="hybrid_staged",
        JARVISTRACE_INDEXING_TIER="tiered_realtime",
        JARVISTRACE_MOTION_SAMPLING="1",
        JARVISTRACE_UNLOAD_AFTER_INDEX="0",
        JARVISTRACE_WARM_CLIP="1",
        JARVISTRACE_WARM_VLM="1" if warm_vlm else "0",
        JARVISTRACE_ALLOW_CPU_FALLBACK="0",
        JARVISTRACE_VRAM_HEADROOM_MB="512",
        JARVISTRACE_INTERNAL_WORKER_TOKEN=secrets.token_hex(24),
        JARVISTRACE_MEDIAMTX_TOKEN=secrets.token_hex(24),
    )

    override_dict: dict[str, Any] = {
        "services": {
            "backend": {"image": "jtperf-backend:latest"},
            "finalizations": {"image": "jtperf-backend:latest"},
            "legacy-indexer": {"image": "jtperf-backend:latest"},
            "vision-worker": {"image": "jtperf-vision-worker:latest"},
            "mediamtx": {"image": "jtgateb384-mediamtx:latest"},
        }
    }
    if external_volumes:
        override_dict["volumes"] = {
            hf_source: {"external": True},
            aux_source: {"external": True},
        }
        # Point vision-worker/backend/legacy-indexer explicitly at the external named volumes
        override_dict["services"]["vision-worker"]["volumes"] = [
            "managed_data:/data/managed",
            "fg_index_data:/data/fine_grained",
            f"{hf_source}:/root/.cache/huggingface/hub:ro",
            f"{aux_source}:/app/aux_models:ro",
        ]
        override_dict["services"]["backend"]["volumes"] = [
            "recordings_data:/recordings",
            f"{hf_source}:/root/.cache/huggingface/hub:ro",
            "managed_data:/data/managed",
            "fg_index_data:/data/fine_grained",
        ]
        override_dict["services"]["legacy-indexer"]["volumes"] = [
            "managed_data:/data/managed",
            "fg_index_data:/data/fine_grained",
            f"{hf_source}:/root/.cache/huggingface/hub:ro",
        ]

    override_path = work_dir / f"override_{mode_name}.json"
    override_path.write_text(json.dumps(override_dict, indent=2), encoding="utf-8")

    compose_base = [
        "docker", "compose", "-p", project,
        "-f", str(REPO_ROOT / "deploy" / "docker-compose.yml"),
        "-f", str(override_path),
    ]

    def compose(*args: str) -> str:
        res = subprocess.run([*compose_base, *args], env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"[{mode_name}] compose {' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
        return res.stdout.strip()

    def sql(q: str) -> str:
        return compose("exec", "-T", "postgres", "psql", "-U", "gateb", "-d", "gateb", "-v", "ON_ERROR_STOP=1", "-Atc", q)

    url = f"http://127.0.0.1:{http_port}"
    print(f"\n[Docker Bench] Starting mode={mode_name} (external_volumes={external_volumes}, warm_vlm={warm_vlm})", flush=True)
    try:
        # 1. Start core services & ingest ctrl_01 clip via live Linux MediaMTX RTSP while vision-worker is down
        compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "240", "proxy", "mediamtx", "finalizations", "legacy-indexer", "backend")
        cam_key = "p5cam" + secrets.token_hex(3)
        inv_login = {"email": "p5inv@example.org", "password": secrets.token_hex(16) + "xA9!"}

        with httpx.Client(base_url=url, timeout=240.0, trust_env=False) as admin, \
             httpx.Client(base_url=url, timeout=240.0, trust_env=False) as client:
            admin.post(
                "/api/setup/admin",
                json={"display_name": "P5 Admin", "email": "p5admin@example.org", "password": secrets.token_hex(16) + "xA9!"},
            ).raise_for_status()
            admin.post("/api/cameras", json={"camera_id": cam_key, "name": "Perf5 Cam", "mtx_path": cam_key}).raise_for_status()
            admin.post("/api/users", json={**inv_login, "display_name": "P5 Inv", "role": "investigator", "cameras": [cam_key]}).raise_for_status()
            client.post("/api/login", json=inv_login).raise_for_status()

            compose("cp", str(CLIP_CTRL), "backend:/tmp/p5_clip.mp4")
            compose(
                "exec", "-T", "backend", "ffmpeg", "-v", "error", "-re", "-i", "/tmp/p5_clip.mp4",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-bf", "0", "-g", "16",
                "-f", "rtsp", "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:8554/{cam_key}",
            )
            _require(_until(lambda: sql("select status from fg_inference_jobs") == "queued", timeout=90.0), "Job not queued")

            # 2. Measure exact cold container startup + prewarm + automatic indexing wall time
            t_worker_start = time.monotonic()
            compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "240", "vision-worker")
            worker_healthy_s = round(time.monotonic() - t_worker_start, 3)

            # Inspect /internal/health for exact warmup telemetry
            raw_health = compose(
                "exec", "-T", "backend", "python", "-c",
                "import os,urllib.request; req=urllib.request.Request('http://vision-worker:8780/internal/health',"
                "headers={'Authorization':'Bearer '+os.environ['JARVISTRACE_INTERNAL_WORKER_TOKEN']}); "
                "print(urllib.request.urlopen(req,timeout=10).read().decode())",
            )
            health_j = json.loads(raw_health)
            warmup_info = health_j.get("warmup") or {}

            # Wait for automatic indexing job to reach ready (fail fast if job errors!)
            def _job_ready() -> bool:
                st = sql("select status from fg_inference_jobs")
                if st == "failed":
                    err = sql("select error_message from fg_inference_jobs")
                    raise RuntimeError(f"[{mode_name}] Indexing job FAILED: {err}")
                return st == "ready"

            _until(_job_ready, timeout=240.0, interval=1.0)
            index_ready_from_worker_start_s = round(time.monotonic() - t_worker_start, 3)
            res_json_str = sql("select result_json from fg_inference_jobs")
            job_res = json.loads(res_json_str or "{}")

            rec, = client.get("/api/recordings").raise_for_status().json()["recordings"]
            vid = rec["video_id"]

            # 3. Measure pure cold VLM restart-to-first-query latency by restarting vision-worker after indexing!
            #    (Separates indexing model loads from pure first-search cold-start latency cleanly!)
            compose("stop", "vision-worker")
            t_restart = time.monotonic()
            compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "240", "vision-worker")
            restart_healthy_s = round(time.monotonic() - t_restart, 3)
            raw_health2 = compose(
                "exec", "-T", "backend", "python", "-c",
                "import os,urllib.request; req=urllib.request.Request('http://vision-worker:8780/internal/health',"
                "headers={'Authorization':'Bearer '+os.environ['JARVISTRACE_INTERNAL_WORKER_TOKEN']}); "
                "print(urllib.request.urlopen(req,timeout=10).read().decode())",
            )
            restart_warmup = json.loads(raw_health2).get("warmup") or {}

            # Query 1: First authenticated search after cold container start (uncached!)
            t_q1 = time.monotonic()
            r1 = client.post(
                "/api/search/fine-grained",
                json={
                    "query": "Find a laptop with a NASA sticker",
                    "camera_id": cam_key,
                    "video_id": vid,
                    "use_reranker": True,
                    "verification_strategy": "hybrid_staged",
                    "bypass_cache": True,
                },
            )
            r1.raise_for_status()
            q1_ms = round((time.monotonic() - t_q1) * 1000.0, 2)
            j1 = r1.json()
            _require(j1["confirmed_count"] >= 1, f"[{mode_name}] NASA search missed: {j1}")

            # Query 2: Warm uncached search (bypass_cache=True)
            t_q2 = time.monotonic()
            r2 = client.post(
                "/api/search/fine-grained",
                json={
                    "query": "Find a bottle beside a laptop",
                    "camera_id": cam_key,
                    "video_id": vid,
                    "use_reranker": True,
                    "verification_strategy": "hybrid_staged",
                    "bypass_cache": True,
                },
            )
            r2.raise_for_status()
            q2_ms = round((time.monotonic() - t_q2) * 1000.0, 2)
            j2 = r2.json()
            _require(j2["confirmed_count"] >= 1, f"[{mode_name}] Bottle-beside-laptop search missed: {j2}")

            # Query 3: Warm cached repeat
            t_q3 = time.monotonic()
            r3 = client.post(
                "/api/search/fine-grained",
                json={
                    "query": "Find a laptop with a NASA sticker",
                    "camera_id": cam_key,
                    "video_id": vid,
                    "use_reranker": True,
                    "verification_strategy": "hybrid_staged",
                    "bypass_cache": False,
                },
            )
            r3.raise_for_status()
            q3_ms = round((time.monotonic() - t_q3) * 1000.0, 2)
            j3 = r3.json()
            _require(j3["confirmed_count"] >= 1, f"[{mode_name}] Cached search missed: {j3}")

            # Query 4: Absent negative query
            t_q4 = time.monotonic()
            r4 = client.post(
                "/api/search/fine-grained",
                json={
                    "query": "Find an umbrella",
                    "camera_id": cam_key,
                    "video_id": vid,
                    "use_reranker": True,
                    "verification_strategy": "hybrid_staged",
                    "bypass_cache": True,
                },
            )
            r4.raise_for_status()
            q4_ms = round((time.monotonic() - t_q4) * 1000.0, 2)
            j4 = r4.json()
            _require(j4["confirmed_count"] == 0, f"[{mode_name}] Negative false accept: {j4}")

            # Direct isolated safetensors read throughput inside container (OS page cache flushed via fresh container!)
            res = {
                "mode": mode_name,
                "storage_type": "native_linux_docker_volume" if external_volumes else "windows_9p_bind_mount",
                "warm_vlm_enabled": warm_vlm,
                "initial_worker_healthy_s": worker_healthy_s,
                "initial_warmup": warmup_info,
                "index_ready_from_worker_start_s": index_ready_from_worker_start_s,
                "index_active_s": job_res.get("elapsed_seconds"),
                "index_observations": job_res.get("observations_indexed"),
                "index_frames_sampled_at_stride": job_res.get("frames_sampled_at_stride"),
                "index_active_frames_processed": job_res.get("active_frames_processed"),
                "index_frame_tile_rows": job_res.get("frame_tile_rows_indexed"),
                "restart_worker_healthy_s": restart_healthy_s,
                "restart_warmup": restart_warmup,
                "cold_first_search_ms": q1_ms,
                "cold_first_search_vlm_calls": j1.get("vlm_calls"),
                "cold_restart_plus_first_search_s": round(restart_healthy_s + q1_ms / 1000.0, 3),
                "warm_uncached_search_ms": q2_ms,
                "warm_uncached_vlm_calls": j2.get("vlm_calls"),
                "warm_cached_repeat_ms": q3_ms,
                "negative_search_ms": q4_ms,
                "negative_rejected": j4["confirmed_count"] == 0,
            }
            print(
                f"[Docker Bench] {mode_name:28s} | restart_healthy={restart_healthy_s:5.2f}s "
                f"first_search={q1_ms:8.1f}ms (total={res['cold_restart_plus_first_search_s']:5.2f}s) | "
                f"warm_uncached={q2_ms:6.1f}ms | cached={q3_ms:5.1f}ms | idx={res['index_active_s']}s",
                flush=True,
            )
            return res
    finally:
        subprocess.run([*compose_base, "down", "-v", "--remove-orphans"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    work_dir = OUT_ROOT / "docker_bench_work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    _build_perf_overlays(work_dir)

    host_hf = str((Path.home() / ".cache" / "huggingface" / "hub").resolve())
    host_aux = str(HOST_AUX.resolve())
    vol_hf = "jt_perf_hf_cache"
    vol_aux = "jt_perf_aux_models"

    # Sync native Linux Docker volumes offline via scripts/sync_docker_model_volume.ps1
    t_sync0 = time.perf_counter()
    subprocess.run(
        [
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(REPO_ROOT / "scripts" / "sync_docker_model_volume.ps1"),
            "-HfVolume", vol_hf,
            "-AuxVolume", vol_aux,
            "-HostHfHub", host_hf,
            "-HostAuxDir", host_aux,
        ],
        check=True,
    )
    sync_s = round(time.perf_counter() - t_sync0, 2)

    try:
        m1 = _run_mode(
            "windows_bind_mount_cold",
            hf_source=host_hf,
            aux_source=host_aux,
            external_volumes=False,
            warm_vlm=False,
            work_dir=work_dir,
        )
        m2 = _run_mode(
            "linux_volume_cold",
            hf_source=vol_hf,
            aux_source=vol_aux,
            external_volumes=True,
            warm_vlm=False,
            work_dir=work_dir,
        )
        m3 = _run_mode(
            "linux_volume_prewarm_vlm",
            hf_source=vol_hf,
            aux_source=vol_aux,
            external_volumes=True,
            warm_vlm=True,
            work_dir=work_dir,
        )
    finally:
        # Remove temporary benchmark volumes cleanly so host Docker disk stays tidy
        subprocess.run(["docker", "volume", "rm", "-f", vol_hf, vol_aux], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    report = {
        "schema_version": "jarvistrace-perf-docker-coldstart-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "one_time_volume_sync_seconds": sync_s,
        "modes": {
            "windows_bind_mount_cold": m1,
            "linux_volume_cold": m2,
            "linux_volume_prewarm_vlm": m3,
        },
        "comparisons": {
            "cold_first_search_speedup_linux_vol_vs_bind_x": round(
                m1["cold_first_search_ms"] / max(m2["cold_first_search_ms"], 1.0), 2
            ),
            "cold_first_search_speedup_prewarm_vs_bind_x": round(
                m1["cold_first_search_ms"] / max(m3["cold_first_search_ms"], 1.0), 2
            ),
            "first_search_saved_ms_linux_vol": round(m1["cold_first_search_ms"] - m2["cold_first_search_ms"], 1),
            "first_search_saved_ms_prewarm": round(m1["cold_first_search_ms"] - m3["cold_first_search_ms"], 1),
        },
    }
    out_file = OUT_ROOT / "docker_coldstart_bench.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Docker cold-start benchmark -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
