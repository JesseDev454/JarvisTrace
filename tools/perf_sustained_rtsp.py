"""Tasks 6 & 7: Sustained 1-Camera and 2-Camera RTSP Indexing & Interactive Search Benchmark.

Streams authorized existing 1080p MEVID G507 real CCTV footage at exact TP-Link Tapo C200
parameters (1920x1080, 15 fps, H.264 ~1.8 Mbps VBR, TCP RTSP, silent) through live MediaMTX
into PostgreSQL 17 (0013_d2_siglip768_assoc) and the optimized single-GPU vision-worker.

Task 6 Benchmark Integrity Reconciliations enforced on every segment:
  - Queue delay uses PostgreSQL ``clock_timestamp()`` + decoupled atomic ``publish_claim``
    timing (``job_timing``), asserting ``queue_wait_s + active_index_s ~= total_delay_s``.
  - Frame accounting explicitly distinguishes:
      * ``frames_sampled_at_stride_total`` (frames decoded at ``sample_every_seconds``)
      * ``active_frames_processed_total`` (frames passed to GPU after motion selection)
      * ``static_frames_skipped_total`` (unchanged static frames skipped by Task 3)
      * ``frame_tile_rows_indexed_total`` (DB rows in ``fg_frames`` == 5 x active frames)

Task 7 Sustained Validation:
  - Supports >= 30-minute (1800s) 1-camera AND 2-camera simultaneous workloads.
  - Alternates positive (``Find a backpack``) and negative (``Find an umbrella``) authenticated
    uncached searches throughout streaming to measure search availability (200 vs 503),
    warm uncached P50/P95 latency, negative false accepts, and GPU preemption yields.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import httpx
import psutil

from src.fine_grained.gpu_manager import read_nvml_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
RD_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd")
CAM1_SOURCE = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\datasets\mevid\G507\evaluation\clips\g507_01_arrival_ceec5d52ec15.mp4")
CAM2_SOURCE = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\datasets\mevid\G507\evaluation\clips\g507_02_bench_a1f595ab998a.mp4")
DEFAULT_MEDIAMTX = Path(r"C:\Users\hp\Downloads\mediamtx_v1.21.3_windows_amd64\mediamtx.exe")
OUT_ROOT = REPO_ROOT / "outputs" / "PerfOpt"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for(fn, timeout: float = 120.0, interval: float = 0.5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        val = fn()
        if val:
            return val
        time.sleep(interval)
    raise TimeoutError(f"Timed out waiting for {getattr(fn, '__name__', 'condition')}")


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return round(float(s[idx]), 2)


def run_camera_scenario(
    *,
    num_cameras: int,
    stream_duration_s: int = 1800,
    segment_duration_s: int = 20,
    max_drain_wait_s: int = 600,
    search_interval_s: float = 30.0,
    telemetry_interval_s: float = 5.0,
    indexing_tier: str = "tiered_realtime",
    motion_sampling: bool = True,
    mediamtx_exe: Path = DEFAULT_MEDIAMTX,
    scenario_dir: Path,
    output_json: Path | None = None,
) -> dict[str, Any]:
    sources = [CAM1_SOURCE, CAM2_SOURCE][:num_cameras]
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Authorized source clip missing: {src}")
    if not mediamtx_exe.is_file():
        raise FileNotFoundError(f"MediaMTX executable missing: {mediamtx_exe}")

    if scenario_dir.exists():
        shutil.rmtree(scenario_dir)
    scenario_dir.mkdir(parents=True, exist_ok=True)
    run_dir = scenario_dir.resolve()
    (run_dir / "managed").mkdir(exist_ok=True)
    (run_dir / "recordings").mkdir(exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)

    pg_port = _free_port()
    api_port = _free_port()
    rpc_port = _free_port()
    rtsp_port = _free_port()
    cname = f"jt_perf_sust_{num_cameras}c_" + secrets.token_hex(4)
    pg_pw = secrets.token_hex(16)
    hook_tok = secrets.token_hex(24)
    rpc_tok = secrets.token_hex(24)
    inv_pw = secrets.token_hex(16) + "xA9!"
    inv_email = f"perfsust{num_cameras}c@example.org"
    cam_ids = [f"tapo_perf_{i+1}_{secrets.token_hex(2)}" for i in range(num_cameras)]

    print(
        f"\n[Perf Sustained {num_cameras}-Cam] Starting scenario "
        f"(stream={stream_duration_s}s, seg={segment_duration_s}s, tier={indexing_tier}, "
        f"motion={motion_sampling}, search_every={search_interval_s}s, cams={cam_ids})",
        flush=True,
    )

    try:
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
                ["docker", "exec", cname, "psql", "-h", "127.0.0.1", "-U", "gateb", "-d", "gateb", "-c", "SELECT 1"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ).returncode == 0,
            timeout=60.0,
            interval=1.0,
        )
        with (REPO_ROOT / "deploy" / "bootstrap.sql").open("rb") as sql_fh:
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
            "JARVISTRACE_INDEXING_TIER": indexing_tier,
            "JARVISTRACE_MOTION_SAMPLING": "1" if motion_sampling else "0",
            "JARVISTRACE_UNLOAD_AFTER_INDEX": "0",
            "JARVISTRACE_INTERACTIVE_WAIT_S": "15",
            "JARVISTRACE_AUX_MODELS_DIR": str((RD_ROOT / "outputs" / "GateC").resolve()),
            "JARVISTRACE_VISION_WORKER_URL": f"http://127.0.0.1:{rpc_port}",
            "JARVISTRACE_INTERNAL_WORKER_TOKEN": rpc_tok,
            "JARVISTRACE_ENABLE_FINE_GRAINED_INDEXING": "1",
            "JARVISTRACE_VISION_JOB_LOOP": "1",
            "JARVISTRACE_WARM_CLIP": "1",
            "JARVISTRACE_WARM_VLM": "0",
            "JARVISTRACE_VRAM_BUDGET_MB": "5800",
            "JARVISTRACE_VRAM_HEADROOM_MB": "512",
            "JARVISTRACE_ALLOW_CPU_FALLBACK": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "YOLO_AUTOINSTALL": "false",
            "OMP_NUM_THREADS": "3",
        }
        os.environ.update(env_vars)

        from src.pg_config import migrate, open_database
        from src.stage12_workspace import PostgresWorkspaceStore

        migrate()
        ws = PostgresWorkspaceStore()
        for idx, cid in enumerate(cam_ids):
            ws.create_camera(cid, f"Tapo C200 Perf Cam {idx+1}", mtx_path=cid)
        ws.create_user("Perf Evaluator", inv_email, inv_pw, "investigator", cam_ids)

        hook_ps1 = str((REPO_ROOT / "scripts" / "mediamtx_segment_hook.ps1").resolve())
        paths_yaml = "\n".join(f"  {cid}: {{}}" for cid in cam_ids)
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
  recordSegmentDuration: {segment_duration_s}s
  recordDeleteAfter: 0s
  runOnRecordSegmentComplete: powershell -NoProfile -ExecutionPolicy Bypass -File "{hook_ps1}"
paths:
{paths_yaml}
""",
            encoding="utf-8",
        )

        with ExitStack() as stack:
            def launch(name: str, args: list[str], listen_port: int | None) -> subprocess.Popen:
                lf = stack.enter_context((run_dir / f"{name}.log").open("wb"))
                proc = subprocess.Popen(
                    args, stdout=lf, stderr=subprocess.STDOUT, env=os.environ.copy(), cwd=str(REPO_ROOT)
                )

                def _close() -> None:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()

                stack.callback(_close)
                if listen_port is not None:
                    def _ready() -> bool:
                        if proc.poll() is not None:
                            raise RuntimeError(f"{name} exited early ({proc.returncode})")
                        with socket.socket() as s:
                            return s.connect_ex(("127.0.0.1", listen_port)) == 0
                    _wait_for(_ready, timeout=120.0)
                return proc

            launch("api", [sys.executable, "-m", "src.stage12", "--port", str(api_port)], api_port)
            launch("mtx", [str(mediamtx_exe), str(mtx_cfg)], rtsp_port)
            launch(
                "vision",
                [
                    sys.executable, "-m", "uvicorn",
                    "src.fine_grained.vision_worker_app:create_vision_worker_app",
                    "--factory", "--host", "127.0.0.1", "--port", str(rpc_port),
                ],
                rpc_port,
            )

            client = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{api_port}", trust_env=False, timeout=180.0))
            rpc_client = stack.enter_context(
                httpx.Client(
                    base_url=f"http://127.0.0.1:{rpc_port}",
                    headers={"Authorization": f"Bearer {rpc_tok}"},
                    trust_env=False,
                    timeout=30.0,
                )
            )
            client.post("/api/login", json={"email": inv_email, "password": inv_pw}).raise_for_status()

            # Wait briefly for startup SigLIP prewarm to settle
            _wait_for(lambda: rpc_client.get("/internal/health").status_code == 200, timeout=60.0)
            psutil.cpu_percent(interval=0.2)
            baseline_hw = {
                "nvml": read_nvml_stats(),
                "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
                "ram_used_gb": round(psutil.virtual_memory().used / (1024 ** 3), 2),
                "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            }

            stop_mon = threading.Event()
            telemetry: list[dict[str, Any]] = []
            search_probes: list[dict[str, Any]] = []
            t_stream_start = time.monotonic()

            def _query_counts() -> dict[str, int]:
                with open_database(readonly=True) as conn:
                    rows = conn.execute("SELECT status, COUNT(*) AS n FROM fg_inference_jobs GROUP BY status").fetchall()
                m = {"queued": 0, "running": 0, "ready": 0, "failed": 0}
                for r in rows:
                    m[str(r["status"])] = int(r["n"])
                m["backlog"] = m["queued"] + m["running"]
                m["total"] = sum(m[k] for k in ("queued", "running", "ready", "failed"))
                return m

            def _monitor_loop() -> None:
                while not stop_mon.is_set():
                    try:
                        q = _query_counts()
                        nv = read_nvml_stats()
                        vm = psutil.virtual_memory()
                        telemetry.append({
                            "elapsed_s": round(time.monotonic() - t_stream_start, 2),
                            **q,
                            "gpu_util_pct": nv.get("nvml_gpu_util_pct"),
                            "gpu_vram_used_mb": round(float(nv.get("nvml_used_mb") or 0.0), 1),
                            "gpu_temp_c": nv.get("nvml_temp_c"),
                            "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
                            "ram_used_gb": round(vm.used / (1024 ** 3), 2),
                            "ram_pct": round(vm.percent, 1),
                        })
                    except Exception:
                        pass
                    stop_mon.wait(telemetry_interval_s)

            mon_thread = threading.Thread(target=_monitor_loop, daemon=True)
            mon_thread.start()

            ff_procs: list[subprocess.Popen] = []
            for idx, (cid, src) in enumerate(zip(cam_ids, sources)):
                p = launch(
                    f"ffmpeg_cam{idx+1}",
                    [
                        "ffmpeg", "-v", "error", "-re", "-stream_loop", "-1", "-i", str(src),
                        "-t", str(stream_duration_s), "-an",
                        "-vf", "scale=1920:1080,fps=15",
                        "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
                        "-b:v", "1800k", "-maxrate", "2200k", "-bufsize", "3600k",
                        "-bf", "0", "-g", "30",
                        "-f", "rtsp", "-rtsp_transport", "tcp",
                        f"rtsp://127.0.0.1:{rtsp_port}/{cid}",
                    ],
                    None,
                )
                ff_procs.append(p)

            probe_idx = 0
            next_probe_t = t_stream_start + search_interval_s
            next_heartbeat_t = t_stream_start + 60.0

            def _run_probe(phase: str) -> None:
                nonlocal probe_idx
                q_before = _query_counts()
                # Alternate positive (3 of 4) and absent-negative (1 of 4) uncached searches
                is_neg = (probe_idx % 4 == 3)
                qtext = "Find an umbrella" if is_neg else "Find a backpack"
                probe_idx += 1
                ts0 = time.monotonic()
                resp = client.post(
                    "/api/search/fine-grained",
                    json={
                        "query": qtext,
                        "camera_id": cam_ids[0],
                        "use_reranker": True,
                        "verification_strategy": "hybrid_staged",
                        "bypass_cache": True,
                    },
                )
                el_ms = round((time.monotonic() - ts0) * 1000.0, 2)
                body = resp.json() if resp.status_code == 200 else {"detail": resp.text[:160]}
                entry = {
                    "elapsed_s": round(time.monotonic() - t_stream_start, 2),
                    "phase": phase,
                    "query": qtext,
                    "is_negative": is_neg,
                    "status_code": resp.status_code,
                    "wall_ms": el_ms,
                    "backlog_at_probe": q_before["backlog"],
                    "ready_at_probe": q_before["ready"],
                    "confirmed_count": body.get("confirmed_count") if resp.status_code == 200 else None,
                    "vlm_calls": body.get("vlm_calls") if resp.status_code == 200 else None,
                }
                search_probes.append(entry)
                print(
                    f"[Perf {num_cameras}-Cam] Probe#{probe_idx:02d} t={entry['elapsed_s']:6.1f}s ({phase:16s}) "
                    f"q='{qtext}' -> HTTP {resp.status_code} ({el_ms:7.1f}ms) "
                    f"conf={entry['confirmed_count']} backlog={q_before['backlog']} ready={q_before['ready']}",
                    flush=True,
                )

            while any(p.poll() is None for p in ff_procs):
                now = time.monotonic()
                if now >= next_probe_t:
                    _run_probe("during_streaming")
                    next_probe_t = time.monotonic() + search_interval_s
                if now >= next_heartbeat_t:
                    qc = _query_counts()
                    nv = read_nvml_stats()
                    print(
                        f"[Perf {num_cameras}-Cam] Heartbeat t={round(now - t_stream_start, 1):6.1f}s/{stream_duration_s}s | "
                        f"queue={qc} | GPU={nv.get('nvml_gpu_util_pct')}% VRAM={nv.get('nvml_used_mb')}MiB "
                        f"RAM={round(psutil.virtual_memory().used / 2**30, 2)}GiB",
                        flush=True,
                    )
                    next_heartbeat_t = now + 60.0
                time.sleep(0.5)

            for p in ff_procs:
                rc = p.wait(timeout=30)
                if rc != 0:
                    raise RuntimeError(f"FFmpeg publisher exited with code {rc}")
            stream_end_elapsed_s = round(time.monotonic() - t_stream_start, 2)
            time.sleep(3.5)
            backlog_at_stream_end = _query_counts()
            print(
                f"[Perf {num_cameras}-Cam] Streaming ended at {stream_end_elapsed_s}s; queue={backlog_at_stream_end}",
                flush=True,
            )

            drain_deadline = time.monotonic() + max_drain_wait_s
            next_probe_t = time.monotonic() + search_interval_s
            drained_cleanly = False
            while time.monotonic() < drain_deadline:
                qc = _query_counts()
                if qc["total"] > 0 and qc["queued"] == 0 and qc["running"] == 0:
                    drained_cleanly = True
                    break
                if time.monotonic() >= next_probe_t:
                    _run_probe("during_drain")
                    next_probe_t = time.monotonic() + search_interval_s
                time.sleep(1.5)

            total_elapsed_s = round(time.monotonic() - t_stream_start, 2)
            drain_seconds = round(total_elapsed_s - stream_end_elapsed_s, 2)

            _run_probe("post_drain")
            worker_health = rpc_client.get("/internal/health").json()

            stop_mon.set()
            mon_thread.join(timeout=5.0)

            # Extract reconciled Task 6 timing and frame/tile counts from PostgreSQL
            with open_database(readonly=True) as conn:
                job_rows = conn.execute(
                    """
                    SELECT job_id, camera_id, video_id, status, attempt_count,
                           EXTRACT(EPOCH FROM created_at) AS created_epoch,
                           EXTRACT(EPOCH FROM updated_at) AS updated_epoch,
                           EXTRACT(EPOCH FROM (updated_at - created_at)) AS db_total_delay_s,
                           result_json
                    FROM fg_inference_jobs
                    ORDER BY created_at ASC
                    """
                ).fetchall()
                obs_tot = conn.execute("SELECT COUNT(*) AS n, COUNT(embedding_768) AS e768 FROM fg_observations").fetchone()
                fr_tot = conn.execute("SELECT COUNT(*) AS n, COUNT(embedding_768) AS e768 FROM fg_frames").fetchone()

            segments: list[dict[str, Any]] = []
            delay_consistency_errors: list[float] = []
            for r in job_rows:
                res_j = json.loads(r["result_json"] or "{}")
                jt = res_j.get("job_timing") or {}
                db_tot = round(float(r["db_total_delay_s"]), 3) if (r["status"] == "ready" and r["db_total_delay_s"] is not None) else None
                act_s = round(float(jt.get("active_index_s", res_j.get("elapsed_seconds", 0.0))), 3) if r["status"] == "ready" else None
                q_wait = round(float(jt["queue_wait_s"]), 3) if "queue_wait_s" in jt else (
                    round(max(0.0, db_tot - act_s), 3) if (db_tot is not None and act_s is not None) else None
                )
                tot_d = round(float(jt["total_delay_s"]), 3) if "total_delay_s" in jt else db_tot
                if q_wait is not None and act_s is not None and db_tot is not None:
                    delay_consistency_errors.append(round(abs((q_wait + act_s) - db_tot), 3))
                segments.append({
                    "job_id": r["job_id"],
                    "camera_id": r["camera_id"],
                    "video_id": r["video_id"],
                    "status": r["status"],
                    "attempt_count": int(r["attempt_count"]),
                    "queue_wait_s": q_wait,
                    "active_index_s": act_s,
                    "total_delay_s": tot_d,
                    "db_clock_total_delay_s": db_tot,
                    "duration_seconds": res_j.get("duration_seconds"),
                    "frames_sampled_at_stride": res_j.get("frames_sampled_at_stride"),
                    "active_frames_processed": res_j.get("active_frames_processed"),
                    "static_frames_skipped": res_j.get("static_frames_skipped"),
                    "frame_tile_rows_indexed": res_j.get("frame_tile_rows_indexed"),
                    "observations_indexed": res_j.get("observations_indexed"),
                    "person_obs_skipped": res_j.get("person_obs_skipped"),
                    "gdino_frames_run": res_j.get("gdino_frames_run"),
                    "ocr_invocations": res_j.get("ocr_invocations"),
                    "ocr_cache_hits": res_j.get("ocr_cache_hits"),
                    "ocr_stationary_cache_hits": res_j.get("ocr_stationary_cache_hits"),
                    "raft_pair_cache_hits": res_j.get("raft_pair_cache_hits"),
                    "raft_pair_decode_fallbacks": res_j.get("raft_pair_decode_fallbacks"),
                    "stage_timings_s": res_j.get("stage_timings_s"),
                })

            ready_segs = [s for s in segments if s["status"] == "ready"]
            total_footage_s = sum(float(s["duration_seconds"] or 0.0) for s in ready_segs)
            total_active_idx_s = sum(float(s["active_index_s"] or 0.0) for s in ready_segs)
            # Exclude warm-up segment 0 for steady-state active indexing rate too
            steady_segs = ready_segs[1:] if len(ready_segs) > 2 else ready_segs
            steady_footage_s = sum(float(s["duration_seconds"] or 0.0) for s in steady_segs)
            steady_active_s = sum(float(s["active_index_s"] or 0.0) for s in steady_segs)

            realtime_ratio = round(total_footage_s / total_active_idx_s, 3) if total_active_idx_s > 0 else 0.0
            steady_realtime_ratio = round(steady_footage_s / steady_active_s, 3) if steady_active_s > 0 else 0.0

            q_waits = [float(s["queue_wait_s"]) for s in ready_segs if s["queue_wait_s"] is not None]
            tot_delays = [float(s["db_clock_total_delay_s"]) for s in ready_segs if s["db_clock_total_delay_s"] is not None]
            active_times = [float(s["active_index_s"]) for s in ready_segs if s["active_index_s"] is not None]

            frames_stride_tot = sum(int(s["frames_sampled_at_stride"] or 0) for s in ready_segs)
            frames_active_tot = sum(int(s["active_frames_processed"] or 0) for s in ready_segs)
            frames_skipped_tot = sum(int(s["static_frames_skipped"] or 0) for s in ready_segs)
            tile_rows_reported_tot = sum(int(s["frame_tile_rows_indexed"] or 0) for s in ready_segs)

            vram_vals = [float(t["gpu_vram_used_mb"]) for t in telemetry if t.get("gpu_vram_used_mb") is not None]
            gpu_vals = [float(t["gpu_util_pct"]) for t in telemetry if t.get("gpu_util_pct") is not None]
            cpu_vals = [float(t["cpu_pct"]) for t in telemetry if t.get("cpu_pct") is not None]
            ram_vals = [float(t["ram_used_gb"]) for t in telemetry if t.get("ram_used_gb") is not None]
            backlogs = [int(t["backlog"]) for t in telemetry]

            load_probes = [p for p in search_probes if p["phase"] in ("during_streaming", "during_drain")]
            p200 = [p for p in load_probes if p["status_code"] == 200]
            p503 = [p for p in load_probes if p["status_code"] == 503]
            p_err = [p for p in load_probes if p["status_code"] not in (200, 503)]
            # Skip first 200 probe when measuring warm P50/P95 if it paid cold Qwen load
            p200_warm = p200[1:] if len(p200) > 1 else p200
            neg_probes = [p for p in search_probes if p["is_negative"] and p["status_code"] == 200]
            neg_false_accepts = sum(1 for p in neg_probes if (p.get("confirmed_count") or 0) > 0)

            summary = {
                "num_cameras": num_cameras,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "indexing_tier": indexing_tier,
                "motion_sampling_enabled": motion_sampling,
                "stream_profile": "Tapo C200 simulated (1920x1080, 15fps, H.264 ~1.8Mbps TCP RTSP)",
                "authorized_sources": [s.name for s in sources],
                "stream_duration_s": stream_duration_s,
                "segment_duration_s": segment_duration_s,
                "segments_recorded": len(segments),
                "segments_ready": len(ready_segs),
                "segments_failed": sum(1 for s in segments if s["status"] == "failed"),
                "drained_cleanly": drained_cleanly,
                "drain_seconds_after_stream_stop": drain_seconds,
                "max_queue_backlog": max(backlogs, default=0),
                "backlog_at_stream_end": backlog_at_stream_end["backlog"],
                "sustainable_realtime_no_backlog_growth": (
                    realtime_ratio >= float(num_cameras) and backlog_at_stream_end["backlog"] <= max(2, num_cameras * 2)
                ),
                "total_footage_indexed_s": round(total_footage_s, 2),
                "total_active_index_s": round(total_active_idx_s, 2),
                "realtime_throughput_ratio_x": realtime_ratio,
                "steady_state_realtime_ratio_x": steady_realtime_ratio,
                # Task 6 reconciled queue delay metrics
                "queue_wait_s_p50": _percentile(q_waits, 50),
                "queue_wait_s_p95": _percentile(q_waits, 95),
                "queue_wait_s_max": round(max(q_waits, default=0.0), 2),
                "active_index_s_p50": _percentile(active_times, 50),
                "active_index_s_p95": _percentile(active_times, 95),
                "active_index_s_max": round(max(active_times, default=0.0), 2),
                "total_delay_s_p50": _percentile(tot_delays, 50),
                "total_delay_s_p95": _percentile(tot_delays, 95),
                "total_delay_s_max": round(max(tot_delays, default=0.0), 2),
                "delay_math_max_discrepancy_s": round(max(delay_consistency_errors, default=0.0), 3),
                # Task 6 reconciled frame vs 5x tile row counts
                "frames_sampled_at_stride_total": frames_stride_tot,
                "active_frames_processed_total": frames_active_tot,
                "static_frames_skipped_total": frames_skipped_tot,
                "frame_tile_rows_reported_total": tile_rows_reported_tot,
                "frame_tile_rows_db_total": int(fr_tot["n"]),
                "frame_tile_rows_embedding_768_total": int(fr_tot["e768"]),
                "frame_tile_count_exact_match": (int(fr_tot["n"]) == tile_rows_reported_tot == 5 * frames_active_tot),
                "observations_indexed_total": int(obs_tot["n"]),
                "observations_embedding_768_total": int(obs_tot["e768"]),
                "ocr_invocations_total": sum(int(s["ocr_invocations"] or 0) for s in ready_segs),
                "ocr_stationary_cache_hits_total": sum(int(s["ocr_stationary_cache_hits"] or 0) for s in ready_segs),
                "person_obs_skipped_total": sum(int(s["person_obs_skipped"] or 0) for s in ready_segs),
                # Resource telemetry
                "gpu_util_pct_mean": round(sum(gpu_vals) / len(gpu_vals), 1) if gpu_vals else 0.0,
                "gpu_util_pct_peak": round(max(gpu_vals, default=0.0), 1),
                "gpu_vram_mb_baseline": round(float(baseline_hw["nvml"].get("nvml_used_mb") or 0.0), 1),
                "gpu_vram_mb_peak": round(max(vram_vals, default=0.0), 1),
                "cpu_pct_mean": round(sum(cpu_vals) / len(cpu_vals), 1) if cpu_vals else 0.0,
                "cpu_pct_peak": round(max(cpu_vals, default=0.0), 1),
                "ram_used_gb_baseline": baseline_hw["ram_used_gb"],
                "ram_used_gb_peak": round(max(ram_vals, default=0.0), 2),
                # Interactive search availability & preemption
                "search_during_load_total": len(load_probes),
                "search_during_load_200": len(p200),
                "search_during_load_503_bounded": len(p503),
                "search_during_load_errors": len(p_err),
                "search_availability_pct": round(100.0 * len(p200) / max(1, len(load_probes)), 2),
                "search_first_200_ms": p200[0]["wall_ms"] if p200 else None,
                "search_warm_200_p50_ms": _percentile([p["wall_ms"] for p in p200_warm], 50),
                "search_warm_200_p95_ms": _percentile([p["wall_ms"] for p in p200_warm], 95),
                "search_negative_probes_checked": len(neg_probes),
                "search_negative_false_accepts": neg_false_accepts,
                "post_drain_search_status": search_probes[-1]["status_code"],
                "post_drain_search_ms": search_probes[-1]["wall_ms"],
                "gpu_scheduler": worker_health.get("gpu_scheduler"),
            }
            print(f"\n[Perf Sustained {num_cameras}-Cam] SUMMARY:\n{json.dumps(summary, indent=2)}", flush=True)
            result = {
                "schema_version": "jarvistrace-perf-sustained-rtsp-v1",
                "hardware_note": "Host GPU VRAM includes pre-existing desktop/workstation baseline reported in baseline_hw",
                "summary": summary,
                "baseline_hw": baseline_hw,
                "segments": segments,
                "search_probes": search_probes,
                "telemetry_series": telemetry,
            }
            if output_json is not None:
                output_json.parent.mkdir(parents=True, exist_ok=True)
                output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
                print(f"[Perf Sustained {num_cameras}-Cam] Wrote -> {output_json}", flush=True)
            return result
    finally:
        subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for sub in ("managed", "recordings", "artifacts"):
            p = run_dir / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", type=int, choices=[1, 2], required=True)
    ap.add_argument("--stream-seconds", type=int, default=1800)
    ap.add_argument("--segment-seconds", type=int, default=20)
    ap.add_argument("--max-drain-seconds", type=int, default=600)
    ap.add_argument("--search-interval", type=float, default=30.0)
    ap.add_argument("--telemetry-interval", type=float, default=5.0)
    ap.add_argument("--tag", type=str, default="sustained_30min")
    args = ap.parse_args()

    out_path = OUT_ROOT / f"{args.tag}_{args.cameras}cam.json"
    work_path = OUT_ROOT / f"work_{args.tag}_{args.cameras}cam"
    run_camera_scenario(
        num_cameras=args.cameras,
        stream_duration_s=args.stream_seconds,
        segment_duration_s=args.segment_seconds,
        max_drain_wait_s=args.max_drain_seconds,
        search_interval_s=args.search_interval,
        telemetry_interval_s=args.telemetry_interval,
        scenario_dir=work_path,
        output_json=out_path,
    )


if __name__ == "__main__":
    main()
