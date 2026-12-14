"""Gate D.2 Preflight: 1-Camera and 2-Camera Sustained RTSP Indexing Throughput Benchmark.

Streams authorized existing 1080p MEVID G507 real CCTV footage at exact TP-Link Tapo C200
parameters (1920x1080, 15 fps, H.264 ~1.8 Mbps VBR, TCP RTSP, silent) through live MediaMTX
into PostgreSQL 17 (0013_d2_siglip768_assoc) and the real single-GPU Gate D.2 vision-worker.

Measures for BOTH 1 camera and 2 simultaneous cameras:
  - Queue depth / backlog growth over time (queued, running, ready, failed)
  - Recording-to-indexed delay (queue wait, active indexing time, total end-to-end delay)
  - Sustainable realtime ratio (footage seconds per wall second)
  - GPU utilization (%), GPU VRAM (MiB), CPU (%), and System RAM (GiB / %)
  - Live authenticated search availability (200 vs bounded 503) & latency during ingestion
"""
from __future__ import annotations

from contextlib import ExitStack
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

CAM1_SOURCE = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\datasets\mevid\G507\evaluation\clips\g507_01_arrival_ceec5d52ec15.mp4")
CAM2_SOURCE = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\datasets\mevid\G507\evaluation\clips\g507_02_bench_a1f595ab998a.mp4")
DEFAULT_MEDIAMTX = Path(r"C:\Users\hp\Downloads\mediamtx_v1.21.3_windows_amd64\mediamtx.exe")
OUT_DIR = Path("outputs/GateD2_Preflight/sustained_rtsp")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for(fn, timeout: float = 90.0, interval: float = 0.5):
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
    stream_duration_s: int = 100,
    segment_duration_s: int = 20,
    max_drain_wait_s: int = 360,
    search_interval_s: float = 15.0,
    mediamtx_exe: Path = DEFAULT_MEDIAMTX,
    scenario_dir: Path,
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
    cname = f"jt_d2_sust_{num_cameras}c_" + secrets.token_hex(4)
    pg_pw = secrets.token_hex(16)
    hook_tok = secrets.token_hex(24)
    rpc_tok = secrets.token_hex(24)
    inv_pw = secrets.token_hex(16) + "xA9!"
    inv_email = f"sust{num_cameras}c@example.org"
    cam_ids = [f"tapo_sim_{i+1}_{secrets.token_hex(2)}" for i in range(num_cameras)]

    print(f"\n[Sustained {num_cameras}-Cam] Starting scenario (stream={stream_duration_s}s, seg={segment_duration_s}s, cams={cam_ids})", flush=True)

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
            "JARVISTRACE_VRAM_BUDGET_MB": "5800",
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
            ws.create_camera(cid, f"Tapo C200 Sim Cam {idx+1}", mtx_path=cid)
        ws.create_user("Sustained Evaluator", inv_email, inv_pw, "investigator", cam_ids)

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
  runOnRecordSegmentComplete: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/mediamtx_segment_hook.ps1
paths:
{paths_yaml}
""",
            encoding="utf-8",
        )

        with ExitStack() as stack:
            def launch(name: str, args: list[str], listen_port: int | None) -> subprocess.Popen:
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
                if listen_port is not None:
                    def _ready() -> bool:
                        if proc.poll() is not None:
                            raise RuntimeError(f"{name} exited early ({proc.returncode})")
                        with socket.socket() as s:
                            return s.connect_ex(("127.0.0.1", listen_port)) == 0
                    _wait_for(_ready, timeout=90.0)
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
            client.post("/api/login", json={"email": inv_email, "password": inv_pw}).raise_for_status()

            # Prime psutil CPU baseline and capture idle baseline GPU/RAM snapshot
            psutil.cpu_percent(interval=0.2)
            baseline_hw = {
                "nvml": read_nvml_stats(),
                "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
                "ram_used_gb": round(psutil.virtual_memory().used / (1024 ** 3), 2),
                "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            }

            # Start telemetry + periodic live search thread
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
                    stop_mon.wait(2.0)

            mon_thread = threading.Thread(target=_monitor_loop, daemon=True)
            mon_thread.start()

            # Launch 1 or 2 concurrent FFmpeg RTSP publishers at Tapo C200 spec (1080p 15fps H.264 ~1.8 Mbps)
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

            # While cameras stream, run periodic authenticated searches every search_interval_s!
            next_probe_t = t_stream_start + search_interval_s
            while any(p.poll() is None for p in ff_procs):
                now = time.monotonic()
                if now >= next_probe_t:
                    q_before = _query_counts()
                    ts0 = time.monotonic()
                    resp = client.post(
                        "/api/search/fine-grained",
                        json={
                            "query": "Find a backpack",
                            "camera_id": cam_ids[0],
                            "use_reranker": True,
                            "verification_strategy": "hybrid_staged",
                            "bypass_cache": True,
                        },
                    )
                    el_ms = round((time.monotonic() - ts0) * 1000.0, 2)
                    body = resp.json() if resp.status_code == 200 else {"detail": resp.text[:160]}
                    search_probes.append({
                        "elapsed_s": round(now - t_stream_start, 2),
                        "phase": "during_streaming",
                        "status_code": resp.status_code,
                        "wall_ms": el_ms,
                        "backlog_at_probe": q_before["backlog"],
                        "ready_at_probe": q_before["ready"],
                        "confirmed_count": body.get("confirmed_count") if resp.status_code == 200 else None,
                    })
                    print(f"[Sustained {num_cameras}-Cam] Search probe t={round(now-t_stream_start,1)}s: HTTP {resp.status_code} ({el_ms}ms) backlog={q_before['backlog']} ready={q_before['ready']}", flush=True)
                    next_probe_t = time.monotonic() + search_interval_s
                time.sleep(0.5)

            for p in ff_procs:
                rc = p.wait(timeout=30)
                if rc != 0:
                    raise RuntimeError(f"FFmpeg publisher exited with code {rc}")
            stream_end_elapsed_s = round(time.monotonic() - t_stream_start, 2)
            # Wait 3s for final MediaMTX segment hook registration
            time.sleep(3.0)
            backlog_at_stream_end = _query_counts()
            print(f"[Sustained {num_cameras}-Cam] Streaming ended at {stream_end_elapsed_s}s; queue={backlog_at_stream_end}", flush=True)

            # Drain remaining queued jobs (bounded wait) while continuing search probes!
            drain_deadline = time.monotonic() + max_drain_wait_s
            next_probe_t = time.monotonic() + search_interval_s
            drained_cleanly = False
            while time.monotonic() < drain_deadline:
                qc = _query_counts()
                if qc["total"] > 0 and qc["queued"] == 0 and qc["running"] == 0:
                    drained_cleanly = True
                    break
                if time.monotonic() >= next_probe_t:
                    ts0 = time.monotonic()
                    resp = client.post(
                        "/api/search/fine-grained",
                        json={
                            "query": "Find a backpack",
                            "camera_id": cam_ids[0],
                            "use_reranker": True,
                            "verification_strategy": "hybrid_staged",
                            "bypass_cache": True,
                        },
                    )
                    el_ms = round((time.monotonic() - ts0) * 1000.0, 2)
                    search_probes.append({
                        "elapsed_s": round(time.monotonic() - t_stream_start, 2),
                        "phase": "during_drain",
                        "status_code": resp.status_code,
                        "wall_ms": el_ms,
                        "backlog_at_probe": qc["backlog"],
                        "ready_at_probe": qc["ready"],
                        "confirmed_count": resp.json().get("confirmed_count") if resp.status_code == 200 else None,
                    })
                    next_probe_t = time.monotonic() + search_interval_s
                time.sleep(1.5)

            total_elapsed_s = round(time.monotonic() - t_stream_start, 2)
            drain_seconds = round(total_elapsed_s - stream_end_elapsed_s, 2)

            # One final post-drain search probe to verify 200 OK availability after queue settles
            ts0 = time.monotonic()
            post_resp = client.post(
                "/api/search/fine-grained",
                json={
                    "query": "Find a backpack",
                    "camera_id": cam_ids[0],
                    "use_reranker": True,
                    "verification_strategy": "hybrid_staged",
                    "bypass_cache": True,
                },
            )
            post_ms = round((time.monotonic() - ts0) * 1000.0, 2)
            search_probes.append({
                "elapsed_s": round(time.monotonic() - t_stream_start, 2),
                "phase": "post_drain",
                "status_code": post_resp.status_code,
                "wall_ms": post_ms,
                "backlog_at_probe": _query_counts()["backlog"],
                "ready_at_probe": _query_counts()["ready"],
                "confirmed_count": post_resp.json().get("confirmed_count") if post_resp.status_code == 200 else None,
            })

            stop_mon.set()
            mon_thread.join(timeout=5.0)

            # Extract per-segment exact timestamps and indexing telemetry from PostgreSQL
            with open_database(readonly=True) as conn:
                job_rows = conn.execute(
                    """
                    SELECT job_id, camera_id, video_id, status, attempt_count,
                           EXTRACT(EPOCH FROM (updated_at - created_at)) AS total_delay_s,
                           result_json
                    FROM fg_inference_jobs
                    ORDER BY created_at ASC
                    """
                ).fetchall()
                obs_tot = conn.execute("SELECT COUNT(*) AS n, COUNT(embedding_768) AS e768 FROM fg_observations").fetchone()
                fr_tot = conn.execute("SELECT COUNT(*) AS n, COUNT(embedding_768) AS e768 FROM fg_frames").fetchone()

            segments: list[dict[str, Any]] = []
            for r in job_rows:
                res_j = json.loads(r["result_json"] or "{}")
                tot_d = round(float(r["total_delay_s"]), 2) if (r["status"] == "ready" and r["total_delay_s"] is not None) else None
                act_s = round(float(res_j["elapsed_seconds"]), 2) if res_j.get("elapsed_seconds") is not None else None
                q_wait = round(max(0.0, tot_d - act_s), 2) if (tot_d is not None and act_s is not None) else None
                segments.append({
                    "job_id": r["job_id"],
                    "camera_id": r["camera_id"],
                    "video_id": r["video_id"],
                    "status": r["status"],
                    "attempt_count": int(r["attempt_count"]),
                    "queue_wait_s": q_wait,
                    "active_index_s": act_s,
                    "total_delay_s": tot_d,
                    "duration_seconds": res_j.get("duration_seconds"),
                    "frames_sampled": res_j.get("frames_sampled"),
                    "observations_indexed": res_j.get("observations_indexed"),
                    "ocr_invocations": res_j.get("ocr_invocations"),
                    "stage_timings_s": res_j.get("stage_timings_s"),
                    "elapsed_seconds": res_j.get("elapsed_seconds"),
                })

            ready_segs = [s for s in segments if s["status"] == "ready"]
            total_footage_s = sum(float(s["duration_seconds"] or 0.0) for s in ready_segs)
            total_active_idx_s = sum(float(s["active_index_s"] or 0.0) for s in ready_segs)
            realtime_ratio = round(total_footage_s / total_active_idx_s, 3) if total_active_idx_s > 0 else 0.0
            q_waits = [float(s["queue_wait_s"]) for s in ready_segs if s["queue_wait_s"] is not None]
            tot_delays = [float(s["total_delay_s"]) for s in ready_segs if s["total_delay_s"] is not None]
            active_times = [float(s["active_index_s"]) for s in ready_segs if s["active_index_s"] is not None]

            vram_vals = [float(t["gpu_vram_used_mb"]) for t in telemetry if t.get("gpu_vram_used_mb") is not None]
            gpu_vals = [float(t["gpu_util_pct"]) for t in telemetry if t.get("gpu_util_pct") is not None]
            cpu_vals = [float(t["cpu_pct"]) for t in telemetry if t.get("cpu_pct") is not None]
            ram_vals = [float(t["ram_used_gb"]) for t in telemetry if t.get("ram_used_gb") is not None]
            backlogs = [int(t["backlog"]) for t in telemetry]

            stream_probes = [p for p in search_probes if p["phase"] in ("during_streaming", "during_drain")]
            p200 = [p for p in stream_probes if p["status_code"] == 200]
            p503 = [p for p in stream_probes if p["status_code"] == 503]
            p_err = [p for p in stream_probes if p["status_code"] not in (200, 503)]

            summary = {
                "num_cameras": num_cameras,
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
                "sustainable_realtime_no_backlog_growth": (realtime_ratio >= float(num_cameras) and backlog_at_stream_end["backlog"] <= 2),
                "total_footage_indexed_s": round(total_footage_s, 2),
                "total_active_index_s": round(total_active_idx_s, 2),
                "realtime_throughput_ratio_x": realtime_ratio,
                "queue_wait_s_p50": _percentile(q_waits, 50),
                "queue_wait_s_max": round(max(q_waits, default=0.0), 2),
                "active_index_s_p50": _percentile(active_times, 50),
                "active_index_s_max": round(max(active_times, default=0.0), 2),
                "total_delay_s_p50": _percentile(tot_delays, 50),
                "total_delay_s_max": round(max(tot_delays, default=0.0), 2),
                "observations_indexed_total": int(obs_tot["n"]),
                "observations_embedding_768_total": int(obs_tot["e768"]),
                "frames_indexed_total": int(fr_tot["n"]),
                "frames_embedding_768_total": int(fr_tot["e768"]),
                "gpu_util_pct_mean": round(sum(gpu_vals) / len(gpu_vals), 1) if gpu_vals else 0.0,
                "gpu_util_pct_peak": round(max(gpu_vals, default=0.0), 1),
                "gpu_vram_mb_baseline": round(float(baseline_hw["nvml"].get("nvml_used_mb") or 0.0), 1),
                "gpu_vram_mb_peak": round(max(vram_vals, default=0.0), 1),
                "cpu_pct_mean": round(sum(cpu_vals) / len(cpu_vals), 1) if cpu_vals else 0.0,
                "cpu_pct_peak": round(max(cpu_vals, default=0.0), 1),
                "ram_used_gb_baseline": baseline_hw["ram_used_gb"],
                "ram_used_gb_peak": round(max(ram_vals, default=0.0), 2),
                "search_during_load_total": len(stream_probes),
                "search_during_load_200": len(p200),
                "search_during_load_503_bounded": len(p503),
                "search_during_load_errors": len(p_err),
                "search_200_p50_ms": _percentile([p["wall_ms"] for p in p200], 50),
                "search_503_p50_ms": _percentile([p["wall_ms"] for p in p503], 50),
                "post_drain_search_status": post_resp.status_code,
                "post_drain_search_ms": post_ms,
            }
            print(f"[Sustained {num_cameras}-Cam] SUMMARY: {json.dumps(summary)}", flush=True)
            return {
                "summary": summary,
                "baseline_hw": baseline_hw,
                "segments": segments,
                "search_probes": search_probes,
                "telemetry_series": telemetry,
            }
    finally:
        subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for sub in ("managed", "recordings", "artifacts"):
            p = run_dir / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)


def run_all(stream_duration_s: int = 60, segment_duration_s: int = 20, max_drain_wait_s: int = 600) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_1 = run_camera_scenario(
        num_cameras=1,
        stream_duration_s=stream_duration_s,
        segment_duration_s=segment_duration_s,
        max_drain_wait_s=max_drain_wait_s,
        scenario_dir=OUT_DIR / "cam1_work",
    )
    res_2 = run_camera_scenario(
        num_cameras=2,
        stream_duration_s=stream_duration_s,
        segment_duration_s=segment_duration_s,
        max_drain_wait_s=max_drain_wait_s,
        scenario_dir=OUT_DIR / "cam2_work",
    )
    report = {
        "benchmark": "gate_d2_preflight_sustained_rtsp",
        "hardware_note": "Host GPU VRAM includes pre-existing desktop/workstation baseline reported separately in baseline_hw",
        "one_camera": res_1,
        "two_cameras": res_2,
    }
    out_file = OUT_DIR / "sustained_rtsp_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Sustained RTSP] Wrote: {out_file}", flush=True)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-seconds", type=int, default=60)
    ap.add_argument("--segment-seconds", type=int, default=20)
    ap.add_argument("--max-drain-seconds", type=int, default=600)
    args = ap.parse_args()
    run_all(stream_duration_s=args.stream_seconds, segment_duration_s=args.segment_seconds, max_drain_wait_s=args.max_drain_seconds)
