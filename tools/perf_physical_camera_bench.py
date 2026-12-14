"""Physical-Camera Performance Benchmark (Zero Local FFmpeg Software Encoding).

Streams directly from 1 or 2 real IP cameras (e.g. TP-Link Tapo C200 over TCP RTSP)
through MediaMTX native RTSP pull -> 20 s fMP4 segments -> FastAPI -> PostgreSQL 17
-> Vision Worker (tiered_realtime + motion-aware sampling + cooperative GPU bursts),
with live authenticated search probes and full Task 6 integrity reconciliation.

Key architectural differences from simulated benchmarks:
- ZERO local FFmpeg encoding processes are spawned (hardware IP camera encodes H.264).
- MediaMTX pulls directly via `source: rtsp://...` (`sourceProtocol: tcp`, `recordFormat: fmp4`).
- RTSP credentials are NEVER written to logs, stdout, or JSON benchmark reports (strictly redacted).
- Read-only `ffprobe` preflight verifies stream codec, resolution, and CFR frame rate before recording.

Usage:
    # Dry-run preflight (no physical camera required):
    python -m tools.perf_physical_camera_bench --dry-run --camera CAM-TAPO-1=rtsp://demo:secret@192.168.1.50:554/stream1

    # Live physical-camera test (use env:VAR or --camera-config to keep credentials out of CLI history):
    python -m tools.perf_physical_camera_bench --camera CAM-TAPO-1=env:JARVISTRACE_CAM1_RTSP --duration-s 1800
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import psycopg

PERF_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-perf")
RD_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd")
DEFAULT_MEDIAMTX = Path(r"C:\Users\hp\Downloads\mediamtx_v1.21.3_windows_amd64\mediamtx.exe")
DEFAULT_FFPROBE = shutil.which("ffprobe") or "ffprobe"


@dataclass(frozen=True)
class PhysicalCameraSpec:
    camera_id: str
    rtsp_url: str
    mediamtx_path: str
    display_name: str = ""


def redact_rtsp_url(url: str) -> str:
    """Strictly redact embedded credentials (user:pass@) from any RTSP/HTTP URL."""
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.username is not None or parsed.password is not None:
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port = f":{parsed.port}" if parsed.port else ""
            netloc = f"***:***@{host}{port}"
            return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    except Exception:
        pass
    return re.sub(r"(rtsp[s]?://)([^/@\s]+)@", r"\1***:***@", url, flags=re.IGNORECASE)


def sanitize_camera_id_to_path(camera_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", camera_id.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Invalid camera_id: {camera_id!r}")
    return slug


def parse_camera_specs(
    cli_cameras: list[str] | None = None,
    config_path: Path | None = None,
) -> list[PhysicalCameraSpec]:
    """Load camera specs from JSON config file and/or CLI `CAM_ID=URL` or `CAM_ID=env:ENV_VAR`."""
    specs: list[PhysicalCameraSpec] = []
    seen_ids: set[str] = set()

    def _add(cam_id: str, raw_url: str, display_name: str = "") -> None:
        cid = cam_id.strip()
        if not cid or cid in seen_ids:
            raise ValueError(f"Duplicate or empty camera_id: {cid!r}")
        url = raw_url.strip()
        if url.startswith("env:"):
            env_name = url[4:].strip()
            resolved = os.environ.get(env_name, "").strip()
            if not resolved:
                raise ValueError(f"Environment variable {env_name!r} for camera {cid!r} is unset or empty")
            url = resolved
        if not url.lower().startswith(("rtsp://", "rtsps://")):
            raise ValueError(f"Camera {cid!r} source must be an rtsp:// or rtsps:// URL (got {redact_rtsp_url(url)!r})")
        seen_ids.add(cid)
        specs.append(
            PhysicalCameraSpec(
                camera_id=cid,
                rtsp_url=url,
                mediamtx_path=sanitize_camera_id_to_path(cid),
                display_name=display_name or cid,
            )
        )

    if config_path is not None:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        cams = cfg.get("cameras", cfg if isinstance(cfg, list) else [])
        for entry in cams:
            _add(
                str(entry["camera_id"]),
                str(entry["rtsp_url"]),
                str(entry.get("name", entry["camera_id"])),
            )

    for item in cli_cameras or []:
        if "=" not in item:
            raise ValueError(f"Expected CAM_ID=rtsp://... or CAM_ID=env:VAR (got {redact_rtsp_url(item)!r})")
        cid, raw_url = item.split("=", 1)
        _add(cid, raw_url)

    if not specs:
        raise ValueError("At least one physical camera must be provided via --camera or --camera-config")
    return specs


def build_mediamtx_pull_config(
    cameras: list[PhysicalCameraSpec],
    *,
    rtsp_port: int,
    recordings_dir: Path,
    hook_cmd_template: str,
    segment_duration_s: int = 20,
) -> str:
    """Generate MediaMTX v1.21+ YAML that pulls directly from physical IP cameras (zero local encoding)."""
    rec_posix = recordings_dir.resolve().as_posix()
    lines = [
        "logLevel: info",
        "logDestinations: [stdout]",
        "rtmp: no",
        "hls: no",
        "webrtc: no",
        "srt: no",
        f"rtspAddress: 127.0.0.1:{int(rtsp_port)}",
        "rtspTransports: [tcp]",
        "paths:",
    ]
    for cam in cameras:
        hook_cmd = hook_cmd_template.format(camera_id=cam.camera_id)
        # MediaMTX YAML double-quoted escaping for safe handling of special chars in credentials/paths
        escaped_url = cam.rtsp_url.replace("\\", "\\\\").replace('"', '\\"')
        escaped_hook = hook_cmd.replace("\\", "\\\\").replace('"', '\\"')
        lines.extend(
            [
                f"  {cam.mediamtx_path}:",
                f'    source: "{escaped_url}"',
                "    sourceProtocol: tcp",
                "    sourceOnDemand: no",
                "    record: yes",
                f'    recordPath: "{rec_posix}/%path/%Y-%m-%d_%H-%M-%S-%f"',
                "    recordFormat: fmp4",
                f"    recordSegmentDuration: {int(segment_duration_s)}s",
                "    recordDeleteAfter: 0s",
                f'    runOnRecordSegmentComplete: "{escaped_hook}"',
            ]
        )
    return "\n".join(lines) + "\n"


def probe_rtsp_stream(
    rtsp_url: str,
    *,
    ffprobe_exe: str = DEFAULT_FFPROBE,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Read-only ffprobe check (NO encoding) verifying codec, resolution, and Tapo C200 CFR compatibility."""
    cmd = [
        ffprobe_exe,
        "-v", "error",
        "-rtsp_transport", "tcp",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt",
        "-of", "json",
        rtsp_url,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except FileNotFoundError:
        return {"reachable": False, "error": f"ffprobe not found: {ffprobe_exe}", "url_redacted": redact_rtsp_url(rtsp_url)}
    except subprocess.TimeoutExpired:
        return {"reachable": False, "error": f"ffprobe timed out after {timeout_s}s", "url_redacted": redact_rtsp_url(rtsp_url)}

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if proc.returncode != 0:
        err_clean = re.sub(r"rtsp[s]?://[^\s'\"]+", lambda m: redact_rtsp_url(m.group(0)), proc.stderr.strip())
        return {
            "reachable": False,
            "probe_ms": elapsed_ms,
            "error": err_clean[:300] or f"ffprobe exited {proc.returncode}",
            "url_redacted": redact_rtsp_url(rtsp_url),
        }
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams") or []
    if not streams:
        return {"reachable": False, "probe_ms": elapsed_ms, "error": "No video stream found", "url_redacted": redact_rtsp_url(rtsp_url)}
    st = streams[0]

    def _parse_fps(val: str | None) -> float:
        if not val or val == "0/0":
            return 0.0
        if "/" in val:
            num, den = val.split("/", 1)
            return float(num) / float(den) if float(den) > 0 else 0.0
        return float(val)

    r_fps = _parse_fps(st.get("r_frame_rate"))
    avg_fps = _parse_fps(st.get("avg_frame_rate"))
    cfr_compatible = (avg_fps > 0.0 and r_fps > 0.0 and abs(avg_fps - r_fps) / max(r_fps, 1e-6) <= 0.15) or (r_fps > 0.0 and avg_fps == 0.0)
    return {
        "reachable": True,
        "probe_ms": elapsed_ms,
        "url_redacted": redact_rtsp_url(rtsp_url),
        "codec": st.get("codec_name"),
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "pix_fmt": st.get("pix_fmt"),
        "r_frame_rate": st.get("r_frame_rate"),
        "avg_frame_rate": st.get("avg_frame_rate"),
        "fps_nominal": round(r_fps, 3),
        "fps_avg": round(avg_fps, 3),
        "h264_ok": str(st.get("codec_name", "")).lower() == "h264",
        "cfr_compatible": cfr_compatible,
    }


def check_host_footprint() -> dict[str, Any]:
    """Snapshot host RAM and GPU VRAM availability before starting physical-camera capture."""
    vm = psutil.virtual_memory()
    gpu: dict[str, Any] = {"available": False}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        used_mib, free_mib, total_mib = float(parts[1]), float(parts[2]), float(parts[3])
        gpu = {
            "available": True,
            "name": parts[0],
            "used_mib": round(used_mib, 1),
            "free_mib": round(free_mib, 1),
            "total_mib": round(total_mib, 1),
            "free_gib": round(free_mib / 1024.0, 2),
        }
    except Exception as exc:
        gpu["error"] = str(exc)

    free_ram_gib = round(vm.available / (1024 ** 3), 2)
    used_ram_gib = round((vm.total - vm.available) / (1024 ** 3), 2)
    total_ram_gib = round(vm.total / (1024 ** 3), 2)
    warnings: list[str] = []
    if free_ram_gib < 10.0:
        warnings.append(f"Low free host RAM ({free_ram_gib} GiB < 10.0 GiB recommended); run scripts/start_low_footprint.ps1 -PreflightOnly.")
    if gpu.get("available") and float(gpu.get("free_mib", 0.0)) < 5600.0:
        warnings.append(f"Low free GPU VRAM ({gpu['free_mib']} MiB < 5,600 MiB recommended); close GPU-heavy desktop apps before testing.")
    return {
        "ram_total_gib": total_ram_gib,
        "ram_used_gib": used_ram_gib,
        "ram_available_gib": free_ram_gib,
        "ram_used_pct": round(vm.percent, 1),
        "gpu": gpu,
        "warnings": warnings,
        "low_footprint_ready": len(warnings) == 0,
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any], float]:
    t0 = time.perf_counter()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Accept": "application/json"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8") or "{}")
            return int(resp.status), body, round((time.perf_counter() - t0) * 1000.0, 2)
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8") or "{}")
        except Exception:
            body = {"detail": str(e)}
        return int(e.code), body, round((time.perf_counter() - t0) * 1000.0, 2)
    except Exception as e:
        return 0, {"error": str(e)}, round((time.perf_counter() - t0) * 1000.0, 2)


def run_physical_camera_benchmark(
    cameras: list[PhysicalCameraSpec],
    *,
    duration_s: int = 1800,
    segment_duration_s: int = 20,
    sample_every_s: float = 2.0,
    probe_interval_s: int = 60,
    positive_queries: list[str] | None = None,
    negative_queries: list[str] | None = None,
    run_dir: Path | None = None,
    out_json: Path | None = None,
    mediamtx_exe: Path = DEFAULT_MEDIAMTX,
    dry_run: bool = False,
    skip_ffprobe: bool = False,
    drain_timeout_s: int = 180,
) -> dict[str, Any]:
    """Execute (or dry-run validate) a zero-FFmpeg-encoding physical-camera RTSP benchmark."""
    footprint_before = check_host_footprint()
    run_root = (run_dir or (PERF_ROOT / "outputs" / "PerfOpt" / f"work_physical_{len(cameras)}cam")).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    rec_dir = run_root / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    storage_dir = run_root / "storage"
    storage_dir.mkdir(parents=True, exist_ok=True)

    rtsp_port = _free_port()
    api_port = _free_port()
    worker_port = _free_port()
    hook_token = f"jt_phys_hook_{uuid.uuid4().hex}"
    worker_token = f"jt_phys_worker_{uuid.uuid4().hex}"
    py_exe = Path(sys.executable).resolve()

    hook_script = run_root / "mediamtx_hook.py"
    hook_script.write_text(
        "import json, os, sys, urllib.request\n"
        "cam_id, seg_path = sys.argv[1], sys.argv[2]\n"
        "req = urllib.request.Request(\n"
        "    f'http://127.0.0.1:{os.environ[\"JT_API_PORT\"]}/api/internal/mediamtx/segment-complete',\n"
        "    data=json.dumps({'camera_id': cam_id, 'segment_path': seg_path}).encode('utf-8'),\n"
        "    headers={'Content-Type': 'application/json', 'X-MediaMTX-Token': os.environ['JT_HOOK_TOKEN']},\n"
        "    method='POST',\n"
        ")\n"
        "with urllib.request.urlopen(req, timeout=30) as r:\n"
        "    print(r.status, r.read().decode('utf-8')[:200])\n",
        encoding="utf-8",
    )
    hook_cmd_tpl = f'"{py_exe.as_posix()}" "{hook_script.as_posix()}" "{{camera_id}}" "$MTX_SEGMENT_PATH"'
    mtx_yaml = build_mediamtx_pull_config(
        cameras,
        rtsp_port=rtsp_port,
        recordings_dir=rec_dir,
        hook_cmd_template=hook_cmd_tpl,
        segment_duration_s=segment_duration_s,
    )
    mtx_redacted_yaml = re.sub(r"rtsp[s]?://[^\s'\"]+", lambda m: redact_rtsp_url(m.group(0)), mtx_yaml)

    stream_probes: list[dict[str, Any]] = []
    if not skip_ffprobe and not dry_run:
        for cam in cameras:
            p = probe_rtsp_stream(cam.rtsp_url)
            p["camera_id"] = cam.camera_id
            stream_probes.append(p)
            if not p.get("reachable"):
                raise RuntimeError(f"Physical camera {cam.camera_id} unreachable during ffprobe preflight: {p.get('error')}")

    if dry_run:
        report = {
            "schema_version": "perf_physical_camera_bench_v1",
            "mode": "dry_run",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "local_ffmpeg_encoders_spawned": 0,
            "cameras": [
                {
                    "camera_id": c.camera_id,
                    "mediamtx_path": c.mediamtx_path,
                    "rtsp_url_redacted": redact_rtsp_url(c.rtsp_url),
                }
                for c in cameras
            ],
            "mediamtx_exe": str(mediamtx_exe),
            "mediamtx_exe_exists": mediamtx_exe.is_file(),
            "config_parameters": {
                "duration_s": duration_s,
                "segment_duration_s": segment_duration_s,
                "sample_every_s": sample_every_s,
                "probe_interval_s": probe_interval_s,
                "indexing_tier": "tiered_realtime",
                "motion_sampling": True,
                "allow_cpu_fallback": False,
            },
            "mediamtx_config_redacted": mtx_redacted_yaml,
            "host_footprint_before": footprint_before,
            "stream_probes": stream_probes,
        }
        if out_json:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    if not mediamtx_exe.is_file():
        raise FileNotFoundError(f"MediaMTX executable missing: {mediamtx_exe}")

    # Verify PostgreSQL connection (uses DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD from env)
    from src.pg_config import connection_parameters, migrate, open_database

    schema = f"phys_bench_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(**connection_parameters()) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')

    procs: list[subprocess.Popen[Any]] = []
    mtx_cfg_path = run_root / "mediamtx_physical.yml"
    mtx_log_path = run_root / "mtx.log"
    api_log_path = run_root / "api.log"
    worker_log_path = run_root / "worker.log"

    telemetry_stop = threading.Event()
    telemetry_samples: list[dict[str, Any]] = []

    def _poll_telemetry() -> None:
        while not telemetry_stop.is_set():
            vm = psutil.virtual_memory()
            sample: dict[str, Any] = {
                "ts": round(time.time(), 2),
                "ram_used_gib": round((vm.total - vm.available) / (1024 ** 3), 2),
                "ram_pct": round(vm.percent, 1),
                "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
            }
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                ).strip().splitlines()[0]
                u, m = [float(x.strip()) for x in out.split(",")]
                sample["gpu_util_pct"] = u
                sample["vram_used_mib"] = m
            except Exception:
                pass
            telemetry_samples.append(sample)
            telemetry_stop.wait(2.0)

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

        # Write temporary MediaMTX config (deleted in finally so plaintext credentials never persist on disk!)
        mtx_cfg_path.write_text(mtx_yaml, encoding="utf-8")

        base_env = os.environ.copy()
        base_env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "YOLO_AUTOINSTALL": "false",
                "JARVISTRACE_ALLOW_CPU_FALLBACK": "0",
                "JARVISTRACE_VRAM_HEADROOM_MB": "512",
                "JARVISTRACE_INDEXING_TIER": "tiered_realtime",
                "JARVISTRACE_MOTION_SAMPLING": "1",
                "JARVISTRACE_SAMPLE_EVERY_SECONDS": str(sample_every_s),
                "JARVISTRACE_WARM_VLM": "0",
                "JARVISTRACE_STORAGE_ROOT": str(storage_dir),
                "JARVISTRACE_MEDIAMTX_RECORDINGS_ROOT": str(rec_dir),
                "JARVISTRACE_MEDIAMTX_TOKEN": hook_token,
                "JARVISTRACE_VISION_WORKER_URL": f"http://127.0.0.1:{worker_port}",
                "JARVISTRACE_VISION_WORKER_TOKEN": worker_token,
                "JARVISTRACE_PG_SCHEMA": schema,
                "JT_API_PORT": str(api_port),
                "JT_HOOK_TOKEN": hook_token,
                "OMP_NUM_THREADS": "4",
                "MKL_NUM_THREADS": "4",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )

        # 1. Start Vision Worker
        w_log = open(worker_log_path, "w", encoding="utf-8")
        w_proc = subprocess.Popen(
            [str(py_exe), "-m", "uvicorn", "src.fine_grained.vision_worker_app:app", "--host", "127.0.0.1", "--port", str(worker_port)],
            cwd=str(PERF_ROOT),
            env=base_env,
            stdout=w_log,
            stderr=subprocess.STDOUT,
        )
        procs.append(w_proc)

        # 2. Start FastAPI backend
        a_log = open(api_log_path, "w", encoding="utf-8")
        a_proc = subprocess.Popen(
            [str(py_exe), "-m", "uvicorn", "src.stage12:app", "--host", "127.0.0.1", "--port", str(api_port)],
            cwd=str(PERF_ROOT),
            env=base_env,
            stdout=a_log,
            stderr=subprocess.STDOUT,
        )
        procs.append(a_proc)

        # Wait for Worker + API healthy
        for name, url in (("worker", f"http://127.0.0.1:{worker_port}/internal/health"), ("api", f"http://127.0.0.1:{api_port}/api/session")):
            ready = False
            for _ in range(60):
                code, _, _ = _http_json(url, timeout=5.0)
                if code == 200:
                    ready = True
                    break
                time.sleep(1.0)
            if not ready:
                raise RuntimeError(f"Service {name} failed to become ready at {url}")

        # Bootstrap admin + register cameras via API
        admin_pw = f"PhysBench!{uuid.uuid4().hex[:12]}"
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
        req_setup = urllib.request.Request(
            f"http://127.0.0.1:{api_port}/api/setup/admin",
            data=json.dumps({"display_name": "Bench Admin", "email": "physbench@example.test", "password": admin_pw}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_setup, timeout=15) as r:
            if r.status not in (200, 201):
                raise RuntimeError(f"Admin setup failed: {r.status}")

        for cam in cameras:
            req_cam = urllib.request.Request(
                f"http://127.0.0.1:{api_port}/api/cameras",
                data=json.dumps({"camera_id": cam.camera_id, "name": cam.display_name, "source_type": "mediamtx"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_cam, timeout=15) as r:
                if r.status not in (200, 201):
                    raise RuntimeError(f"Camera registration failed for {cam.camera_id}: {r.status}")

        # 3. Start MediaMTX native RTSP pull (ZERO local FFmpeg encoders!)
        m_log = open(mtx_log_path, "w", encoding="utf-8")
        m_proc = subprocess.Popen(
            [str(mediamtx_exe), str(mtx_cfg_path)],
            cwd=str(run_root),
            env=base_env,
            stdout=m_log,
            stderr=subprocess.STDOUT,
        )
        procs.append(m_proc)

        tel_thread = threading.Thread(target=_poll_telemetry, daemon=True)
        tel_thread.start()

        pos_qs = positive_queries or ["Find a backpack", "Find a black laptop", "Find a water bottle"]
        neg_qs = negative_queries or ["Find a green bicycle helmet", "Find a red umbrella"]
        search_probes: list[dict[str, Any]] = []

        t_stream_start = time.perf_counter()
        next_probe = t_stream_start + probe_interval_s
        probe_idx = 0
        while (time.perf_counter() - t_stream_start) < duration_s:
            now_t = time.perf_counter()
            if now_t >= next_probe:
                is_neg = (probe_idx % 4 == 3)
                q_txt = neg_qs[(probe_idx // 4) % len(neg_qs)] if is_neg else pos_qs[probe_idx % len(pos_qs)]
                t_q0 = time.perf_counter()
                req_s = urllib.request.Request(
                    f"http://127.0.0.1:{api_port}/api/search",
                    data=json.dumps({"query": q_txt, "limit": 5, "bypass_cache": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with opener.open(req_s, timeout=120) as r:
                        body = json.loads(r.read().decode("utf-8") or "{}")
                        status = int(r.status)
                except urllib.error.HTTPError as e:
                    status = int(e.code)
                    body = {"detail": str(e)}
                except Exception as e:
                    status = 0
                    body = {"error": str(e)}
                ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
                search_probes.append(
                    {
                        "elapsed_s": round(now_t - t_stream_start, 1),
                        "query": q_txt,
                        "is_negative": is_neg,
                        "http_status": status,
                        "wall_ms": ms,
                        "confirmed_count": len(body.get("results", [])) if status == 200 else 0,
                        "review_count": len(body.get("review_candidates", [])) if status == 200 else 0,
                    }
                )
                probe_idx += 1
                next_probe += probe_interval_s
            time.sleep(1.0)

        # Stop MediaMTX pull cleanly and allow worker queue drain
        m_proc.terminate()
        try:
            m_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            m_proc.kill()
        m_log.close()

        t_drain0 = time.perf_counter()
        while (time.perf_counter() - t_drain0) < drain_timeout_s:
            with open_database(schema=schema) as db:
                rem = int(db.execute("SELECT COUNT(*) AS n FROM fg_inference_jobs WHERE status IN ('queued','running')").fetchone()["n"])
            if rem == 0:
                break
            time.sleep(2.0)

        telemetry_stop.set()
        tel_thread.join(timeout=5.0)

        # Collect authoritative PostgreSQL + Task 6 reconciliation metrics
        with open_database(schema=schema) as db:
            jobs = db.execute(
                "SELECT status, EXTRACT(EPOCH FROM (updated_at - created_at)) AS db_total_s, "
                "metrics_json FROM fg_inference_jobs ORDER BY created_at"
            ).fetchall()
            frame_rows = int(db.execute("SELECT COUNT(*) AS n FROM fg_frames").fetchone()["n"])
            obs_rows = int(db.execute("SELECT COUNT(*) AS n FROM fg_observations").fetchone()["n"])

        ready_jobs = [j for j in jobs if j["status"] == "ready"]
        failed_jobs = [j for j in jobs if j["status"] == "failed"]
        active_vals = []
        delay_diffs = []
        active_frames_sum = 0
        for j in ready_jobs:
            m = j["metrics_json"] or {}
            jt = m.get("job_timing") or {}
            if "active_index_s" in jt:
                active_vals.append(float(jt["active_index_s"]))
                if "queue_wait_s" in jt and j["db_total_s"] is not None:
                    delay_diffs.append(abs((float(jt["queue_wait_s"]) + float(jt["active_index_s"])) - float(j["db_total_s"])))
            active_frames_sum += int(m.get("active_frames_processed") or 0)

        mtx_text = mtx_log_path.read_text(encoding="utf-8", errors="ignore") if mtx_log_path.is_file() else ""
        drift_resets = len(re.findall(r"drift|resetting|bypassing", mtx_text, flags=re.IGNORECASE))

        http_200 = sum(1 for p in search_probes if p["http_status"] == 200)
        http_503 = sum(1 for p in search_probes if p["http_status"] == 503)
        neg_probes = [p for p in search_probes if p["is_negative"]]
        neg_fa = sum(1 for p in neg_probes if p["confirmed_count"] > 0)

        report = {
            "schema_version": "perf_physical_camera_bench_v1",
            "mode": "live_physical",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "local_ffmpeg_encoders_spawned": 0,
            "cameras": [
                {
                    "camera_id": c.camera_id,
                    "mediamtx_path": c.mediamtx_path,
                    "rtsp_url_redacted": redact_rtsp_url(c.rtsp_url),
                }
                for c in cameras
            ],
            "stream_probes": stream_probes,
            "host_footprint_before": footprint_before,
            "summary": {
                "duration_s": duration_s,
                "jobs_total": len(jobs),
                "jobs_ready": len(ready_jobs),
                "jobs_failed": len(failed_jobs),
                "mediamtx_drift_resets": drift_resets,
                "active_index_p50_s": round(statistics.median(active_vals), 2) if active_vals else None,
                "active_index_max_s": round(max(active_vals), 2) if active_vals else None,
                "realtime_throughput_ratio": round((len(ready_jobs) * segment_duration_s) / max(sum(active_vals), 1e-6), 3) if active_vals else 0.0,
                "max_delay_math_discrepancy_s": round(max(delay_diffs), 4) if delay_diffs else None,
                "fg_frames_db_rows": frame_rows,
                "expected_5x_tile_rows": active_frames_sum * 5,
                "frame_tile_count_exact_match": (frame_rows == active_frames_sum * 5) if active_frames_sum > 0 else None,
                "fg_observations_db_rows": obs_rows,
                "search_probes_total": len(search_probes),
                "search_http_200": http_200,
                "search_http_503": http_503,
                "negative_probes_false_accepts": neg_fa,
                "peak_vram_mib": round(max((s["vram_used_mib"] for s in telemetry_samples if "vram_used_mib" in s), default=0.0), 1),
                "peak_ram_gib": round(max((s["ram_used_gib"] for s in telemetry_samples), default=0.0), 2),
            },
            "search_probes": search_probes,
            "telemetry_sample_count": len(telemetry_samples),
        }
        if out_json:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        telemetry_stop.set()
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()
        # Scrub plaintext RTSP credentials from temporary MediaMTX YAML immediately
        if mtx_cfg_path.is_file():
            try:
                mtx_cfg_path.unlink()
            except OSError:
                pass
        with psycopg.connect(**connection_parameters()) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def main() -> int:
    ap = argparse.ArgumentParser(description="Physical IP-camera RTSP benchmark (zero local FFmpeg encoding).")
    ap.add_argument("--camera", action="append", help="Camera spec: CAM_ID=rtsp://... or CAM_ID=env:ENV_VAR")
    ap.add_argument("--camera-config", type=Path, default=None, help="JSON file with camera_id and rtsp_url entries")
    ap.add_argument("--duration-s", type=int, default=1800, help="Live capture duration in seconds (default 1800)")
    ap.add_argument("--segment-duration-s", type=int, default=20, help="MediaMTX fMP4 segment duration (default 20)")
    ap.add_argument("--sample-every-s", type=float, default=2.0, help="Indexing stride in seconds (default 2.0)")
    ap.add_argument("--probe-interval-s", type=int, default=60, help="Authenticated search probe interval (default 60)")
    ap.add_argument("--mediamtx", type=Path, default=DEFAULT_MEDIAMTX, help="Path to mediamtx.exe")
    ap.add_argument("--dry-run", action="store_true", help="Validate config, credential redaction, and host footprint without live cameras")
    ap.add_argument("--skip-ffprobe", action="store_true", help="Skip initial ffprobe reachability check")
    ap.add_argument("--out", type=Path, default=PERF_ROOT / "outputs" / "PerfOpt" / "physical_camera_bench.json")
    args = ap.parse_args()

    cams = parse_camera_specs(args.camera, args.camera_config)
    rep = run_physical_camera_benchmark(
        cams,
        duration_s=args.duration_s,
        segment_duration_s=args.segment_duration_s,
        sample_every_s=args.sample_every_s,
        probe_interval_s=args.probe_interval_s,
        mediamtx_exe=args.mediamtx,
        dry_run=args.dry_run,
        skip_ffprobe=args.skip_ffprobe,
        out_json=args.out,
    )
    print(json.dumps(rep.get("summary", rep), indent=2))
    print(f"SAVED={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
