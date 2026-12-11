"""R13 Capacity Planning Benchmark: Measured Multi-Stream Indexing & Post-Index Search on RTX 4060.

Measures actual sustained throughput across 1, 2, and 4 simulated camera streams,
varying sampling intervals (0.5 FPS, 1.0 FPS, 2.0 FPS), storage growth per camera/day,
and warm indexed search P50/P95/P99 latency immediately following indexing.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import cv2
import numpy as np

from src.eval_lab.adapters.attributes_ocr import OpenCVAttributeAdapter
from src.eval_lab.adapters.detectors import UltralyticsDetectorAdapter
from src.eval_lab.adapters.embeddings import OpenCLIPAdapter
from src.eval_lab.metrics import latency_percentiles
from src.fine_grained.gpu_manager import gpu_telemetry_scope, release_gpu_memory
from src.fine_grained.hybrid_engine import HybridCCTVRetrievalEngine
from src.fine_grained.observation_store import ObservationStore

ROOT = Path(__file__).resolve().parents[1]
REPO_DATA = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval")
OUT_JSON = ROOT / "outputs" / "rd_benchmarks" / "r13_capacity_planning.json"


def run_capacity_benchmark() -> dict[str, Any]:
    clip_path = REPO_DATA / "outputs/stage-6-5-3-2/validation/clips/JT-V03.mp4"
    cap = cv2.VideoCapture(str(clip_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_s = frames / fps if frames else 40.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap.release()
    video_bytes_per_sec = clip_path.stat().st_size / max(1.0, dur_s)

    weights = ROOT / "models" / "yolo11s.pt"
    if not weights.is_file():
        weights = REPO_DATA / "scene-search-prototype/yolo11n.pt"

    det = UltralyticsDetectorAdapter("yolo11s-960", weights, open_vocab=False, imgsz=960)
    emb = OpenCLIPAdapter("ViT-B-32", "laion2b_s34b_b79k")
    det.load()
    emb.load()

    profiles: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="jt_cap_", ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        for sample_every_s in (2.0, 1.0, 0.5):
            for n_streams in (1, 2, 4):
                db_path = tmp_dir / f"cap_s{n_streams}_dt{sample_every_s}.sqlite3"
                store = ObservationStore(db_path)
                eng = HybridCCTVRetrievalEngine(
                    store, detector=det, embedder=emb, attribute_extractor=OpenCVAttributeAdapter()
                )
                print(f"[R13 Capacity] Testing {n_streams} streams @ every {sample_every_s}s ({1.0/sample_every_s:.1f} FPS)...", flush=True)
                with gpu_telemetry_scope(f"cap_s{n_streams}_dt{sample_every_s}") as tel:
                    t0 = time.perf_counter()
                    total_video_sec = 0.0
                    total_obs = 0
                    total_frames_sampled = 0
                    for si in range(n_streams):
                        rep = eng.index_video(
                            clip_path,
                            video_id=f"stream_{si+1:02d}",
                            camera_id=f"CAM-{si+1:02d}",
                            sample_every_seconds=sample_every_s,
                            enable_tiles=True,
                            enable_ocr=False,
                            max_frames=16,
                        )
                        covered_s = min(dur_s, float(rep["frames_sampled"]) * sample_every_s)
                        total_video_sec += covered_s
                        total_obs += rep["observations_indexed"]
                        total_frames_sampled += rep["frames_sampled"]
                    wall_s = time.perf_counter() - t0

                # Measure warm indexed search latency across 15 diverse queries on the populated DB
                q_lats: list[float] = []
                for q in [
                    "Find a backpack", "Find a black laptop", "Find a bottle with yellow cap",
                    "Find a backpack on a chair", "Find an umbrella",
                ] * 3:
                    res = eng.search_text(q, use_reranker=False, enable_deep_fallback=False)
                    q_lats.append(res["latency_ms"])

                db_bytes = db_path.stat().st_size
                if hasattr(store, "close"):
                    store.close()
                per_stream_covered_s = total_video_sec / max(1, n_streams)
                realtime_ratio = total_video_sec / max(0.01, wall_s)
                sustainable_cameras = int(realtime_ratio)
                sec_per_day = 86400.0
                est_video_gb_per_cam_day = (video_bytes_per_sec * sec_per_day) / (1024 ** 3)
                est_index_gb_per_cam_day = ((db_bytes / max(1.0, total_video_sec)) * sec_per_day) / (1024 ** 3)

                profiles.append({
                    "simulated_streams": n_streams,
                    "sample_every_seconds": sample_every_s,
                    "effective_sample_fps_per_cam": round(1.0 / sample_every_s, 2),
                    "source_resolution": f"{width}x{height}",
                    "total_footage_seconds": round(total_video_sec, 2),
                    "processing_wall_seconds": round(wall_s, 3),
                    "realtime_speed_factor": round(realtime_ratio, 3),
                    "sustainable_for_requested_streams": wall_s <= per_stream_covered_s,
                    "max_measured_sustainable_streams_at_rate": sustainable_cameras,
                    "frames_sampled_total": total_frames_sampled,
                    "effective_gpu_fps": round(total_frames_sampled / max(0.01, wall_s), 2),
                    "observations_indexed": total_obs,
                    "search_latency_no_vlm": latency_percentiles(q_lats),
                    "est_video_storage_gb_per_cam_day": round(est_video_gb_per_cam_day, 2),
                    "est_index_db_gb_per_cam_day": round(est_index_gb_per_cam_day, 3),
                    "telemetry": tel.to_dict(),
                })

    det.unload()
    emb.unload()
    release_gpu_memory()

    payload = {
        "benchmark": "R13_capacity_planning_rtx4060",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": "HP Victus 16 / i7-13620H / RTX 4060 Laptop 8 GB VRAM / 39.7 GB RAM",
        "source_clip": str(clip_path),
        "profiles": profiles,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved R13 capacity planning report -> {OUT_JSON}", flush=True)
    return payload


if __name__ == "__main__":
    run_capacity_benchmark()
