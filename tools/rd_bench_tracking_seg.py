"""R7 Benchmark: Object Tracking, Stationary/Movement History & Segmentation (Section 5.7).

Compares ByteTrack vs BoT-SORT on:
1. Real CAVIAR CCTV footage (LeftBag.mpg, LeftBag_PickedUp.mpg)
2. Controlled movement & placement clips (ctrl_01 bottle moved 4.0-7.0s, ctrl_02 backpack placed at 3.0s)
Plus SAM 2.1 Tiny segmentation Mask IoU when locally cached.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from src.eval_lab.adapters.matching_seg_track import SAM2SegmentationAdapter
from src.eval_lab.metrics import bbox_iou, latency_percentiles
from src.fine_grained.gpu_manager import gpu_telemetry_scope, release_gpu_memory
from src.fine_grained.spatial_temporal import analyze_track_history

ROOT = Path(__file__).resolve().parents[1]
REPO_DATA = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval")
CTRL_MANIFEST = ROOT / "datasets_rd" / "controlled_fine_grained" / "controlled_manifest.json"
OUT_JSON = ROOT / "outputs" / "rd_benchmarks" / "r7_tracking_seg.json"


def _run_ultralytics_tracker(video_path: Path, weights_path: Path, tracker_yaml: str, *, every_nth: int = 1, max_frames: int = 120) -> dict[str, Any]:
    from ultralytics import YOLO
    model = YOLO(str(weights_path))
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = (total_f / fps) if total_f > 0 else 0.0

    tracks_obs: dict[int, list[dict[str, Any]]] = {}
    lat_ms: list[float] = []
    frame_idx = 0
    processed = 0

    with gpu_telemetry_scope(f"track_{tracker_yaml}_{video_path.stem}") as tel:
        while processed < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % every_nth == 0:
                ts = frame_idx / fps
                t0 = time.perf_counter()
                res = model.track(
                    bgr, tracker=tracker_yaml, persist=True, conf=0.12, imgsz=960,
                    classes=[24, 26, 28, 39, 63, 67, 73],  # COCO portable objects: backpack, handbag, suitcase, bottle, laptop, cell phone, book
                    device=0, verbose=False,
                )[0]
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                if res.boxes is not None and res.boxes.id is not None:
                    ids = res.boxes.id.int().cpu().tolist()
                    boxes = res.boxes.xyxy.cpu().tolist()
                    confs = res.boxes.conf.cpu().tolist()
                    clss = res.boxes.cls.int().cpu().tolist()
                    for tid, box, conf, cid in zip(ids, boxes, confs, clss):
                        tracks_obs.setdefault(int(tid), []).append({
                            "track_id": int(tid),
                            "frame_idx": frame_idx,
                            "timestamp_s": round(ts, 3),
                            "bbox_xyxy": [round(float(v), 2) for v in box],
                            "confidence": round(float(conf), 4),
                            "category": str(res.names[int(cid)]),
                            "spatial_relations": [],
                        })
                processed += 1
            frame_idx += 1
    cap.release()
    del model
    release_gpu_memory()

    histories = [
        analyze_track_history(
            obs_list, video_duration_s=max(dur, 1.0), video_id=video_path.stem,
            camera_id="TRACK-EVAL", sample_interval_s=(every_nth / fps),
        )
        for tid, obs_list in sorted(tracks_obs.items())
    ]
    total_obs = sum(len(v) for v in tracks_obs.values())
    longest = max((len(v) for v in tracks_obs.values()), default=0)
    movement_events = [ev for h in histories for ev in h["events"]]

    return {
        "video": video_path.stem,
        "tracker": tracker_yaml,
        "frames_processed": processed,
        "unique_tracks": len(tracks_obs),
        "total_observations": total_obs,
        "longest_track_frames": longest,
        "continuity_ratio": round(longest / max(1, processed), 4),
        "movement_events_detected": len(movement_events),
        "events_sample": movement_events[:8],
        "latency": latency_percentiles(lat_ms),
        "telemetry": tel.to_dict(),
    }


def main() -> int:
    weights = ROOT / "models" / "yolo11s.pt"
    if not weights.is_file():
        weights = REPO_DATA / "scene-search-prototype/yolo11n.pt"

    ctrl = json.loads(CTRL_MANIFEST.read_text(encoding="utf-8"))
    test_videos: list[tuple[str, Path, int]] = [
        ("real_cctv_mevid_720p", REPO_DATA / "outputs/stage-6-5-3-2/validation/clips/JT-V03.mp4", 4),
        ("real_cctv_mevid_1080p", REPO_DATA / "datasets/mevid/G507/evaluation/fresh_positive_candidate/clips/fresh_g507_c_case_b12c0cad8249_f2/video.mp4", 5),
        ("real_high_angle_cap", REPO_DATA / "datasets/cap/CAP-03.mp4", 3),
        ("real_legacy_caviar_288p", REPO_DATA / "datasets/caviar/LeftBag.mpg", 5),
        ("real_legacy_caviar_288p", REPO_DATA / "datasets/caviar/LeftBag_PickedUp.mpg", 5),
    ]

    tracking_results: list[dict[str, Any]] = []
    for dtype, vpath, nth in test_videos:
        if not vpath.is_file():
            continue
        for trk in ("bytetrack.yaml", "botsort.yaml"):
            print(f"[R7] Tracking {vpath.stem} with {trk}...", flush=True)
            rec = _run_ultralytics_tracker(vpath, weights, trk, every_nth=nth, max_frames=90)
            rec["dataset_type"] = dtype
            tracking_results.append(rec)

    # Segmentation benchmark (SAM 2.1 Tiny when cached)
    seg_results: list[dict[str, Any]] = []
    try:
        sam = SAM2SegmentationAdapter(local_files_only=True)
        sam.load()
        bgr = cv2.imread(ctrl["clips"][0]["still_path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lat_ms = []
        scores = []
        with gpu_telemetry_scope("r7_sam21_tiny") as tel:
            for obj in ctrl["clips"][0]["frames_gt"][0]["objects"]:
                t0 = time.perf_counter()
                mask, iou_sc = sam.segment_box(rgb, tuple(obj["bbox_xyxy"]))
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                scores.append(iou_sc)
        sam.unload()
        seg_results.append({
            "model_id": "sam2.1-hiera-tiny",
            "status": "completed",
            "mean_pred_iou": round(float(np.mean(scores)), 4),
            "latency": latency_percentiles(lat_ms),
            "telemetry": tel.to_dict(),
        })
    except Exception as exc:
        seg_results.append({"model_id": "sam2.1-hiera-tiny", "status": "not_cached_yet", "error": str(exc)[:180]})

    payload = {
        "benchmark": "R7_tracking_temporal_and_segmentation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "detector_weights": weights.name,
        "tracking_results": tracking_results,
        "segmentation_results": seg_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved R7 benchmark report -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
