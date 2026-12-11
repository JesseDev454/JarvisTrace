"""R3 Benchmark: Closed-vocab, Open-vocab, and SAHI Tiled Object Detection (Sections 5.1 & 5.2).

Evaluates all locally available detector candidates under identical inputs, telemetry,
and pixel-size stratification on BOTH controlled fine-grained stills (clean + distant low-light)
and real authorized CCTV frames (MEVID G507 & JT-V01..03).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from src.eval_lab.adapters.detectors import (
    DEFAULT_PORTABLE_PROMPTS,
    GroundingDINODetectorAdapter,
    OmDetTurboDetectorAdapter,
    OWLv2DetectorAdapter,
    SAHITiledDetectorWrapper,
    UltralyticsDetectorAdapter,
)
from src.eval_lab.metrics import compute_detection_metrics, latency_percentiles
from src.fine_grained.gpu_manager import gpu_telemetry_scope, release_gpu_memory

ROOT = Path(__file__).resolve().parents[1]
REPO_DATA = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval")
CTRL_MANIFEST = ROOT / "datasets_rd" / "controlled_fine_grained" / "controlled_manifest.json"
OUT_JSON = ROOT / "outputs" / "rd_benchmarks" / "r3_detectors.json"


def _load_controlled_eval_frames() -> tuple[list[tuple[str, str, np.ndarray]], list[dict[str, Any]]]:
    manifest = json.loads(CTRL_MANIFEST.read_text(encoding="utf-8"))
    images: list[tuple[str, str, np.ndarray]] = []
    gts: list[dict[str, Any]] = []
    for clip in manifest["clips"]:
        vid = clip["video_id"]
        cond = clip["condition"]
        # Use representative still frame matching the GT index
        frame_idx = 16 if "study_books" in vid else 0
        bgr = cv2.imread(clip["still_path"])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images.append((vid, cond, rgb))
        fgt = clip["frames_gt"][frame_idx]
        for obj in fgt["objects"]:
            gts.append({
                "image_id": vid,
                "condition": cond,
                "label": obj["label"],
                "aliases": obj.get("aliases", []),
                "bbox_xyxy": obj["bbox_xyxy"],
            })
    return images, gts


UNFAMILIAR_PORTABLE_PROMPTS: tuple[str, ...] = (
    "book", "notebook", "textbook", "charger", "wallet", "power bank", "earbud case",
)


def _load_real_cctv_probe_frames() -> list[tuple[str, np.ndarray]]:
    """Load representative real CCTV frames from G507, JT-V01..03, and CAP-03 for open-vocab speed & proposal coverage."""
    probes: list[tuple[str, Path, float]] = [
        ("g507_clip_c_16s", REPO_DATA / "datasets/mevid/G507/evaluation/fresh_positive_candidate/clips/fresh_g507_c_case_b12c0cad8249_f2/video.mp4", 16.0),
        ("jt_v01_20s", REPO_DATA / "outputs/stage-6-5-3-2/validation/clips/JT-V01.mp4", 20.0),
        ("jt_v02_14s", REPO_DATA / "outputs/stage-6-5-3-2/validation/clips/JT-V02.mp4", 14.0),
        ("jt_v03_10s", REPO_DATA / "outputs/stage-6-5-3-2/validation/clips/JT-V03.mp4", 10.0),
        ("cap_03_2s", REPO_DATA / "datasets/cap/CAP-03.mp4", 2.0),
    ]
    out: list[tuple[str, np.ndarray]] = []
    for name, path, sec in probes:
        if not path.is_file():
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, bgr = cap.read()
        cap.release()
        if ok and bgr is not None:
            out.append((name, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return out


def _build_candidates() -> list[tuple[str, Any, dict[str, Any]]]:
    candidates: list[tuple[str, Any, dict[str, Any]]] = []
    models_dir = ROOT / "models"

    def _add_ultra(mid: str, fname: str, fallback: Path | None, open_vocab: bool, imgsz: int = 640) -> None:
        p = models_dir / fname
        if not p.is_file() and fallback and fallback.is_file():
            p = fallback
        if p.is_file():
            candidates.append((
                mid,
                UltralyticsDetectorAdapter(mid, p, open_vocab=open_vocab, imgsz=imgsz),
                {"family": "ultralytics", "open_vocab": open_vocab, "imgsz": imgsz},
            ))

    _add_ultra("yolo11n-640", "yolo11n.pt", REPO_DATA / "scene-search-prototype/yolo11n.pt", False, 640)
    _add_ultra("yolo11s-640", "yolo11s.pt", None, False, 640)
    _add_ultra("yolo11s-960", "yolo11s.pt", None, False, 960)
    _add_ultra("yolo11m-640", "yolo11m.pt", REPO_DATA / "yolo11m.pt", False, 640)
    _add_ultra("yoloe-11s-seg", "yoloe-11s-seg.pt", None, True, 640)
    _add_ultra("yoloe-26s-seg", "yoloe-26s-seg.pt", None, True, 640)
    _add_ultra("yolov8s-worldv2", "yolov8s-worldv2.pt", None, True, 640)

    # SAHI tiled variant on YOLO11s
    p11s = models_dir / "yolo11s.pt"
    if p11s.is_file():
        base11s = UltralyticsDetectorAdapter("yolo11s", p11s, open_vocab=False, imgsz=640)
        candidates.append((
            "yolo11s+sahi_512",
            SAHITiledDetectorWrapper(base11s, tile_width=512, tile_height=512, overlap_ratio=0.22),
            {"family": "ultralytics+sahi", "open_vocab": False, "tiled": True},
        ))

    # HuggingFace open-vocabulary detectors (strictly offline local_files_only=True)
    for mid, factory in [
        ("grounding-dino-tiny", lambda: GroundingDINODetectorAdapter(local_files_only=True)),
        ("owlv2-base-patch16-ensemble", lambda: OWLv2DetectorAdapter(local_files_only=True)),
        ("omdet-turbo-swin-tiny", lambda: OmDetTurboDetectorAdapter(local_files_only=True)),
    ]:
        candidates.append((mid, factory(), {"family": "transformers_open_vocab", "open_vocab": True}))

    # Grounding DINO + SAHI tiled variant (tests small-object open-vocab lift!)
    candidates.append((
        "grounding-dino-tiny+sahi_640",
        SAHITiledDetectorWrapper(
            GroundingDINODetectorAdapter(local_files_only=True),
            tile_width=640, tile_height=480, overlap_ratio=0.20,
        ),
        {"family": "transformers_open_vocab+sahi", "open_vocab": True, "tiled": True},
    ))
    return candidates


def benchmark_detector(
    name: str,
    adapter: Any,
    meta: dict[str, Any],
    ctrl_images: list[tuple[str, str, np.ndarray]],
    ctrl_gts: list[dict[str, Any]],
    real_images: list[tuple[str, np.ndarray]],
) -> dict[str, Any]:
    print(f"[R3] Benchmarking {name}...", flush=True)
    release_gpu_memory()
    record: dict[str, Any] = {"model_id": name, **meta}
    try:
        # Warm load
        t_load0 = time.perf_counter()
        if hasattr(adapter, "load"):
            adapter.load()
        elif hasattr(adapter, "base") and hasattr(adapter.base, "load"):
            adapter.base.load()
        record["load_seconds"] = round(time.perf_counter() - t_load0, 3)

        # Cold first-pass inference latency (separate from warm passes)
        t_cold0 = time.perf_counter()
        _ = adapter.detect(ctrl_images[0][2], prompts=DEFAULT_PORTABLE_PROMPTS, conf_threshold=0.20)
        record["cold_first_infer_ms"] = round((time.perf_counter() - t_cold0) * 1000.0, 2)

        # Controlled fine-grained evaluation (warm)
        preds: list[dict[str, Any]] = []
        lat_ctrl_ms: list[float] = []
        with gpu_telemetry_scope(f"{name}_ctrl") as tel_ctrl:
            for vid, cond, rgb in ctrl_images:
                t0 = time.perf_counter()
                dets = adapter.detect(rgb, prompts=DEFAULT_PORTABLE_PROMPTS, conf_threshold=0.20)
                lat_ctrl_ms.append((time.perf_counter() - t0) * 1000.0)
                for d in dets:
                    preds.append({
                        "image_id": vid,
                        "label": d.label,
                        "confidence": d.confidence,
                        "bbox_xyxy": list(d.bbox_xyxy),
                    })

        # Unfamiliar non-COCO portable-object targeted prompt evaluation (books, notebooks, chargers, wallets, power banks, earbud cases)
        unfam_gts = [g for g in ctrl_gts if g["label"] in {"book", "notebook", "textbook", "charger", "wallet", "power bank", "earbud case"}]
        unfam_preds: list[dict[str, Any]] = []
        for vid, cond, rgb in ctrl_images:
            u_dets = adapter.detect(rgb, prompts=UNFAMILIAR_PORTABLE_PROMPTS, conf_threshold=0.18)
            for d in u_dets:
                unfam_preds.append({
                    "image_id": vid,
                    "label": d.label,
                    "confidence": d.confidence,
                    "bbox_xyxy": list(d.bbox_xyxy),
                })
        m_unfam_matched = compute_detection_metrics(unfam_preds, unfam_gts, iou_threshold=0.40, match_labels=True)
        m_unfam_loc = compute_detection_metrics(unfam_preds, unfam_gts, iou_threshold=0.40, match_labels=False)
        unfam_by_cat: dict[str, dict[str, Any]] = {}
        for cat in ("book", "notebook", "textbook", "charger", "wallet", "power bank", "earbud case"):
            c_gts = [g for g in unfam_gts if g["label"] == cat]
            if not c_gts:
                continue
            cm = compute_detection_metrics(unfam_preds, c_gts, iou_threshold=0.40, match_labels=True)
            cl = compute_detection_metrics(unfam_preds, c_gts, iou_threshold=0.40, match_labels=False)
            unfam_by_cat[cat] = {
                "gt_count": len(c_gts),
                "label_matched_tp": cm["tp"],
                "label_matched_recall": cm["recall"],
                "loc_agnostic_tp": cl["tp"],
                "loc_agnostic_recall": cl["recall"],
            }

        # Evaluate both label-matched and class-agnostic localization (important because COCO calls notebook/textbook "book")
        m_matched = compute_detection_metrics(preds, ctrl_gts, iou_threshold=0.45, match_labels=True)
        m_agnostic = compute_detection_metrics(preds, ctrl_gts, iou_threshold=0.45, match_labels=False)

        # Stratified by clean vs low-light distant
        distant_gts = [g for g in ctrl_gts if g["condition"] == "low_light_distant_blur_compressed"]
        distant_preds = [p for p in preds if p["image_id"] == "ctrl_03_lowlight_distant_blur"]
        m_distant = compute_detection_metrics(distant_preds, distant_gts, iou_threshold=0.40, match_labels=False)

        # Real CCTV probe frames (general + unfamiliar portable objects)
        real_lat_ms: list[float] = []
        real_summary: dict[str, Any] = {}
        with gpu_telemetry_scope(f"{name}_real") as tel_real:
            for rname, rgb in real_images:
                t0 = time.perf_counter()
                dets = adapter.detect(rgb, prompts=DEFAULT_PORTABLE_PROMPTS, conf_threshold=0.20)
                real_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                unfam_real_dets = adapter.detect(rgb, prompts=UNFAMILIAR_PORTABLE_PROMPTS, conf_threshold=0.22) if meta.get("open_vocab") else []
                real_summary[rname] = {
                    "count": len(dets),
                    "labels": sorted({d.label for d in dets}),
                    "top_dets": [d.to_dict() for d in sorted(dets, key=lambda x: -x.confidence)[:8]],
                    "unfamiliar_portable_count": len(unfam_real_dets),
                    "unfamiliar_portable_top": [d.to_dict() for d in sorted(unfam_real_dets, key=lambda x: -x.confidence)[:5]],
                }

        record["status"] = "completed"
        record["controlled_metrics_label_matched"] = m_matched
        record["controlled_metrics_localization_agnostic"] = m_agnostic
        record["controlled_unfamiliar_portable_metrics"] = {
            "gt_count": len(unfam_gts),
            "label_matched": m_unfam_matched,
            "localization_agnostic": m_unfam_loc,
            "by_category": unfam_by_cat,
        }
        record["controlled_lowlight_distant_metrics"] = m_distant
        record["controlled_latency"] = latency_percentiles(lat_ctrl_ms)
        record["real_cctv_latency"] = latency_percentiles(real_lat_ms)
        record["real_cctv_proposals"] = real_summary
        record["telemetry_controlled"] = tel_ctrl.to_dict()
        record["telemetry_real"] = tel_real.to_dict()
        print(
            f"  -> OK | F1(lbl)={m_matched['f1']:.3f} Recall(lbl)={m_matched['recall']:.3f} "
            f"Recall(loc)={m_agnostic['recall']:.3f} DistantRec={m_distant['recall']:.3f} "
            f"RealMean={record['real_cctv_latency']['mean_ms']:.1f}ms PeakVRAM={tel_real.peak_vram_allocated_mb:.0f}MiB",
            flush=True,
        )
    except Exception as exc:
        record["status"] = "skipped_or_unavailable"
        record["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  -> SKIP/ERR: {record['error'][:160]}", flush=True)
    finally:
        if hasattr(adapter, "unload"):
            adapter.unload()
        elif hasattr(adapter, "base") and hasattr(adapter.base, "unload"):
            adapter.base.unload()
        release_gpu_memory()
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="Optional subset of model IDs")
    args = parser.parse_args()

    ctrl_images, ctrl_gts = _load_controlled_eval_frames()
    real_images = _load_real_cctv_probe_frames()
    candidates = _build_candidates()
    if args.only:
        only = set(args.only)
        candidates = [c for c in candidates if c[0] in only]

    results = [benchmark_detector(name, adp, meta, ctrl_images, ctrl_gts, real_images) for name, adp, meta in candidates]

    payload = {
        "benchmark": "R3_object_detection_and_sahi",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "controlled_image_count": len(ctrl_images),
        "controlled_gt_boxes": len(ctrl_gts),
        "real_cctv_probe_count": len(real_images),
        "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved R3 benchmark report -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
