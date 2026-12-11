"""R5 Benchmark: Fine-Grained Attribute Extraction & OCR Accuracy (Sections 5.4 & 5.5).

Compares OpenCV HSV+Geometry, Qwen3-VL-2B-Instruct Structured Attributes, Florence-2 (when cached),
RapidOCR/PaddleOCR (original vs forensic CLAHE), and Qwen3-VL OCR on controlled fine-grained crops
covering clean close-ups AND low-light/blurred quality-gated observations.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from src.eval_lab.adapters.attributes_ocr import (
    Florence2AttributeAdapter,
    OpenCVAttributeAdapter,
    PaddleOCRWorkerAdapter,
    Qwen3VLAttributeAdapter,
    Qwen3VLOCRAdapter,
)
from src.eval_lab.metrics import character_error_rate, latency_percentiles
from src.eval_lab.quality import assess_observation_quality, enhance_for_ocr_forensic
from src.fine_grained.gpu_manager import gpu_telemetry_scope, release_gpu_memory

ROOT = Path(__file__).resolve().parents[1]
CTRL_MANIFEST = ROOT / "datasets_rd" / "controlled_fine_grained" / "controlled_manifest.json"
OUT_JSON = ROOT / "outputs" / "rd_benchmarks" / "r5_attributes_ocr.json"


def _load_crops() -> list[dict[str, Any]]:
    manifest = json.loads(CTRL_MANIFEST.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for clip in manifest["clips"]:
        vid = clip["video_id"]
        cond = clip["condition"]
        bgr = cv2.imread(clip["still_path"])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        fidx = 16 if "study_books" in vid else 0
        for obj in clip["frames_gt"][fidx]["objects"]:
            if obj["label"] == "chair":
                continue
            x1, y1, x2, y2 = [int(v) for v in obj["bbox_xyxy"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = rgb[y1:y2, x1:x2]
            qual = assess_observation_quality(crop)
            items.append({
                "object_id": obj["object_id"],
                "video_id": vid,
                "condition": cond,
                "label": obj["label"],
                "gt_attributes": obj.get("attributes", {}),
                "gt_ocr": obj.get("ocr_text", ""),
                "crop_rgb": crop,
                "quality": qual.to_dict(),
            })
    return items


def _eval_attr_adapter(name: str, adapter: Any, items: list[dict[str, Any]]) -> dict[str, Any]:
    print(f"[R5] Benchmarking Attribute Extractor: {name}...", flush=True)
    lat_ms: list[float] = []
    color_hits, color_total = 0, 0
    marking_hits, marking_total = 0, 0
    low_qual_abstained, low_qual_total = 0, 0
    details: list[dict[str, Any]] = []

    with gpu_telemetry_scope(f"r5_attr_{name}") as tel:
        for it in items:
            t0 = time.perf_counter()
            prof = adapter.extract(it["crop_rgb"], category_hint=it["label"], observation_id=it["object_id"])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            gt_col = str(it["gt_attributes"].get("color", "")).lower()
            is_low = it["condition"] == "low_light_distant_blur_compressed"

            color_ok = None
            if gt_col and not is_low:
                color_total += 1
                pred_cols = {prof.primary_color.lower()} | {c.lower() for c in prof.secondary_colors}
                # Treat silver/gray as equivalent for metallic laptop lids
                if gt_col == "silver":
                    color_ok = bool(pred_cols & {"silver", "gray", "grey", "white"})
                else:
                    color_ok = gt_col in pred_cols
                if color_ok:
                    color_hits += 1

            # Check distinctive markings/components on clean crops
            gt_mark = str(it["gt_attributes"].get("marking") or it["gt_attributes"].get("component") or it["gt_attributes"].get("pattern") or "").lower()
            marking_ok = None
            if gt_mark and gt_mark != "solid" and not is_low:
                marking_total += 1
                blob = " ".join([prof.pattern, prof.raw_description] + prof.components + prof.markings + prof.visible_text).lower()
                key_tokens = [tok for tok in gt_mark.split() if len(tok) >= 3]
                marking_ok = all(tok in blob for tok in key_tokens[:2]) if key_tokens else False
                if marking_ok:
                    marking_hits += 1

            if is_low:
                low_qual_total += 1
                if prof.quality_tier in {"low", "insufficient_detail"} or bool(prof.unknown_fields):
                    low_qual_abstained += 1

            details.append({
                "object_id": it["object_id"],
                "condition": it["condition"],
                "gt_color": gt_col,
                "pred_primary_color": prof.primary_color,
                "color_ok": color_ok,
                "gt_marking": gt_mark,
                "marking_ok": marking_ok,
                "profile": prof.to_dict(),
            })

    return {
        "model_id": name,
        "status": "completed",
        "clean_color_accuracy": round(color_hits / max(1, color_total), 4),
        "clean_marking_accuracy": round(marking_hits / max(1, marking_total), 4),
        "low_quality_uncertainty_flagged_rate": round(low_qual_abstained / max(1, low_qual_total), 4),
        "counts": {
            "color_hits": color_hits, "color_total": color_total,
            "marking_hits": marking_hits, "marking_total": marking_total,
        },
        "latency": latency_percentiles(lat_ms),
        "telemetry": tel.to_dict(),
        "details": details,
    }


def _eval_ocr_rapidocr(items: list[dict[str, Any]], enhanced: bool) -> dict[str, Any]:
    name = "rapidocr_ppocrv4_clahe" if enhanced else "rapidocr_ppocrv4_raw"
    print(f"[R5] Benchmarking OCR: {name}...", flush=True)
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:
        return {"model_id": name, "status": "not_installed", "error": str(exc)}

    engine = RapidOCR()
    lat_ms: list[float] = []
    cers: list[float] = []
    exact_hits, pos_total = 0, 0
    neg_hallucinations, neg_total = 0, 0
    rows: list[dict[str, Any]] = []

    for it in items:
        if it["condition"] == "low_light_distant_blur_compressed":
            continue
        crop = enhance_for_ocr_forensic(it["crop_rgb"]) if enhanced else it["crop_rgb"]
        t0 = time.perf_counter()
        res, _ = engine(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        pred_text = " ".join(r[1].strip() for r in (res or []) if r[1].strip())
        gt = it["gt_ocr"].strip()
        if gt:
            pos_total += 1
            cer = character_error_rate(pred_text, gt)
            cers.append(cer)
            exact = gt.lower() in pred_text.lower() or cer <= 0.12
            if exact:
                exact_hits += 1
        else:
            neg_total += 1
            if len(pred_text) >= 3:
                neg_hallucinations += 1
        rows.append({"object_id": it["object_id"], "gt_ocr": gt, "pred_ocr": pred_text})

    return {
        "model_id": name,
        "status": "completed",
        "mean_cer": round(float(np.mean(cers)), 4) if cers else None,
        "exact_or_near_exact_match": round(exact_hits / max(1, pos_total), 4),
        "positive_hits": exact_hits,
        "positive_total": pos_total,
        "non_text_false_ocr_rate": round(neg_hallucinations / max(1, neg_total), 4),
        "latency": latency_percentiles(lat_ms),
        "details": rows,
    }


def _eval_ocr_qwen(items: list[dict[str, Any]], qwen_attr: Qwen3VLAttributeAdapter) -> dict[str, Any]:
    print("[R5] Benchmarking OCR: qwen3-vl-2b-ocr...", flush=True)
    ocr = Qwen3VLOCRAdapter(qwen_attr)
    lat_ms: list[float] = []
    cers: list[float] = []
    exact_hits, pos_total = 0, 0
    neg_hallucinations, neg_total = 0, 0
    rows: list[dict[str, Any]] = []

    with gpu_telemetry_scope("r5_ocr_qwen3vl") as tel:
        for it in items:
            if it["condition"] == "low_light_distant_blur_compressed":
                continue
            t0 = time.perf_counter()
            spans = ocr.recognize(it["crop_rgb"], observation_id=it["object_id"])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_text = " ".join(s.text for s in spans).strip()
            gt = it["gt_ocr"].strip()
            if gt:
                pos_total += 1
                cer = character_error_rate(pred_text, gt)
                cers.append(cer)
                if gt.lower() in pred_text.lower() or cer <= 0.12:
                    exact_hits += 1
            else:
                neg_total += 1
                if len(pred_text) >= 3:
                    neg_hallucinations += 1
            rows.append({"object_id": it["object_id"], "gt_ocr": gt, "pred_ocr": pred_text})

    return {
        "model_id": ocr.model_id,
        "status": "completed",
        "mean_cer": round(float(np.mean(cers)), 4) if cers else None,
        "exact_or_near_exact_match": round(exact_hits / max(1, pos_total), 4),
        "positive_hits": exact_hits,
        "positive_total": pos_total,
        "non_text_false_ocr_rate": round(neg_hallucinations / max(1, neg_total), 4),
        "latency": latency_percentiles(lat_ms),
        "telemetry": tel.to_dict(),
        "details": rows,
    }


def main() -> int:
    items = _load_crops()
    attr_results: list[dict[str, Any]] = []
    ocr_results: list[dict[str, Any]] = []

    # 1. OpenCV deterministic attributes
    attr_results.append(_eval_attr_adapter("opencv-hsv-geometry-v1", OpenCVAttributeAdapter(), items))

    # 2. Qwen3-VL-2B-Instruct structured attributes + OCR (reuses single loaded checkpoint)
    qwen = Qwen3VLAttributeAdapter(local_files_only=True)
    try:
        attr_results.append(_eval_attr_adapter("qwen3-vl-2b-instruct", qwen, items))
        ocr_results.append(_eval_ocr_qwen(items, qwen))
    finally:
        qwen.unload()
        release_gpu_memory()

    # 3. Florence-2 (if cached)
    try:
        fl = Florence2AttributeAdapter(local_files_only=True)
        fl.load()
        attr_results.append(_eval_attr_adapter("florence-2-base", fl, items))
        fl.unload()
    except Exception as exc:
        attr_results.append({"model_id": "florence-2-base", "status": "not_cached_yet", "error": str(exc)[:180]})

    # 4. RapidOCR (PP-OCRv4) raw vs forensic CLAHE
    ocr_results.append(_eval_ocr_rapidocr(items, enhanced=False))
    ocr_results.append(_eval_ocr_rapidocr(items, enhanced=True))

    payload = {
        "benchmark": "R5_fine_grained_attributes_and_ocr",
        "dataset_type": "controlled_synthetic_engineering_fixture",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "crop_count": len(items),
        "attribute_results": attr_results,
        "ocr_results": ocr_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved R5 benchmark report -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
