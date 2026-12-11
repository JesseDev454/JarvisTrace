"""R6 Benchmark: Visual Appearance Embeddings & Local Feature Instance Matching (Section 5.6).

Evaluates same-category distractor discrimination (identical laptops differing only by red circular
sticker vs NASA sticker; red textbooks differing by cover design & title; black backpacks differing
by stripes & red zipper) across OpenCLIP, DINOv2-Small, OpenCV SIFT, OpenCV ORB, LightGlue+ALIKED,
and Hybrid Appearance + Geometric Verification.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.eval_lab.adapters.embeddings import OpenCLIPAdapter
from src.eval_lab.adapters.matching_seg_track import (
    DINOv2AppearanceAdapter,
    LightGlueALIKEDMatcher,
    OpenCVLocalMatcher,
)
from src.eval_lab.metrics import latency_percentiles
from src.fine_grained.gpu_manager import gpu_telemetry_scope, release_gpu_memory

ROOT = Path(__file__).resolve().parents[1]
CTRL_MANIFEST = ROOT / "datasets_rd" / "controlled_fine_grained" / "controlled_manifest.json"
OUT_JSON = ROOT / "outputs" / "rd_benchmarks" / "r6_instance_matching.json"


def _load_gallery_and_refs() -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    manifest = json.loads(CTRL_MANIFEST.read_text(encoding="utf-8"))
    refs: dict[str, np.ndarray] = {}
    for oid, rpath in manifest["reference_photos"].items():
        bgr = cv2.imread(rpath)
        if bgr is not None:
            refs[oid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    gallery: dict[str, dict[str, Any]] = {}
    for clip in manifest["clips"]:
        if clip["condition"] == "low_light_distant_blur_compressed":
            continue
        bgr = cv2.imread(clip["still_path"])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        fidx = 16 if "study_books" in clip["video_id"] else 0
        for obj in clip["frames_gt"][fidx]["objects"]:
            if obj["label"] == "chair":
                continue
            x1, y1, x2, y2 = [int(v) for v in obj["bbox_xyxy"]]
            crop = rgb[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
            gallery[obj["object_id"]] = {"label": obj["label"], "rgb": crop, "video_id": clip["video_id"]}
    return refs, gallery


HARD_DISTRACTOR_PAIRS: list[tuple[str, str]] = [
    ("laptop_red_sticker", "laptop_nasa_sticker"),
    ("laptop_nasa_sticker", "laptop_red_sticker"),
    ("laptop_red_sticker", "plain_silver_laptop"),
    ("textbook_algorithms", "textbook_os"),
    ("textbook_os", "textbook_algorithms"),
    ("backpack_stripes_redzip", "plain_black_backpack"),
    ("notebook_sen403", "green_notebook_bio101"),
]


def _eval_embedding_matcher(name: str, encode_fn, refs: dict[str, np.ndarray], gallery: dict[str, dict[str, Any]]) -> dict[str, Any]:
    print(f"[R6] Benchmarking Embedding Matcher: {name}...", flush=True)
    gal_ids = sorted(gallery.keys())
    gal_pils = [Image.fromarray(gallery[gid]["rgb"]) for gid in gal_ids]
    ref_ids = sorted(refs.keys())
    ref_pils = [Image.fromarray(refs[rid]) for rid in ref_ids]

    with gpu_telemetry_scope(f"r6_emb_{name}") as tel:
        t0 = time.perf_counter()
        gal_vecs = encode_fn(gal_pils)
        ref_vecs = encode_fn(ref_pils)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    gal_idx = {gid: i for i, gid in enumerate(gal_ids)}
    ref_idx = {rid: i for i, rid in enumerate(ref_ids)}

    top1_hits = 0
    margins: list[float] = []
    pair_details: list[dict[str, Any]] = []

    for rid in ref_ids:
        sims = gal_vecs @ ref_vecs[ref_idx[rid]]
        order = np.argsort(-sims)
        best_gid = gal_ids[int(order[0])]
        if best_gid == rid:
            top1_hits += 1
        true_sim = float(sims[gal_idx[rid]])
        best_other = max(float(sims[i]) for i, g in enumerate(gal_ids) if g != rid)
        margins.append(true_sim - best_other)

    hard_sep_ok = 0
    for true_id, dist_id in HARD_DISTRACTOR_PAIRS:
        if true_id not in ref_idx or dist_id not in gal_idx:
            continue
        s_true = float(np.dot(ref_vecs[ref_idx[true_id]], gal_vecs[gal_idx[true_id]]))
        s_dist = float(np.dot(ref_vecs[ref_idx[true_id]], gal_vecs[gal_idx[dist_id]]))
        ok = s_true > s_dist + 0.03
        if ok:
            hard_sep_ok += 1
        pair_details.append({
            "ref": true_id, "distractor": dist_id,
            "true_score": round(s_true, 4), "distractor_score": round(s_dist, 4),
            "margin": round(s_true - s_dist, 4), "separated": ok,
        })

    return {
        "model_id": name,
        "status": "completed",
        "top1_accuracy": round(top1_hits / max(1, len(ref_ids)), 4),
        "hard_distractor_discrimination_acc": round(hard_sep_ok / max(1, len(pair_details)), 4),
        "mean_top1_margin": round(float(np.mean(margins)), 4),
        "total_encode_ms": round(elapsed_ms, 2),
        "telemetry": tel.to_dict(),
        "hard_pairs": pair_details,
    }


def _eval_local_matcher(name: str, matcher: Any, refs: dict[str, np.ndarray], gallery: dict[str, dict[str, Any]]) -> dict[str, Any]:
    print(f"[R6] Benchmarking Local Feature Matcher: {name}...", flush=True)
    gal_ids = sorted(gallery.keys())
    ref_ids = sorted(refs.keys())
    lat_ms: list[float] = []
    top1_hits = 0
    hard_sep_ok = 0
    false_geom_merges = 0
    pair_details: list[dict[str, Any]] = []

    with gpu_telemetry_scope(f"r6_local_{name}") as tel:
        score_matrix: dict[tuple[str, str], dict[str, Any]] = {}
        for rid in ref_ids:
            best_g, best_s = None, -1.0
            for gid in gal_ids:
                res = matcher.match(refs[rid], gallery[gid]["rgb"])
                lat_ms.append(res.latency_ms)
                score_matrix[(rid, gid)] = res.to_dict()
                if res.score > best_s:
                    best_s = res.score
                    best_g = gid
            if best_g == rid:
                top1_hits += 1

        for true_id, dist_id in HARD_DISTRACTOR_PAIRS:
            if (true_id, true_id) not in score_matrix or (true_id, dist_id) not in score_matrix:
                continue
            r_true = score_matrix[(true_id, true_id)]
            r_dist = score_matrix[(true_id, dist_id)]
            ok = r_true["num_inliers"] > r_dist["num_inliers"] and r_true["score"] > r_dist["score"]
            if ok:
                hard_sep_ok += 1
            if r_dist["geometric_verified"]:
                false_geom_merges += 1
            pair_details.append({
                "ref": true_id, "distractor": dist_id,
                "true_inliers": r_true["num_inliers"], "distractor_inliers": r_dist["num_inliers"],
                "true_verified": r_true["geometric_verified"], "distractor_verified": r_dist["geometric_verified"],
                "separated": ok,
            })

    return {
        "model_id": name,
        "status": "completed",
        "top1_accuracy": round(top1_hits / max(1, len(ref_ids)), 4),
        "hard_distractor_discrimination_acc": round(hard_sep_ok / max(1, len(pair_details)), 4),
        "false_geometric_merges": false_geom_merges,
        "pair_latency": latency_percentiles(lat_ms),
        "telemetry": tel.to_dict(),
        "hard_pairs": pair_details,
    }


def main() -> int:
    refs, gallery = _load_gallery_and_refs()
    results: list[dict[str, Any]] = []

    # 1. OpenCLIP ViT-B-32 baseline appearance
    clip_adp = OpenCLIPAdapter("ViT-B-32", "laion2b_s34b_b79k")
    results.append(_eval_embedding_matcher("openclip-vit-b-32", clip_adp.encode_images, refs, gallery))
    clip_adp.unload()

    # 2. DINOv2-Small (when cached)
    try:
        dino = DINOv2AppearanceAdapter(local_files_only=True)
        dino.load()
        results.append(_eval_embedding_matcher("dinov2-small", dino.encode_crops, refs, gallery))
        dino.unload()
    except Exception as exc:
        results.append({"model_id": "dinov2-small", "status": "not_cached_yet", "error": str(exc)[:180]})

    # 3. OpenCV SIFT + RANSAC
    results.append(_eval_local_matcher("opencv-sift-ransac", OpenCVLocalMatcher("sift"), refs, gallery))

    # 4. OpenCV ORB + RANSAC
    results.append(_eval_local_matcher("opencv-orb-ransac", OpenCVLocalMatcher("orb"), refs, gallery))

    # 5. LightGlue + ALIKED (when installed & weights cached)
    try:
        lg = LightGlueALIKEDMatcher()
        lg.load()
        results.append(_eval_local_matcher("lightglue-aliked-ransac", lg, refs, gallery))
        lg.unload()
    except Exception as exc:
        results.append({"model_id": "lightglue-aliked-ransac", "status": "unavailable_or_downloading", "error": str(exc)[:180]})

    payload = {
        "benchmark": "R6_appearance_and_instance_matching",
        "dataset_type": "controlled_synthetic_engineering_fixture",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reference_count": len(refs),
        "gallery_count": len(gallery),
        "hard_distractor_pair_count": len(HARD_DISTRACTOR_PAIRS),
        "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved R6 benchmark report -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
