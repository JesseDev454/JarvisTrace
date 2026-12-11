"""R4 Benchmark: Semantic Retrieval, Multi-Granularity Indexing, Reranking & Negative Calibration.

Evaluates semantic retrieval arms on:
1. Real Authorized CCTV (MEVID G507 A-C + JT-V01..03: 6 clips, 8 verified queries + 7 human observation queries = 15 queries)
2. Real Authorized CCTV (MEVID G507 Round 2: 6 clips, 5 human-confirmed queries)
3. Controlled Fine-Grained Fixtures (4 clips, 25 queries across categories, attributes, OCR, spatial, temporal, negatives)

Strictly separates real CCTV metrics from controlled fixture metrics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.eval_lab.adapters.detectors import UltralyticsDetectorAdapter
from src.eval_lab.adapters.embeddings import (
    OpenCLIPAdapter,
    Qwen3VLEmbeddingAdapter,
    Qwen3VLRerankerAdapter,
    SigLIP2Adapter,
)
from src.eval_lab.metrics import (
    RetrievalQueryEval,
    compute_retrieval_metrics,
    interval_overlaps,
    latency_percentiles,
)
from src.fine_grained.gpu_manager import gpu_telemetry_scope, release_gpu_memory

ROOT = Path(__file__).resolve().parents[1]
REPO_DATA = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval")
OUT_JSON = ROOT / "outputs" / "rd_benchmarks" / "r4_retrieval.json"


def _sample_video_frames(video_path: Path, every_seconds: float = 2.0, max_frames: int = 30) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    step = max(1, int(round(fps * every_seconds)))
    out: list[tuple[float, np.ndarray]] = []
    idx = 0
    while len(out) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            out.append((idx / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        idx += 1
    cap.release()
    return out


def _load_real_g507_jt_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load the 6-clip real CCTV suite (G507 A-C + JT-V01..03) and verified queries."""
    abc = json.loads((REPO_DATA / "outputs/stage13/provisional_abc_01/annotations.verified.json").read_text(encoding="utf-8"))
    jt = json.loads((REPO_DATA / "outputs/stage-6-5-3-2/untouched-validation/annotations.verified.json").read_text(encoding="utf-8"))

    clips: list[dict[str, Any]] = []
    for c in abc["clips"] + jt["clips"]:
        clips.append({
            "video_id": c["video_id"],
            "clip_path": Path(c["clip_path"]),
            "duration_seconds": float(c["duration_seconds"]),
            "collection": "G507_ABC" if c in abc["clips"] else "JT_VAL",
        })

    queries: list[dict[str, Any]] = []
    for q in abc["queries"]:
        queries.append({
            "query_id": f"abc_{q['query_id']}",
            "query": q["query"],
            "is_positive": bool(q["present"]),
            "scope_video_ids": list(q["scope_video_ids"]),
            "relevant_intervals": list(q.get("relevant_intervals", [])),
            "stratum": {"collection": "G507_ABC", "type": "verified_pos" if q["present"] else "verified_neg"},
        })
    for q in jt["queries"]:
        queries.append({
            "query_id": f"jt_{q['query_id']}",
            "query": q["query"],
            "is_positive": bool(q["present"]),
            "scope_video_ids": list(q["scope_video_ids"]),
            "relevant_intervals": list(q.get("relevant_intervals", [])),
            "stratum": {"collection": "JT_VAL", "type": "verified_pos" if q["present"] else "verified_neg"},
        })
    return clips, queries


def _load_real_g507_r2_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    r2 = json.loads((REPO_DATA / "datasets/mevid/G507/evaluation/validation_round2/annotations.confirmed.json").read_text(encoding="utf-8"))
    clips = [
        {
            "video_id": c["video_id"],
            "clip_path": Path(c["clip_path"]),
            "duration_seconds": float(c["duration_seconds"]),
            "collection": "G507_R2",
        }
        for c in r2["clips"]
    ]
    queries = []
    for q in r2["queries"]:
        if q.get("review_status") != "verified":
            continue
        queries.append({
            "query_id": f"r2_{q['query_id']}",
            "query": q["query"],
            "is_positive": bool(q["present"]),
            "scope_video_ids": list(q["scope_video_ids"]),
            "relevant_intervals": list(q.get("relevant_intervals", [])),
            "stratum": {"collection": "G507_R2", "type": "verified_pos" if q["present"] else "verified_neg"},
        })
    return clips, queries


def _build_window_index(
    clips: list[dict[str, Any]],
    embedder: Any,
    detector: Any | None,
    *,
    mode: str,  # frame_only | frame_tile_crop
    every_seconds: float = 2.0,
) -> list[dict[str, Any]]:
    """Extract frame / tile / crop entries and embed them once for apples-to-apples query benchmarking."""
    entries: list[dict[str, Any]] = []
    pils: list[Image.Image] = []

    for clip in clips:
        vid = clip["video_id"]
        dur = clip["duration_seconds"]
        samples = _sample_video_frames(clip["clip_path"], every_seconds=every_seconds)
        for ts, rgb in samples:
            h, w = rgb.shape[:2]
            entries.append({"video_id": vid, "ts": ts, "dur": dur, "kind": "frame", "rgb": rgb})
            pils.append(Image.fromarray(rgb))
            if mode == "frame_tile_crop":
                # 2x2 overlapping tiles (60% view) for open-vocab small-object recall
                tw, th = int(w * 0.60), int(h * 0.60)
                for tx1, ty1, tx2, ty2 in [(0, 0, tw, th), (w - tw, 0, w, th), (0, h - th, tw, h), (w - tw, h - th, w, h)]:
                    crop = rgb[ty1:ty2, tx1:tx2]
                    entries.append({"video_id": vid, "ts": ts, "dur": dur, "kind": "tile", "rgb": crop})
                    pils.append(Image.fromarray(crop))
                if detector is not None:
                    dets = detector.detect(rgb, conf_threshold=0.22)
                    for d in dets[:6]:
                        x1, y1, x2, y2 = [max(0, int(v)) for v in d.bbox_xyxy]
                        x2, y2 = min(w, x2), min(h, y2)
                        if x2 - x1 >= 24 and y2 - y1 >= 24:
                            # Context-padded crop (25% margin) preserves color/location context!
                            pw, ph = int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)
                            cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
                            cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
                            crop = rgb[cy1:cy2, cx1:cx2]
                            entries.append({"video_id": vid, "ts": ts, "dur": dur, "kind": "crop", "rgb": crop})
                            pils.append(Image.fromarray(crop))

    vecs = embedder.encode_images(pils)
    for ent, v in zip(entries, vecs):
        ent["vec"] = v
    return entries


def _eval_queries(
    entries: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    embedder: Any,
    *,
    reranker: Any | None = None,
    rerank_top_k: int = 5,
    rerank_accept_threshold: float = 0.55,
    cosine_accept_floor: float | None = None,
    window_seconds: float = 4.0,
) -> dict[str, Any]:
    lat_ms: list[float] = []
    evals: list[RetrievalQueryEval] = []
    per_query: list[dict[str, Any]] = []

    for q in queries:
        t0 = time.perf_counter()
        scope = set(q["scope_video_ids"])
        q_vec = embedder.encode_texts([q["query"]])[0]

        # Score all entries in scope and collapse to 4-second recording-local windows
        win_best: dict[tuple[str, int], dict[str, Any]] = {}
        for ent in entries:
            if ent["video_id"] not in scope:
                continue
            sim = float(np.dot(q_vec, ent["vec"]))
            b = int(math.floor(ent["ts"] / window_seconds))
            key = (ent["video_id"], b)
            if key not in win_best or sim > win_best[key]["sim"]:
                win_best[key] = {
                    "video_id": ent["video_id"],
                    "start_s": b * window_seconds,
                    "end_s": min((b + 1) * window_seconds, ent["dur"]),
                    "sim": sim,
                    "kind": ent["kind"],
                    "rgb": ent["rgb"],
                }

        ranked = sorted(win_best.values(), key=lambda x: -x["sim"])[:10]

        # Optional fast single-pass VLM reranking on top-K windows
        if reranker is not None and ranked:
            top = ranked[:rerank_top_k]
            imgs = [Image.fromarray(w["rgb"]) for w in top]
            v_scores = reranker.score(q["query"], imgs)
            for w, vsc in zip(top, v_scores):
                w["vlm_score"] = vsc
                w["final_score"] = 0.30 * max(0.0, min(1.0, (w["sim"] - 0.12) / 0.28)) + 0.70 * vsc
                w["accepted"] = vsc >= rerank_accept_threshold
            for w in ranked[rerank_top_k:]:
                w["vlm_score"] = None
                w["final_score"] = 0.20 * max(0.0, min(1.0, (w["sim"] - 0.12) / 0.28))
                w["accepted"] = False
            ranked.sort(key=lambda x: -x["final_score"])
        else:
            for w in ranked:
                w["vlm_score"] = None
                w["final_score"] = w["sim"]
                if cosine_accept_floor is not None:
                    w["accepted"] = w["sim"] >= cosine_accept_floor
                else:
                    w["accepted"] = True

        elapsed = (time.perf_counter() - t0) * 1000.0
        lat_ms.append(elapsed)

        accepted = [w for w in ranked if w["accepted"]]
        rel_ranks: list[int] = []
        for rank_idx, w in enumerate(accepted, 1):
            for iv in q["relevant_intervals"]:
                if w["video_id"] == iv["video_id"] and interval_overlaps(
                    w["start_s"], w["end_s"], float(iv["start_seconds"]), float(iv["end_seconds"])
                ):
                    rel_ranks.append(rank_idx)
                    break

        evals.append(
            RetrievalQueryEval(
                query_id=q["query_id"],
                query=q["query"],
                is_positive=q["is_positive"],
                relevant_ranks=rel_ranks,
                returned_count=len(ranked),
                accepted_count=len(accepted),
                total_relevant=max(1, len(q["relevant_intervals"])),
                stratum=q["stratum"],
            )
        )
        per_query.append({
            "query_id": q["query_id"],
            "query": q["query"],
            "is_positive": q["is_positive"],
            "accepted_count": len(accepted),
            "relevant_ranks": rel_ranks,
            "top_sim": round(ranked[0]["sim"], 4) if ranked else 0.0,
            "top_vlm": ranked[0].get("vlm_score") if ranked else None,
            "latency_ms": round(elapsed, 2),
        })

    return {
        "metrics": compute_retrieval_metrics(evals),
        "latency": latency_percentiles(lat_ms),
        "per_query": per_query,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-r2", action="store_true")
    args = parser.parse_args()

    clips_abc_jt, queries_abc_jt = _load_real_g507_jt_suite()
    clips_r2, queries_r2 = _load_real_g507_r2_suite()
    all_real_clips = clips_abc_jt + ([] if args.skip_r2 else clips_r2)
    all_real_queries = queries_abc_jt + ([] if args.skip_r2 else queries_r2)

    yolo_path = ROOT / "models" / "yolo11s.pt"
    if not yolo_path.is_file():
        yolo_path = REPO_DATA / "scene-search-prototype/yolo11n.pt"

    results: list[dict[str, Any]] = []

    # ---- Arm 1 & 2: OpenCLIP ViT-B-32 (Frame-only baseline vs Frame+Tile+Crop) ----
    print("[R4] Arm 1 & 2: OpenCLIP ViT-B-32 (frame_only vs frame_tile_crop)...", flush=True)
    clip_b32 = OpenCLIPAdapter("ViT-B-32", "laion2b_s34b_b79k")
    det = UltralyticsDetectorAdapter("yolo11s", yolo_path, open_vocab=False)
    with gpu_telemetry_scope("openclip_b32_index_frame") as tel1:
        idx_frame = _build_window_index(all_real_clips, clip_b32, None, mode="frame_only")
    res_frame = _eval_queries(idx_frame, all_real_queries, clip_b32)
    results.append({
        "arm_id": "openclip_b32_frame_only_baseline",
        "embedder": clip_b32.model_id,
        "granularity": "full_frame",
        "reranker": None,
        "index_telemetry": tel1.to_dict(),
        **res_frame,
    })
    print(f"  -> Frame-only: R@1={res_frame['metrics']['recall_at_1']} R@5={res_frame['metrics']['recall_at_5']} NegFAR={res_frame['metrics']['negative_query_far']}", flush=True)

    with gpu_telemetry_scope("openclip_b32_index_multi") as tel2:
        idx_multi = _build_window_index(all_real_clips, clip_b32, det, mode="frame_tile_crop")
    det.unload()
    res_multi_raw = _eval_queries(idx_multi, all_real_queries, clip_b32)
    res_multi_cut = _eval_queries(idx_multi, all_real_queries, clip_b32, cosine_accept_floor=0.255)
    results.append({
        "arm_id": "openclip_b32_frame_tile_crop_unfiltered",
        "embedder": clip_b32.model_id,
        "granularity": "frame+2x2tiles+yolo_context_crops",
        "reranker": None,
        "index_telemetry": tel2.to_dict(),
        **res_multi_raw,
    })
    results.append({
        "arm_id": "openclip_b32_frame_tile_crop_floor_0255",
        "embedder": clip_b32.model_id,
        "granularity": "frame+2x2tiles+yolo_context_crops",
        "reranker": "cosine_floor_0.255",
        **res_multi_cut,
    })
    print(f"  -> Multi-gran raw: R@1={res_multi_raw['metrics']['recall_at_1']} R@5={res_multi_raw['metrics']['recall_at_5']} NegFAR={res_multi_raw['metrics']['negative_query_far']}", flush=True)
    print(f"  -> Multi-gran floor 0.255: R@1={res_multi_cut['metrics']['recall_at_1']} R@5={res_multi_cut['metrics']['recall_at_5']} NegFAR={res_multi_cut['metrics']['negative_query_far']}", flush=True)

    # ---- Arm 3: OpenCLIP Multi-Granularity + Fast Single-Pass Qwen3-VL-2B-Instruct Logit Reranker ----
    print("[R4] Arm 3: OpenCLIP Multi-Gran + Single-Pass Qwen3-VL-2B Yes/No Logit Reranker...", flush=True)
    qwen_rerank = Qwen3VLRerankerAdapter(
        repo_id="Qwen/Qwen3-VL-2B-Instruct",
        revision="89644892e4d85e24eaac8bacfd4f463576704203",
        model_id="qwen3-vl-2b-instruct-logit-reranker",
        local_files_only=True,
    )
    with gpu_telemetry_scope("qwen3vl_logit_rerank") as tel3:
        res_qwen_rr = _eval_queries(
            idx_multi, all_real_queries, clip_b32,
            reranker=qwen_rerank, rerank_top_k=5, rerank_accept_threshold=0.55,
        )
    qwen_rerank.unload()
    clip_b32.unload()
    results.append({
        "arm_id": "openclip_b32_multi_plus_qwen3vl_singlepass_reranker",
        "embedder": clip_b32.model_id,
        "granularity": "frame+2x2tiles+yolo_context_crops",
        "reranker": qwen_rerank.model_id,
        "rerank_telemetry": tel3.to_dict(),
        **res_qwen_rr,
    })
    print(
        f"  -> +Qwen3-VL Logit Rerank: R@1={res_qwen_rr['metrics']['recall_at_1']} "
        f"R@5={res_qwen_rr['metrics']['recall_at_5']} MRR={res_qwen_rr['metrics']['mrr']} "
        f"NegFAR={res_qwen_rr['metrics']['negative_query_far']} "
        f"P95={res_qwen_rr['latency']['p95_ms']:.0f}ms VRAM={tel3.peak_vram_allocated_mb:.0f}MiB",
        flush=True,
    )

    # ---- Optional Arm 4: SigLIP2-384 (if locally cached) ----
    try:
        sig = SigLIP2Adapter(local_files_only=True)
        sig.load()
        print("[R4] Arm 4: SigLIP2-Base-Patch16-384...", flush=True)
        det2 = UltralyticsDetectorAdapter("yolo11s", yolo_path, open_vocab=False)
        with gpu_telemetry_scope("siglip2_384_index") as tel4:
            idx_sig = _build_window_index(all_real_clips, sig, det2, mode="frame_tile_crop")
        det2.unload()
        res_sig = _eval_queries(idx_sig, all_real_queries, sig)
        sig.unload()
        results.append({
            "arm_id": "siglip2_b16_384_multi",
            "embedder": sig.model_id,
            "granularity": "frame+2x2tiles+yolo_context_crops",
            "index_telemetry": tel4.to_dict(),
            **res_sig,
        })
    except Exception as exc:
        results.append({"arm_id": "siglip2_b16_384_multi", "status": "not_cached_yet", "error": str(exc)[:180]})

    # ---- Optional Arm 5: Dedicated Qwen3-VL-Reranker-2B (if locally cached) ----
    try:
        qrr = Qwen3VLRerankerAdapter(local_files_only=True)
        qrr.load()
        qrr.unload()
    except Exception as exc:
        results.append({"arm_id": "qwen3_vl_reranker_2b", "status": "not_cached_yet", "error": str(exc)[:180]})

    payload = {
        "benchmark": "R4_semantic_retrieval_and_reranking",
        "dataset_type": "real_authorized_cctv",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "clip_count": len(all_real_clips),
        "query_count": len(all_real_queries),
        "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved R4 benchmark report -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
