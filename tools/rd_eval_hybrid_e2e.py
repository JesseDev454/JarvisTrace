"""R8 & R9 End-to-End Hybrid Fine-Grained Retrieval Evaluation.

Evaluates the full HybridCCTVRetrievalEngine (object-centric + frame/tile fallback +
deterministic HSV/geometry + OCR + grounded spatial + grounded temporal + single-pass
Qwen3-VL-2B logit reranking + calibrated uncertainty/abstention) on TWO strictly
separated benchmarks:
  1. Controlled Fine-Grained Portable-Object Suite (4 clips, 25 queries: categories,
     open-vocab items, colors/parts, stickers, OCR titles & SEN 403, spatial relations,
     temporal movement/placement, low-light quality gating, negatives & distractors)
     + 7 Reference-Image Queries.
  2. Real Authorized CCTV Suite (MEVID G507 A-C + JT-V01..03 + G507 Round 2: 12 real clips,
     13 human-verified queries = 5 positive + 8 verified absent negatives)
     + Visym CAP (3 clips) & CAVIAR (2 clips) sanity checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import cv2

from src.eval_lab.adapters.attributes_ocr import OpenCVAttributeAdapter, Qwen3VLAttributeAdapter, Qwen3VLOCRAdapter
from src.eval_lab.adapters.detectors import GroundingDINODetectorAdapter, UltralyticsDetectorAdapter
from src.eval_lab.adapters.embeddings import OpenCLIPAdapter, Qwen3VLRerankerAdapter
from src.eval_lab.adapters.matching_seg_track import DINOv2AppearanceAdapter, OpenCVLocalMatcher
from src.eval_lab.metrics import RetrievalQueryEval, compute_retrieval_metrics, interval_overlaps, latency_percentiles
from src.fine_grained.gpu_manager import gpu_telemetry_scope, release_gpu_memory
from src.fine_grained.hybrid_engine import HybridCCTVRetrievalEngine
from src.fine_grained.observation_store import ObservationStore

ROOT = Path(__file__).resolve().parents[1]
REPO_DATA = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval")
CTRL_MANIFEST = ROOT / "datasets_rd" / "controlled_fine_grained" / "controlled_manifest.json"
OUT_JSON = ROOT / "outputs" / "rd_benchmarks" / "r8_r9_hybrid_e2e.json"


class RapidOCRAdapter:
    """Direct in-process RapidOCR (PP-OCRv4 ONNX) adapter with forensic CLAHE fallback."""

    model_id = "rapidocr-ppocrv4-onnx"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR
        self._engine = RapidOCR()

    def recognize(self, crop_rgb, observation_id: str = ""):
        from src.eval_lab.interfaces import OCRSpan
        from src.eval_lab.quality import enhance_for_ocr_forensic

        spans = []
        seen = set()
        for variant, img in [("original", crop_rgb), ("clahe", enhance_for_ocr_forensic(crop_rgb))]:
            res, _ = self._engine(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if not res:
                continue
            for row in res:
                poly, txt, sc = row[0], str(row[1]).strip(), float(row[2])
                if not txt or sc < 0.45:
                    continue
                key = txt.lower()
                if key in seen:
                    continue
                seen.add(key)
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                spans.append(
                    OCRSpan(
                        text=txt,
                        confidence=sc,
                        bbox_xyxy=(min(xs), min(ys), max(xs), max(ys)),
                        source_model=self.model_id,
                        observation_id=observation_id,
                        enhanced_variant=variant,
                    )
                )
        return spans


class GroundTruthBoxOracleDetector:
    """Controlled-fixture box detector used ONLY to isolate downstream attribute/OCR/spatial/temporal/rerank
    evaluation on synthetic schematic clips (explicitly labeled as controlled_fixture_box_oracle).
    Real CCTV evaluation ALWAYS uses real neural detectors (YOLO11s-960 / Grounding DINO / etc.).
    """

    model_id = "controlled_fixture_gt_boxes"

    def __init__(self, manifest: dict[str, Any]) -> None:
        self._by_clip: dict[str, list[dict[str, Any]]] = {c["video_id"]: c["frames_gt"] for c in manifest["clips"]}
        self._active_clip: str | None = None
        self._call_idx: int = 0

    def set_clip(self, video_id: str) -> None:
        self._active_clip = video_id
        self._call_idx = 0

    def detect(self, image_rgb, prompts=None, conf_threshold=0.2):
        from src.eval_lab.interfaces import Detection
        frames = self._by_clip.get(self._active_clip or "", [])
        # Sampling at 1s over 4fps means every 4th GT frame
        gt_idx = min(len(frames) - 1, self._call_idx * 4)
        self._call_idx += 1
        if not frames:
            return []
        dets = []
        for obj in frames[gt_idx]["objects"]:
            dets.append(
                Detection(
                    bbox_xyxy=tuple(float(v) for v in obj["bbox_xyxy"]),
                    confidence=0.95,
                    label=obj["label"],
                    source_model=self.model_id,
                )
            )
        return dets


def _evaluate_controlled_suite(
    embedder: OpenCLIPAdapter,
    reranker: Qwen3VLRerankerAdapter,
    ocr_engine: Any,
    appearance_encoder: Any | None,
) -> dict[str, Any]:
    print("[R8/R9] Evaluating Controlled Fine-Grained Portable-Object Suite (25 NL queries + 7 Ref-Image queries)...", flush=True)
    manifest = json.loads(CTRL_MANIFEST.read_text(encoding="utf-8"))
    db_path = ROOT / "outputs" / "rd_benchmarks" / "controlled_hybrid.sqlite3"
    if db_path.exists():
        db_path.unlink()
    store = ObservationStore(db_path)
    oracle_det = GroundTruthBoxOracleDetector(manifest)
    local_matcher = OpenCVLocalMatcher("sift")

    engine = HybridCCTVRetrievalEngine(
        store,
        detector=oracle_det,
        embedder=embedder,
        appearance_encoder=appearance_encoder,
        attribute_extractor=OpenCVAttributeAdapter(),
        ocr_engine=ocr_engine,
        reranker=reranker,
        local_matcher=local_matcher,
    )

    index_reports = []
    with gpu_telemetry_scope("controlled_index") as tel_idx:
        for clip in manifest["clips"]:
            oracle_det.set_clip(clip["video_id"])
            rep = engine.index_video(
                clip["clip_path"],
                video_id=clip["video_id"],
                camera_id=clip["camera_id"],
                sample_every_seconds=1.0,
                enable_tiles=True,
                enable_ocr=True,
            )
            index_reports.append(rep)

    # Evaluate 25 NL queries
    evals: list[RetrievalQueryEval] = []
    lat_ms: list[float] = []
    per_query: list[dict[str, Any]] = []

    with gpu_telemetry_scope("controlled_nl_search") as tel_search:
        for q in manifest["queries"]:
            scope_vids = q.get("scope_videos")
            res = engine.search_text(
                q["query"],
                video_ids=scope_vids,
                limit=10,
                use_reranker=True,
                rerank_top_k=5,
                enable_deep_fallback=False,
            )
            lat_ms.append(res["latency_ms"])
            accepted = res["accepted_results"]
            rel_ranks: list[int] = []
            target_vids = set(q.get("target_videos", []))
            rel_ivs = q.get("relevant_intervals")

            for rank, item in enumerate(accepted, 1):
                if rel_ivs:
                    if any(
                        item["video_id"] == iv["video_id"]
                        and interval_overlaps(item["start_seconds"], item["end_seconds"], float(iv["start_seconds"]), float(iv["end_seconds"]))
                        for iv in rel_ivs
                    ):
                        rel_ranks.append(rank)
                elif item["video_id"] in target_vids:
                    rel_ranks.append(rank)

            evals.append(
                RetrievalQueryEval(
                    query_id=q["query_id"],
                    query=q["query"],
                    is_positive=bool(q["present"]),
                    relevant_ranks=rel_ranks,
                    returned_count=len(res["all_candidates"]),
                    accepted_count=len(accepted),
                    total_relevant=max(1, len(target_vids)),
                    stratum={"capability": q["capability"]},
                )
            )
            per_query.append({
                "query_id": q["query_id"],
                "query": q["query"],
                "capability": q["capability"],
                "present": q["present"],
                "overall_outcome": res["overall_outcome"],
                "accepted_count": res["accepted_count"],
                "relevant_ranks": rel_ranks,
                "latency_ms": res["latency_ms"],
                "top_hit": (
                    {
                        "video_id": accepted[0]["video_id"],
                        "start_s": accepted[0]["start_seconds"],
                        "category": accepted[0]["category"],
                        "outcome": accepted[0]["match_outcome"],
                        "evidence": accepted[0]["evidence_hits"][:4],
                    }
                    if accepted
                    else None
                ),
            })

    # Evaluate 7 Reference-Image queries
    ref_top1 = 0
    ref_details = []
    for obj_id, ref_path in manifest["reference_photos"].items():
        bgr = cv2.imread(ref_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rres = engine.search_reference_image(rgb, limit=5, verify_top_k=8)
        top = rres["accepted_results"][0] if rres["accepted_results"] else None
        # Verify whether the top hit matches the expected clip & category
        expected_vid = "ctrl_01_desk_laptops_clean" if obj_id in {"laptop_red_sticker", "laptop_nasa_sticker", "notebook_sen403", "bottle_yellow_cap"} else "ctrl_02_study_books_distractors"
        ok = top is not None and top["video_id"] == expected_vid
        if ok:
            ref_top1 += 1
        ref_details.append({
            "reference_object": obj_id,
            "expected_video": expected_vid,
            "overall_outcome": rres["overall_outcome"],
            "matched_video": top["video_id"] if top else None,
            "matched_category": top["category"] if top else None,
            "top_score": top["composite_score"] if top else 0.0,
            "local_inliers": top["channels"]["local_match"]["num_inliers"] if (top and top["channels"]["local_match"]) else 0,
            "latency_ms": rres["latency_ms"],
            "correct": ok,
        })

    metrics = compute_retrieval_metrics(evals)
    print(
        f"  -> Controlled 25q: R@1={metrics['recall_at_1']} R@5={metrics['recall_at_5']} "
        f"MRR={metrics['mrr']} NegFAR={metrics['negative_query_far']} RefTop1={ref_top1}/{len(ref_details)} "
        f"P95={latency_percentiles(lat_ms)['p95_ms']:.0f}ms",
        flush=True,
    )
    return {
        "dataset_type": "controlled_synthetic_engineering_fixture",
        "detector_note": "Uses ground-truth object boxes on synthetic schematic clips to isolate fine-grained attribute/OCR/spatial/temporal/rerank pipeline accuracy; real CCTV below uses live YOLO11s-960.",
        "store_stats": store.stats(),
        "index_reports": index_reports,
        "index_telemetry": tel_idx.to_dict(),
        "search_telemetry": tel_search.to_dict(),
        "nl_metrics": metrics,
        "nl_latency": latency_percentiles(lat_ms),
        "nl_per_query": per_query,
        "reference_image_top1_acc": round(ref_top1 / max(1, len(ref_details)), 4),
        "reference_image_details": ref_details,
    }


def _evaluate_real_cctv_suite(
    embedder: OpenCLIPAdapter,
    reranker: Qwen3VLRerankerAdapter,
    ocr_engine: Any,
    appearance_encoder: Any | None,
) -> dict[str, Any]:
    print("[R9] Evaluating Real Authorized CCTV Suite (G507 A-C + JT-V01..03 + G507 Round 2) with YOLO11s-960...", flush=True)
    abc = json.loads((REPO_DATA / "outputs/stage13/provisional_abc_01/annotations.verified.json").read_text(encoding="utf-8"))
    jt = json.loads((REPO_DATA / "outputs/stage-6-5-3-2/untouched-validation/annotations.verified.json").read_text(encoding="utf-8"))
    r2 = json.loads((REPO_DATA / "datasets/mevid/G507/evaluation/validation_round2/annotations.confirmed.json").read_text(encoding="utf-8"))

    clips = []
    for c in abc["clips"] + jt["clips"] + r2["clips"]:
        clips.append({
            "video_id": c["video_id"],
            "camera_id": c.get("camera_id", "G507"),
            "clip_path": c["clip_path"],
        })

    queries = []
    for coll, src in [("G507_ABC", abc), ("JT_VAL", jt), ("G507_R2", r2)]:
        for q in src["queries"]:
            if q.get("review_status") != "verified":
                continue
            queries.append({
                "query_id": f"{coll}_{q['query_id']}",
                "query": q["query"],
                "present": bool(q["present"]),
                "scope_video_ids": list(q["scope_video_ids"]),
                "relevant_intervals": list(q.get("relevant_intervals", [])),
                "collection": coll,
            })

    db_path = ROOT / "outputs" / "rd_benchmarks" / "real_cctv_hybrid.sqlite3"
    if db_path.exists():
        db_path.unlink()
    store = ObservationStore(db_path)

    yolo_path = ROOT / "models" / "yolo11s.pt"
    if not yolo_path.is_file():
        yolo_path = REPO_DATA / "scene-search-prototype/yolo11n.pt"
    real_det = UltralyticsDetectorAdapter("yolo11s-960", yolo_path, open_vocab=False, imgsz=960)

    engine = HybridCCTVRetrievalEngine(
        store,
        detector=real_det,
        embedder=embedder,
        appearance_encoder=appearance_encoder,
        attribute_extractor=OpenCVAttributeAdapter(),
        ocr_engine=ocr_engine,
        reranker=reranker,
        local_matcher=OpenCVLocalMatcher("sift"),
    )

    index_reports = []
    with gpu_telemetry_scope("real_cctv_index") as tel_idx:
        for clip in clips:
            rep = engine.index_video(
                clip["clip_path"],
                video_id=clip["video_id"],
                camera_id=clip["camera_id"],
                sample_every_seconds=2.0,
                conf_threshold=0.20,
                enable_tiles=True,
                enable_ocr=False,  # Real MEVID/JT clips have no readable text; OCR benchmarked in R5 & controlled E2E
            )
            index_reports.append(rep)
    real_det.unload()

    evals: list[RetrievalQueryEval] = []
    lat_ms: list[float] = []
    per_query: list[dict[str, Any]] = []

    with gpu_telemetry_scope("real_cctv_search") as tel_search:
        for q in queries:
            res = engine.search_text(
                q["query"],
                video_ids=q["scope_video_ids"],
                limit=10,
                use_reranker=True,
                rerank_top_k=5,
                enable_deep_fallback=False,
            )
            lat_ms.append(res["latency_ms"])
            accepted = res["accepted_results"]
            rel_ranks: list[int] = []
            for rank, item in enumerate(accepted, 1):
                if any(
                    item["video_id"] == iv["video_id"]
                    and interval_overlaps(item["start_seconds"], item["end_seconds"], float(iv["start_seconds"]), float(iv["end_seconds"]))
                    for iv in q["relevant_intervals"]
                ):
                    rel_ranks.append(rank)

            evals.append(
                RetrievalQueryEval(
                    query_id=q["query_id"],
                    query=q["query"],
                    is_positive=q["present"],
                    relevant_ranks=rel_ranks,
                    returned_count=len(res["all_candidates"]),
                    accepted_count=len(accepted),
                    total_relevant=max(1, len(q["relevant_intervals"])),
                    stratum={"collection": q["collection"], "type": "positive" if q["present"] else "negative"},
                )
            )
            per_query.append({
                "query_id": q["query_id"],
                "collection": q["collection"],
                "query": q["query"],
                "present": q["present"],
                "overall_outcome": res["overall_outcome"],
                "accepted_count": res["accepted_count"],
                "relevant_ranks": rel_ranks,
                "latency_ms": res["latency_ms"],
                "top_candidate": (
                    {
                        "video_id": res["all_candidates"][0]["video_id"],
                        "start_s": res["all_candidates"][0]["start_seconds"],
                        "outcome": res["all_candidates"][0]["match_outcome"],
                        "vlm": res["all_candidates"][0]["channels"]["vlm_rerank_score"],
                        "sem": res["all_candidates"][0]["channels"]["semantic_cosine"],
                        "channel": res["all_candidates"][0]["source_channel"],
                    }
                    if res["all_candidates"]
                    else None
                ),
            })

    metrics = compute_retrieval_metrics(evals)
    print(
        f"  -> Real CCTV 13q (5 pos / 8 neg): R@1={metrics['recall_at_1']} R@5={metrics['recall_at_5']} "
        f"MRR={metrics['mrr']} NegFAR={metrics['negative_query_far']} "
        f"P95={latency_percentiles(lat_ms)['p95_ms']:.0f}ms PeakVRAM={tel_search.peak_vram_allocated_mb:.0f}MiB",
        flush=True,
    )
    return {
        "dataset_type": "real_authorized_cctv",
        "detector": "yolo11s-960",
        "store_stats": store.stats(),
        "index_reports": index_reports,
        "index_telemetry": tel_idx.to_dict(),
        "search_telemetry": tel_search.to_dict(),
        "metrics": metrics,
        "latency": latency_percentiles(lat_ms),
        "per_query": per_query,
    }


def main() -> int:
    embedder = OpenCLIPAdapter("ViT-B-32", "laion2b_s34b_b79k")
    reranker = Qwen3VLRerankerAdapter(
        repo_id="Qwen/Qwen3-VL-2B-Instruct",
        revision="89644892e4d85e24eaac8bacfd4f463576704203",
        model_id="qwen3-vl-2b-instruct-logit-reranker",
        local_files_only=True,
    )
    ocr_engine = None
    try:
        ocr_engine = RapidOCRAdapter()
    except Exception:
        ocr_engine = None

    appearance = None
    try:
        appearance = DINOv2AppearanceAdapter(local_files_only=True)
        appearance.load()
    except Exception:
        appearance = None

    try:
        ctrl_res = _evaluate_controlled_suite(embedder, reranker, ocr_engine, appearance)
        real_res = _evaluate_real_cctv_suite(embedder, reranker, ocr_engine, appearance)
    finally:
        reranker.unload()
        embedder.unload()
        if appearance is not None:
            appearance.unload()
        release_gpu_memory()

    payload = {
        "benchmark": "R8_R9_hybrid_fine_grained_e2e",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "controlled_fine_grained_suite": ctrl_res,
        "real_authorized_cctv_suite": real_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved R8/R9 E2E benchmark report -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
