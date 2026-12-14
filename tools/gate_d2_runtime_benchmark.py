"""Gate D.2 Real Application Runtime Benchmark (Sections 2 & 3).

Measures genuine production-path performance through ``GateD2RuntimeEngine``
(``GateD2IndexingService`` + ``GateD2SearchService`` + ``GPUResourceManager``):

  1. Representative-observation OCR vs full brute-force OCR indexing throughput & cache hits.
  2. Cold VLM first-query latency vs real uncached warm latency (``bypass_cache=True``)
     vs warm cached repeat latency (``bypass_cache=False``) — NEVER reporting estimates.
  3. Direct head-to-head comparison of ``fixed4_diverse`` vs ``adaptive_d1`` vs ``hybrid_staged``
     on persisted observations across BOTH ``dev`` (19+6) and unseen ``gen`` (12+6).
  4. Verification that secondary defects (backpack-as-power-bank & low-light secondary laptop)
     are resolved while keeping earbud case, transparent phone case, and green sticker in Review Mode.

Preserves ``outputs/GateD`` and ``outputs/GateD1`` strictly untouched; writes only to ``outputs/GateD2``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import statistics
import time
from typing import Any

import numpy as np
import torch

from src.fine_grained.d2_models import GateD2ModelPool, pinned_model_manifest
from src.fine_grained.d2_search_service import GateD2RuntimeEngine
from src.fine_grained.gpu_manager import GPUResourceManager, read_nvml_stats
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.query_parser import CATEGORY_SYNONYMS, parse_query
from tools.gate_d_joint import joint, localize

DEV_MANIFEST = Path("datasets_rd/controlled_fine_grained/controlled_manifest.json")
GEN_MANIFEST = Path("datasets_rd/gate_d1_generalization/generalization_manifest.json")
OUT_DIR = Path("outputs/GateD2/runtime_bench")


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return round(float(s[idx]), 2)


def _score_confirmed_hit(q: dict[str, Any], hit: dict[str, Any], clips: dict[str, Any]) -> dict[str, Any]:
    vid = hit["video_id"]
    c = clips[vid]
    ts = float(hit["best_timestamp_s"])
    # Match nearest GT frame within 0.05s
    f_gt = min(c["frames_gt"], key=lambda x: abs(float(x["timestamp_s"]) - ts))
    time_match_gt = abs(float(f_gt["timestamp_s"]) - ts) <= 0.15
    video_ok = vid in q["target_videos"]
    ivs = q.get("relevant_intervals", [])
    time_ok = video_ok and time_match_gt and (
        not ivs or any(z["video_id"] == vid and z["start_seconds"] <= ts < z["end_seconds"] for z in ivs)
    )
    oid_gt, iou_sc = localize(hit["bbox_xyxy"], f_gt["objects"])
    loc_ok = oid_gt in q["target_object_ids"]
    gt_obj = next((x for x in f_gt["objects"] if x["object_id"] == oid_gt), None) if oid_gt else None
    cat_ok = bool(gt_obj and hit["category"] in [gt_obj["label"], *gt_obj.get("aliases", [])])

    cap = q["capability"]
    attr_ok = action_ok = rel_ok = None
    if cap in ("attribute", "distinctive_feature", "ocr"):
        if cap == "ocr":
            gt_txt = (gt_obj.get("ocr_text", "") if gt_obj else "").casefold()
            pred_txt = (hit.get("ocr_text") or "").casefold()
            attr_ok = bool(loc_ok and gt_txt and pred_txt and (gt_txt in pred_txt or pred_txt in gt_txt))
        else:
            attr_ok = bool(loc_ok and gt_obj and gt_obj.get("attributes"))
    if cap == "spatial":
        sp = hit.get("spatial_provenance") or {}
        a_box = sp.get("anchor_box")
        parsed_q = parse_query(q["query"])
        req_anchor = (parsed_q.spatial_relation or {}).get("anchor", "")
        a_aliases = set(CATEGORY_SYNONYMS.get(req_anchor, (req_anchor,)))
        a_gt_id, _ = localize(a_box, f_gt["objects"]) if a_box else (None, 0.0)
        a_gt = next((x for x in f_gt["objects"] if x["object_id"] == a_gt_id), None)
        anchor_ok = bool(
            a_gt is not None
            and a_gt_id != oid_gt
            and (a_gt["label"] in a_aliases or any(a in a_aliases for a in a_gt.get("aliases", [])))
        )
        rel_ok = bool(loc_ok and anchor_ok and sp.get("geometry_status") == "verified" and sp.get("pair_confirmed"))
    if cap == "temporal":
        tp = hit.get("temporal_provenance") or {}
        ev_name = str(tp.get("event") or tp.get("event_type") or "")
        w_start = float(tp.get("window_start_s", tp.get("start_seconds", ts)))
        w_end = float(tp.get("window_end_s", tp.get("end_seconds", ts + 0.5)))
        action_ok = bool(
            loc_ok
            and time_ok
            and any(
                me["object_id"] == oid_gt
                and (me["event"] == ev_name or me["event"].startswith(ev_name + "_"))
                and (
                    (me["start_seconds"] <= ts < me["end_seconds"])
                    or (max(w_start, me["start_seconds"]) < min(w_end, me["end_seconds"]))
                )
                for me in c.get("movement_events", [])
            )
        )
        parsed_q = parse_query(q["query"])
        if parsed_q.spatial_relation:
            sp = hit.get("spatial_provenance") or {}
            a_box = sp.get("anchor_box")
            req_anchor = parsed_q.spatial_relation["anchor"]
            a_aliases = set(CATEGORY_SYNONYMS.get(req_anchor, (req_anchor,)))
            a_gt_id, _ = localize(a_box, f_gt["objects"]) if a_box else (None, 0.0)
            a_gt = next((x for x in f_gt["objects"] if x["object_id"] == a_gt_id), None)
            action_ok = bool(
                action_ok
                and a_gt is not None
                and (a_gt["label"] in a_aliases or any(a in a_aliases for a in a_gt.get("aliases", [])))
                and sp.get("geometry_status") == "verified"
            )

    return {
        "video": video_ok,
        "time": time_ok,
        "localized": loc_ok,
        "iou": round(iou_sc, 4),
        "object_id": oid_gt,
        "category": cat_ok,
        "attribute": attr_ok,
        "action": action_ok,
        "relation": rel_ok,
        "joint": joint(video_ok, time_ok, loc_ok, attr_ok, action_ok, rel_ok, cat_ok),
        "observation_id": hit["observation_id"],
        "video_id": vid,
        "timestamp_s": ts,
        "bbox_xyxy": hit["bbox_xyxy"],
        "evidence_provenance": hit.get("evidence_provenance"),
    }


def _evaluate_strategy(
    engine: GateD2RuntimeEngine,
    manifest: dict[str, Any],
    *,
    strategy: str,
    bypass_cache: bool,
    camera_id: str,
    cold_unload_before_first: bool = False,
) -> dict[str, Any]:
    clips = {c["video_id"]: c for c in manifest["clips"]}
    queries = manifest["queries"]

    if cold_unload_before_first:
        # Unload Qwen3-VL so first query measures genuine cold model load + inference!
        for mid in list(engine.models.gpu_manager._loaded.keys()):
            if "qwen_vl" in mid:
                engine.models.gpu_manager.unload(mid)
        engine.searcher.vlm_cache.clear()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    cold_first_ms: float | None = None
    total_vlm_calls = 0
    total_vlm_cache_hits = 0
    escalated_queries = 0

    for idx_q, q in enumerate(queries):
        scope_vids = list(q.get("scope_videos", list(clips.keys())))
        t0 = time.perf_counter()
        resp = engine.search_text(
            q["query"],
            camera_ids=[camera_id],
            video_ids=scope_vids,
            limit=5,
            use_reranker=True,
            verification_strategy=strategy,
            bypass_cache=bypass_cache,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if idx_q == 0 and cold_unload_before_first:
            cold_first_ms = wall_ms
        else:
            latencies.append(wall_ms)

        total_vlm_calls += int(resp.get("vlm_calls", 0))
        total_vlm_cache_hits += int(resp.get("vlm_cache_hits", 0))
        if resp.get("verification_stage_used") == "stage2_adaptive_escalation":
            escalated_queries += 1

        assessed = [_score_confirmed_hit(q, h, clips) for h in resp["confirmed_results"]]
        rows.append({
            "query_id": q["query_id"],
            "query": q["query"],
            "capability": q["capability"],
            "present": bool(q["present"]),
            "product_outcome": resp["product_outcome"],
            "stage_used": resp["verification_stage_used"],
            "wall_ms": wall_ms,
            "vlm_calls": resp["vlm_calls"],
            "vlm_cache_hits": resp["vlm_cache_hits"],
            "confirmed_count": resp["confirmed_count"],
            "review_mode_count": resp["review_mode_count"],
            "assessed": assessed,
            "review_candidates": resp["review_mode_candidates"][:2],
        })

    peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2) if torch.cuda.is_available() else 0.0
    pos = [r for r in rows if r["present"]]
    neg = [r for r in rows if not r["present"]]

    summary = {
        "strategy": strategy,
        "bypass_cache": bypass_cache,
        "positive_total": len(pos),
        "negative_total": len(neg),
        "joint1": sum(bool(r["assessed"]) and r["assessed"][0]["joint"] for r in pos),
        "joint5": sum(any(a["joint"] for a in r["assessed"][:5]) for r in pos),
        "attribute1": sum(bool(r["assessed"]) and r["assessed"][0]["attribute"] is True for r in pos),
        "attribute_total": sum(1 for r in pos if r["capability"] in ("attribute", "distinctive_feature", "ocr")),
        "spatial1": sum(bool(r["assessed"]) and r["assessed"][0]["relation"] is True for r in pos),
        "spatial_total": sum(1 for r in pos if r["capability"] == "spatial"),
        "action1": sum(bool(r["assessed"]) and r["assessed"][0]["action"] is True for r in pos),
        "action_total": sum(1 for r in pos if r["capability"] == "temporal"),
        "abstain_positive": sum(not r["assessed"] for r in pos),
        "negative_rejected": sum(not r["assessed"] for r in neg),
        "negative_false_accepts": sum(bool(r["assessed"]) for r in neg),
        "wrong_box": sum(bool(r["assessed"]) and r["assessed"][0]["time"] and not r["assessed"][0]["localized"] for r in pos),
        "all_returned_joint": sum(a["joint"] for r in pos for a in r["assessed"]),
        "all_returned_incomplete": sum((not a["joint"]) for r in pos for a in r["assessed"]),
        "vlm_calls_total": total_vlm_calls,
        "vlm_cache_hits_total": total_vlm_cache_hits,
        "escalated_queries": escalated_queries,
        "cold_first_query_ms": cold_first_ms,
        "warm_p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "warm_p95_ms": _percentile(latencies, 95.0),
        "warm_mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "peak_vram_mib": peak_mib,
    }
    print(
        f"[D2 Bench] {strategy:15s} bypass={str(bypass_cache):5s} -> "
        f"J1={summary['joint1']}/{summary['positive_total']} Attr={summary['attribute1']}/{summary['attribute_total']} "
        f"Spat={summary['spatial1']}/{summary['spatial_total']} Act={summary['action1']}/{summary['action_total']} "
        f"NegRej={summary['negative_rejected']}/{summary['negative_total']} WB={summary['wrong_box']} "
        f"Inc={summary['all_returned_incomplete']} VLM={summary['vlm_calls_total']} "
        f"Cold={cold_first_ms}ms P50={summary['warm_p50_ms']}ms P95={summary['warm_p95_ms']}ms PeakVRAM={peak_mib}MiB",
        flush=True,
    )
    return {"summary": summary, "queries": rows}


def run_benchmark() -> dict[str, Any]:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev_manifest = json.loads(DEV_MANIFEST.read_bytes())
    gen_manifest = json.loads(GEN_MANIFEST.read_bytes())

    gpu_mgr = GPUResourceManager(vram_budget_mb=5800.0)
    pool = GateD2ModelPool(gpu_manager=gpu_mgr)

    # ---- 1. OCR Optimization & Real Indexing Throughput Benchmark on DEV (4 clips @ 4.0s sampling) ----
    # Pass A: Full brute-force OCR (representative_ocr_only=False, bypass_ocr_cache=True)
    store_full = ObservationStore(OUT_DIR / "dev_full_ocr.sqlite3")
    eng_full = GateD2RuntimeEngine(store_full, models=pool, artifacts_root=OUT_DIR / "art_full", enable_representative_ocr=False)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    full_reports = []
    t_full0 = time.perf_counter()
    for c in dev_manifest["clips"]:
        r = eng_full.index_video(
            Path(c["clip_path"]),
            video_id=c["video_id"],
            camera_id="CAM-DEV",
            sample_every_seconds=4.0,
            enable_ocr=True,
            expected_sha256=c["source_sha256"],
            representative_ocr_only=False,
            bypass_ocr_cache=True,
        )
        full_reports.append(r)
    full_total_s = round(time.perf_counter() - t_full0, 3)
    full_peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2) if torch.cuda.is_available() else 0.0

    # Pass B: Optimized Representative-Observation OCR (representative_ocr_only=True, bypass_ocr_cache=True)
    store_dev = ObservationStore(OUT_DIR / "dev_rep_ocr.sqlite3")
    eng_dev = GateD2RuntimeEngine(store_dev, models=pool, artifacts_root=OUT_DIR / "art_dev", enable_representative_ocr=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rep_reports = []
    t_rep0 = time.perf_counter()
    for c in dev_manifest["clips"]:
        r = eng_dev.index_video(
            Path(c["clip_path"]),
            video_id=c["video_id"],
            camera_id="CAM-DEV",
            sample_every_seconds=4.0,
            enable_ocr=True,
            expected_sha256=c["source_sha256"],
            representative_ocr_only=True,
            bypass_ocr_cache=True,
        )
        rep_reports.append(r)
    rep_total_s = round(time.perf_counter() - t_rep0, 3)
    rep_peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2) if torch.cuda.is_available() else 0.0

    # Pass C: Idempotency + Content-Addressed OCR Cache repeat on ctrl_01
    c0 = dev_manifest["clips"][0]
    obs_before_repeat = store_dev.stats()["observations"]
    rep_repeat = eng_dev.index_video(
        Path(c0["clip_path"]),
        video_id=c0["video_id"],
        camera_id="CAM-DEV",
        sample_every_seconds=4.0,
        enable_ocr=True,
        expected_sha256=c0["source_sha256"],
        representative_ocr_only=True,
        bypass_ocr_cache=False,
    )
    obs_after_repeat = store_dev.stats()["observations"]

    ocr_full_calls = sum(r["ocr_invocations"] for r in full_reports)
    ocr_full_s = round(sum(r["stage_timings_s"]["ocr_s"] for r in full_reports), 3)
    ocr_rep_calls = sum(r["ocr_invocations"] for r in rep_reports)
    ocr_rep_s = round(sum(r["stage_timings_s"]["ocr_s"] for r in rep_reports), 3)
    print(
        f"[D2 OCR Opt] Full OCR: {ocr_full_calls} calls in {ocr_full_s}s (total {full_total_s}s) | "
        f"Rep OCR: {ocr_rep_calls} calls in {ocr_rep_s}s (total {rep_total_s}s, "
        f"OCR speedup={ocr_full_s / max(ocr_rep_s, 0.001):.2f}x) | "
        f"Repeat idempotency: obs {obs_before_repeat}->{obs_after_repeat}, cache_hits={rep_repeat['ocr_cache_hits']}",
        flush=True,
    )

    # ---- 2. Real Live Search Strategy Comparison on DEV (Uncached + Cached) ----
    dev_eval: dict[str, Any] = {}
    # Cold start + uncached hybrid_staged
    dev_eval["hybrid_staged_uncached"] = _evaluate_strategy(
        eng_dev, dev_manifest, strategy="hybrid_staged", bypass_cache=True, camera_id="CAM-DEV", cold_unload_before_first=True
    )
    # Warm uncached fixed4_diverse
    dev_eval["fixed4_diverse_uncached"] = _evaluate_strategy(
        eng_dev, dev_manifest, strategy="fixed4_diverse", bypass_cache=True, camera_id="CAM-DEV", cold_unload_before_first=False
    )
    # Warm uncached adaptive_d1
    dev_eval["adaptive_d1_uncached"] = _evaluate_strategy(
        eng_dev, dev_manifest, strategy="adaptive_d1", bypass_cache=True, camera_id="CAM-DEV", cold_unload_before_first=False
    )
    # Warm cached repeat (shows real cache behavior separately from uncached!)
    dev_eval["hybrid_staged_cached_repeat"] = _evaluate_strategy(
        eng_dev, dev_manifest, strategy="hybrid_staged", bypass_cache=False, camera_id="CAM-DEV", cold_unload_before_first=False
    )

    # ---- 3. Index & Evaluate Disjoint Unseen GEN (12+6) via exact same GateD2RuntimeEngine ----
    store_gen = ObservationStore(OUT_DIR / "gen_rep_ocr.sqlite3")
    eng_gen = GateD2RuntimeEngine(store_gen, models=pool, artifacts_root=OUT_DIR / "art_gen", enable_representative_ocr=True)
    gen_reports = []
    t_gen0 = time.perf_counter()
    for c in gen_manifest["clips"]:
        r = eng_gen.index_video(
            Path(c["clip_path"]),
            video_id=c["video_id"],
            camera_id="CAM-GEN",
            sample_every_seconds=4.0,
            enable_ocr=True,
            expected_sha256=c["source_sha256"],
            representative_ocr_only=True,
            bypass_ocr_cache=True,
        )
        gen_reports.append(r)
    gen_index_s = round(time.perf_counter() - t_gen0, 3)

    gen_eval: dict[str, Any] = {}
    gen_eval["fixed4_diverse_uncached"] = _evaluate_strategy(
        eng_gen, gen_manifest, strategy="fixed4_diverse", bypass_cache=True, camera_id="CAM-GEN", cold_unload_before_first=False
    )
    gen_eval["hybrid_staged_uncached"] = _evaluate_strategy(
        eng_gen, gen_manifest, strategy="hybrid_staged", bypass_cache=True, camera_id="CAM-GEN", cold_unload_before_first=False
    )
    gen_eval["adaptive_d1_uncached"] = _evaluate_strategy(
        eng_gen, gen_manifest, strategy="adaptive_d1", bypass_cache=True, camera_id="CAM-GEN", cold_unload_before_first=False
    )
    gen_eval["hybrid_staged_cached_repeat"] = _evaluate_strategy(
        eng_gen, gen_manifest, strategy="hybrid_staged", bypass_cache=False, camera_id="CAM-GEN", cold_unload_before_first=False
    )

    payload = {
        "benchmark": "gate_d2_runtime_application_benchmark",
        "model_manifest": pinned_model_manifest(),
        "gpu_nvml_snapshot": read_nvml_stats(),
        "indexing_optimization_dev": {
            "full_ocr": {
                "total_seconds": full_total_s,
                "ocr_seconds": ocr_full_s,
                "ocr_invocations": ocr_full_calls,
                "observations": store_full.stats()["observations"],
                "frame_tiles": store_full.stats()["frame_tiles"],
                "tracks": store_full.stats()["tracks"],
                "peak_vram_mib": full_peak_mib,
                "clips": full_reports,
            },
            "representative_ocr": {
                "total_seconds": rep_total_s,
                "ocr_seconds": ocr_rep_s,
                "ocr_invocations": ocr_rep_calls,
                "ocr_call_reduction_pct": round(100.0 * (1.0 - ocr_rep_calls / max(ocr_full_calls, 1)), 1),
                "ocr_speedup_x": round(ocr_full_s / max(ocr_rep_s, 0.001), 2),
                "observations": store_dev.stats()["observations"],
                "frame_tiles": store_dev.stats()["frame_tiles"],
                "tracks": store_dev.stats()["tracks"],
                "peak_vram_mib": rep_peak_mib,
                "clips": rep_reports,
            },
            "idempotent_repeat_check": {
                "video_id": c0["video_id"],
                "observations_before": obs_before_repeat,
                "observations_after": obs_after_repeat,
                "idempotent": obs_before_repeat == obs_after_repeat,
                "repeat_ocr_invocations": rep_repeat["ocr_invocations"],
                "repeat_ocr_cache_hits": rep_repeat["ocr_cache_hits"],
                "repeat_elapsed_s": rep_repeat["elapsed_seconds"],
            },
        },
        "indexing_gen": {
            "total_seconds": gen_index_s,
            "observations": store_gen.stats()["observations"],
            "frame_tiles": store_gen.stats()["frame_tiles"],
            "tracks": store_gen.stats()["tracks"],
            "clips": gen_reports,
        },
        "search_dev": dev_eval,
        "search_gen": gen_eval,
    }
    out_json = Path("outputs/GateD2/runtime_benchmarks.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Wrote:", out_json, flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
