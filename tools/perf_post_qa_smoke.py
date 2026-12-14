"""Post-QA Accuracy & Runtime Smoke Suite for Final Hardened Code (fd771ac+).

Exercises the exact post-QA hardened modules (d2_models.py lock-safe unloads,
motion_sampler.py 4.0s/20x12 selector, d2_indexing_service.py managed ThreadPoolExecutor
and prepare/persist split, d2_search_service.py + pg_store.py defense-in-depth RBAC,
gpu_manager.py fail-fast CUDA guard, and cooperative GPU burst scheduling) with real
offline CUDA inference (HF_HUB_OFFLINE=1, JARVISTRACE_ALLOW_CPU_FALLBACK=0).

Usage:
    python -m tools.perf_post_qa_smoke --out outputs/PerfOpt/post_qa_smoke.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.fine_grained.d2_indexing_service import GateD2IndexingService
from src.fine_grained.d2_models import GateD2ModelPool, OfflineSAM2Adapter
from src.fine_grained.d2_search_service import GateD2RuntimeEngine, GateD2SearchService
from src.fine_grained.gpu_manager import GPUResourceManager, assert_adapter_on_cuda
from src.fine_grained.motion_sampler import MotionAwareFrameSelector
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.worker_integration import background_gpu_burst, interactive_demand

PERF_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-perf")
RD_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd")
DEV_4S_DB = PERF_ROOT / "outputs" / "PerfOpt" / "ablation_work" / "acc_dev_4s_canonical" / "obs.sqlite3"
CTRL01_CLIP = RD_ROOT / "datasets_rd" / "controlled_fine_grained" / "clips" / "ctrl_01_desk_laptops_clean.mp4"
FIXTURE_JSON = RD_ROOT / "outputs" / "GateD" / "review" / "raw" / "fixture.json"


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(ua + ub - inter, 1e-9)


def run_post_qa_smoke() -> dict[str, Any]:
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["JARVISTRACE_ALLOW_CPU_FALLBACK"] = "0"

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for post-QA GPU smoke suite")
    torch.cuda.reset_peak_memory_stats()

    gm = GPUResourceManager(allow_cpu_fallback=False, headroom_mb=512.0)
    hub = GateD2ModelPool(gpu_manager=gm, aux_dir=RD_ROOT / "outputs" / "GateC")

    # 1. Runtime Smoke A: MotionAwareFrameSelector validation (4.0 s heartbeat + 20x12 grid + static skip)
    sel = MotionAwareFrameSelector()
    assert sel.heartbeat_seconds == 4.0 and sel.grid_cols == 20 and sel.grid_rows == 12
    blank = np.full((180, 320, 3), 120, dtype=np.uint8)
    _kept, decs = sel.select_frames([
        {"frame_idx": 0, "timestamp_s": 0.0, "rgb": blank},
        {"frame_idx": 1, "timestamp_s": 1.0, "rgb": blank},
        {"frame_idx": 2, "timestamp_s": 2.0, "rgb": blank},
        {"frame_idx": 3, "timestamp_s": 4.0, "rgb": blank},
        {"frame_idx": 4, "timestamp_s": 6.0, "rgb": blank},
    ])
    grid_guard_ok = (decs[0].keep and (not decs[1].keep) and decs[3].keep and decs[4].keep)
    assert grid_guard_ok

    # 2. Runtime Smoke B: Cooperative GPU burst yields to interactive demand without deadlock
    yield_events: list[str] = []
    ready_evt = threading.Event()

    def _bg() -> None:
        with background_gpu_burst("smoke_burst_1"):
            ready_evt.set()
            time.sleep(0.06)
        yield_events.append("bg_burst1_done")
        with background_gpu_burst("smoke_burst_2"):
            yield_events.append("bg_burst2_entered")

    t_bg = threading.Thread(target=_bg, daemon=True)
    t_bg.start()
    ready_evt.wait(timeout=3.0)
    with interactive_demand():
        yield_events.append("interactive_entered")
        time.sleep(0.08)
        yield_events.append("interactive_done")
    t_bg.join(timeout=5.0)
    coop_ok = (
        "interactive_entered" in yield_events
        and "bg_burst2_entered" in yield_events
        and yield_events.index("interactive_done") < yield_events.index("bg_burst2_entered")
    )

    # 3. Runtime Smoke C: SAM 2.1 batched parity on real frame (ctrl_01 frame 0)
    cap = cv2.VideoCapture(str(CTRL01_CLIP))
    ok_read, frame_bgr = cap.read()
    cap.release()
    if not ok_read or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame 0 from {CTRL01_CLIP}")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    sample_boxes = [
        [392.0, 344.0, 467.0, 522.0],
        [490.0, 355.0, 770.0, 560.0],
        [100.0, 360.0, 360.0, 540.0],
    ]
    sam: OfflineSAM2Adapter = hub.segmenter()
    assert_adapter_on_cuda(sam, "sam2_smoke")
    t_s0 = time.perf_counter()
    seq_res = [sam.segment_box(frame_rgb, b) for b in sample_boxes]
    seq_ms = (time.perf_counter() - t_s0) * 1000.0
    t_s1 = time.perf_counter()
    bat_res = sam.segment_boxes_batched(frame_rgb, sample_boxes)
    bat_ms = (time.perf_counter() - t_s1) * 1000.0
    mask_ious = []
    score_diffs = []
    for (m1, sc1), (m2, sc2) in zip(seq_res, bat_res):
        inter = float(np.logical_and(m1, m2).sum())
        union = float(np.logical_or(m1, m2).sum())
        mask_ious.append(inter / max(union, 1.0))
        score_diffs.append(abs(float(sc1) - float(sc2)))
    sam_parity = {
        "boxes": len(sample_boxes),
        "sequential_ms": round(seq_ms, 2),
        "batched_ms": round(bat_ms, 2),
        "min_mask_iou": round(min(mask_ious), 6),
        "max_score_diff": round(max(score_diffs), 6),
        "passed": min(mask_ious) >= 0.99 and max(score_diffs) <= 1e-4,
    }

    # 4. Runtime Smoke D: GateD2RuntimeEngine prepare_index_bundle -> persist_index_bundle + lock-safe unloads
    with tempfile.TemporaryDirectory(prefix="jt_postqa_smoke_") as td:
        td_path = Path(td)
        tmp_store = ObservationStore(td_path / "smoke.sqlite3")
        eng = GateD2RuntimeEngine(
            tmp_store,
            models=hub,
            artifacts_root=td_path / "art",
            indexing_tier="tiered_realtime",
            enable_motion_sampling=True,
        )
        t_idx0 = time.perf_counter()
        bundle = eng.prepare_index_bundle(
            CTRL01_CLIP,
            camera_id="SMOKE-CAM-01",
            video_id="smoke_ctrl_01",
            sample_every_seconds=4.0,
        )
        idx_rep = eng.persist_index_bundle(bundle, store=tmp_store)
        idx_s = round(time.perf_counter() - t_idx0, 2)
        obs_persisted = len(tmp_store.load_observations(camera_ids=["SMOKE-CAM-01"]))
        # Verify lock-safe unload_indexing_models() & unload_verifier()
        eng.models.unload_indexing_models()
        eng.models.unload_verifier()
        loaded_after_unload = list(gm._loaded.keys())
        non_siglip_after = [k for k in loaded_after_unload if not k.startswith("d2:siglip2:")]
        runtime_index_smoke = {
            "elapsed_s": idx_s,
            "frames_sampled": idx_rep.get("frames_sampled"),
            "active_frames_processed": idx_rep.get("active_frames_processed"),
            "frame_tile_rows_indexed": idx_rep.get("frame_tile_rows_indexed"),
            "tile_5x_exact_match": idx_rep.get("frame_tile_rows_indexed") == (int(idx_rep.get("active_frames_processed") or 0) * 5),
            "observations_persisted": obs_persisted,
            "loaded_after_unload": loaded_after_unload,
            "non_siglip_loaded_after_unload": non_siglip_after,
            "passed": obs_persisted > 0 and idx_rep.get("frame_tile_rows_indexed") == (int(idx_rep.get("active_frames_processed") or 0) * 5) and len(non_siglip_after) == 0,
        }

    # 5. Post-QA CUDA Accuracy Smoke over all 6 capabilities + 2 absent negatives (bypass_cache=True)
    fixture = json.loads(FIXTURE_JSON.read_text(encoding="utf-8"))
    gt_by_qid = {q["query_id"]: q for q in fixture.get("queries", [])}
    clip_gt_by_vid = {c["video_id"]: c for c in fixture.get("clips", [])}

    # Representative query set covering category, attribute, distinctive feature, OCR, spatial, temporal, and 3 negative types
    smoke_qids = ["cq01", "cq06", "cq09", "cq10", "cq13", "cq14", "cq15", "cq18", "cn01", "cn03", "cn04"]
    dev_store = ObservationStore(DEV_4S_DB)
    svc = GateD2SearchService(dev_store, hub, artifacts_root=DEV_4S_DB.parent / "art", default_strategy="fixed4_diverse")

    # Warm up embedder + verifier on CUDA
    emb = hub.embedder()
    assert_adapter_on_cuda(emb, "siglip2_postqa")
    query_results: list[dict[str, Any]] = []
    warm_latencies_ms: list[float] = []

    for idx_q, qid in enumerate(smoke_qids):
        gt = gt_by_qid[qid]
        q_txt = gt["query"]
        present = bool(gt["present"])
        t_q0 = time.perf_counter()
        resp = svc.search_text(
            q_txt,
            limit=5,
            use_reranker=True,
            verification_strategy="fixed4_diverse",
            bypass_cache=True,
        )
        ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
        if idx_q > 0:
            warm_latencies_ms.append(ms)
        conf = resp.get("confirmed_results", [])
        rev = resp.get("review_mode_candidates", [])
        if present:
            top = conf[0] if conf else None
            target_vids = set(gt.get("target_videos", []))
            target_oids = set(gt.get("target_object_ids", []))
            vid_ok = bool(top and top["video_id"] in target_vids)
            loc_ok = False
            best_iou = 0.0
            if top and vid_ok:
                clip_gt = clip_gt_by_vid.get(top["video_id"], {})
                for fg in clip_gt.get("frames_gt", []):
                    if abs(float(fg["timestamp_s"]) - float(top["best_timestamp_s"])) <= 0.75:
                        for obj in fg.get("objects", []):
                            if obj["object_id"] in target_oids:
                                cur = _iou(top["bbox_xyxy"], obj["bbox_xyxy"])
                                if cur > best_iou:
                                    best_iou = cur
                loc_ok = best_iou >= 0.40
            passed = bool(top is not None and vid_ok and loc_ok)
        else:
            passed = len(conf) == 0
            best_iou = 0.0
        query_results.append(
            {
                "query_id": qid,
                "capability": gt.get("capability"),
                "query": q_txt,
                "present": present,
                "confirmed_count": len(conf),
                "review_count": len(rev),
                "top_video_id": conf[0]["video_id"] if conf else None,
                "top_timestamp_s": conf[0]["best_timestamp_s"] if conf else None,
                "top_iou": round(best_iou, 4) if present else None,
                "wall_ms": ms,
                "passed": passed,
            }
        )

    vlm = hub.verifier()
    assert_adapter_on_cuda(vlm, "qwen3_vl_postqa")
    qwen_dev = str(getattr(vlm, "device", "unknown"))
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    # Clean teardown check after VLM
    hub.unload_verifier()
    hub.unload_indexing_models()

    pos_rows = [r for r in query_results if r["present"]]
    neg_rows = [r for r in query_results if not r["present"]]
    pos_passed = sum(1 for r in pos_rows if r["passed"])
    neg_rejected = sum(1 for r in neg_rows if r["passed"])
    warm_p50 = round(statistics.median(warm_latencies_ms), 2) if warm_latencies_ms else 0.0
    warm_p95 = round(sorted(warm_latencies_ms)[int(0.95 * (len(warm_latencies_ms) - 1))], 2) if warm_latencies_ms else 0.0

    overall_passed = bool(
        grid_guard_ok
        and coop_ok
        and sam_parity["passed"]
        and runtime_index_smoke["passed"]
        and pos_passed == len(pos_rows)
        and neg_rejected == len(neg_rows)
        and qwen_dev.startswith("cuda")
        and warm_p95 < 5000.0
    )

    return {
        "schema_version": "perf_post_qa_smoke_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "allow_cpu_fallback": False,
        "qwen_verified_device": qwen_dev,
        "peak_torch_vram_mib": peak_vram_mib,
        "runtime_smokes": {
            "motion_selector_grid_guard_ok": grid_guard_ok,
            "cooperative_gpu_burst_yield_ok": coop_ok,
            "sam2_batched_parity": sam_parity,
            "engine_prepare_persist_and_unload": runtime_index_smoke,
        },
        "accuracy_smoke": {
            "strategy": "fixed4_diverse",
            "bypass_cache": True,
            "positive_passed": pos_passed,
            "positive_total": len(pos_rows),
            "negative_rejected": neg_rejected,
            "negative_total": len(neg_rows),
            "warm_p50_ms": warm_p50,
            "warm_p95_ms": warm_p95,
            "queries": query_results,
        },
        "overall_passed": overall_passed,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run post-QA CUDA accuracy & runtime smoke verification.")
    ap.add_argument("--out", type=Path, default=PERF_ROOT / "outputs" / "PerfOpt" / "post_qa_smoke.json")
    args = ap.parse_args()

    res = run_post_qa_smoke()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "overall_passed": res["overall_passed"],
                "qwen_verified_device": res["qwen_verified_device"],
                "peak_torch_vram_mib": res["peak_torch_vram_mib"],
                "sam2_min_iou": res["runtime_smokes"]["sam2_batched_parity"]["min_mask_iou"],
                "runtime_index_passed": res["runtime_smokes"]["engine_prepare_persist_and_unload"]["passed"],
                "positive": f"{res['accuracy_smoke']['positive_passed']}/{res['accuracy_smoke']['positive_total']}",
                "negative_rejected": f"{res['accuracy_smoke']['negative_rejected']}/{res['accuracy_smoke']['negative_total']}",
                "warm_p50_ms": res["accuracy_smoke"]["warm_p50_ms"],
                "warm_p95_ms": res["accuracy_smoke"]["warm_p95_ms"],
            },
            indent=2,
        )
    )
    print(f"SAVED={args.out}")
    return 0 if res["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
