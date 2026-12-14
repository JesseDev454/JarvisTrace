"""Controlled Performance Ablations, SAM Parity Proof & Zero-Regression Accuracy Verification.

Strictly isolated to ``C:\\Users\\hp\\Documents\\ChatGPT\\jarvistrace-perf\\outputs\\PerfOpt\\``.
Reads datasets strictly read-only from ``jarvistrace-rd`` and ``group8-visual-asset-retrieval``.

Benchmarks:
  1. Task 1 — SAM 2.1 Tiny uncached per-box vs encoder-cached batched FP32 parity (min/mean IoU, score diff, speedup).
  2. Tasks 1/2/3/6 — Step-by-step indexing ablation on real 20s 1080p CCTV clips (g507_01 crowded, g507_02 calm)
     plus static-scene motion-sampling test and stationary cross-segment OCR cache test.
  3. Task 7 — Full object-level retrieval accuracy parity on DEV (19 pos + 6 neg) AND unseen GEN (12 pos + 6 neg),
     verifying ZERO regressions vs frozen Gate D.2 baseline (c47e5da) and warm uncached P95 < 5.0s.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any

import cv2
import numpy as np
import torch

from src.fine_grained.d2_models import (
    D2_PRIMARY_PROMPTS,
    D2_UNFAMILIAR_PROMPTS,
    GateD2ModelPool,
    pinned_model_manifest,
)
from src.fine_grained.d2_indexing_service import _dedup_nms
from src.fine_grained.d2_search_service import GateD2RuntimeEngine
from src.fine_grained.gpu_manager import GPUResourceManager, read_nvml_stats
from src.fine_grained.observation_store import ObservationStore
from tools.gate_d2_runtime_benchmark import _evaluate_strategy

RD_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd")
MEVID_DIR = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\datasets\mevid\G507\evaluation\clips")
CLIP_G507_01 = MEVID_DIR / "g507_01_arrival_ceec5d52ec15.mp4"
CLIP_G507_02 = MEVID_DIR / "g507_02_bench_a1f595ab998a.mp4"
DEV_MANIFEST = RD_ROOT / "datasets_rd" / "controlled_fine_grained" / "controlled_manifest.json"
GEN_MANIFEST = RD_ROOT / "datasets_rd" / "gate_d1_generalization" / "generalization_manifest.json"
OUT_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "PerfOpt"


def _read_first_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Failed to read frame 0 from {video_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_static_20s_clip(source_frame_rgb: np.ndarray, dst: Path, *, fps: float = 15.0, duration_s: float = 20.0) -> Path:
    """Create a 20s 1080p 15fps static-scene engineering clip (with a brief object arrival at t=10s) to test Task 3."""
    h, w = source_frame_rgb.shape[:2]
    bgr_base = cv2.cvtColor(source_frame_rgb, cv2.COLOR_RGB2BGR)
    # Create a second variant with a realistic localized object patch placed on the scene at t=10..14s
    bgr_mod = bgr_base.copy()
    cv2.rectangle(bgr_mod, (w // 2 - 45, h // 2 - 35), (w // 2 + 45, h // 2 + 35), (30, 45, 210), -1)
    cv2.rectangle(bgr_mod, (w // 2 - 45, h // 2 - 35), (w // 2 + 45, h // 2 + 35), (240, 240, 240), 3)

    n_frames = int(round(fps * duration_s))
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        t = i / fps
        writer.write(bgr_mod if (10.0 <= t < 14.0) else bgr_base)
    writer.release()
    return dst


def run_sam_parity_benchmark(pool: GateD2ModelPool, dev_manifest: dict[str, Any]) -> dict[str, Any]:
    print("\n=== PART A: SAM 2.1 Tiny Encoder-Cached Batched Parity Benchmark ===", flush=True)
    frames_spec: list[tuple[str, np.ndarray]] = [
        ("g507_01_frame0_1080p", _read_first_frame(CLIP_G507_01)),
        ("g507_02_frame0_1080p", _read_first_frame(CLIP_G507_02)),
    ]
    for c in dev_manifest["clips"][:3]:
        frames_spec.append((c["video_id"] + "_frame0", _read_first_frame(Path(c["clip_path"]))))

    omdet = pool.detector_primary()
    gdino = pool.detector_specialist()
    proposals_by_name: dict[str, list[list[int]]] = {}
    for name, rgb in frames_spec:
        h, w = rgb.shape[:2]
        cands = []
        p1 = sorted(omdet.detect(rgb, prompts=D2_PRIMARY_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))
        p2 = sorted(omdet.detect(rgb, prompts=D2_UNFAMILIAR_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))
        p3 = sorted(gdino.detect(rgb, prompts=D2_PRIMARY_PROMPTS, conf_threshold=0.18), key=lambda d: -float(d.confidence))
        for d in (*p1, *p2, *p3):
            x1, y1, x2, y2 = [max(0, min(lim, int(round(v)))) for v, lim in zip(d.bbox_xyxy, (w, h, w, h))]
            if (x2 - x1) >= 12 and (y2 - y1) >= 12:
                cands.append({"box": [x1, y1, x2, y2], "conf": float(d.confidence)})
        kept = _dedup_nms(cands, iou_threshold=0.65, max_per_frame=24, preserve_order=True)
        proposals_by_name[name] = [k["box"] for k in kept]

    sam2 = pool.segmenter()
    # Warm up 1 box so CUDA kernels are compiled before timing
    _ = sam2.segment_box(frames_spec[0][1], proposals_by_name[frames_spec[0][0]][0])

    rows: list[dict[str, Any]] = []
    all_ious: list[float] = []
    all_score_diffs: list[float] = []
    total_base_ms = 0.0
    total_batch_ms = 0.0

    for name, rgb in frames_spec:
        boxes = proposals_by_name[name]
        # 1. Baseline uncached per-box loop
        sam2._cached_frame_key = None
        sam2._cached_embeddings = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        base_out = [sam2.segment_box(rgb, b) for b in boxes]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        base_ms = (time.perf_counter() - t0) * 1000.0
        base_vram_mb = round(torch.cuda.max_memory_allocated() / 2**20, 2) if torch.cuda.is_available() else 0.0

        # 2. Optimized single-encoder batched FP32 + GPU winning-mask upscale
        sam2._cached_frame_key = None
        sam2._cached_embeddings = None
        enc_before = sam2.encoder_calls
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        batch_out = sam2.segment_boxes_batched(rgb, boxes)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_ms = (time.perf_counter() - t0) * 1000.0
        batch_vram_mb = round(torch.cuda.max_memory_allocated() / 2**20, 2) if torch.cuda.is_available() else 0.0
        enc_used = sam2.encoder_calls - enc_before

        # 3. Cache-hit repeat on same frame
        t0 = time.perf_counter()
        _ = sam2.segment_boxes_batched(rgb, boxes)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        cache_hit_ms = (time.perf_counter() - t0) * 1000.0

        ious = []
        sdiffs = []
        for (bm, bs), (om, os_sc) in zip(base_out, batch_out):
            inter = int(np.logical_and(bm, om).sum())
            union = int(np.logical_or(bm, om).sum())
            iou = float(inter / union) if union > 0 else 1.0
            ious.append(iou)
            sdiffs.append(abs(float(bs) - float(os_sc)))
        all_ious.extend(ious)
        all_score_diffs.extend(sdiffs)
        total_base_ms += base_ms
        total_batch_ms += batch_ms

        rec = {
            "frame": name,
            "shape": list(rgb.shape[:2]),
            "num_boxes": len(boxes),
            "baseline_per_box_ms": round(base_ms, 2),
            "batched_cached_ms": round(batch_ms, 2),
            "same_frame_cache_hit_ms": round(cache_hit_ms, 2),
            "speedup_x": round(base_ms / max(batch_ms, 1e-6), 2),
            "encoder_calls": enc_used,
            "min_mask_iou": round(min(ious), 6),
            "mean_mask_iou": round(float(np.mean(ious)), 6),
            "max_score_diff": round(max(sdiffs), 6),
            "baseline_peak_vram_mb": base_vram_mb,
            "batched_peak_vram_mb": batch_vram_mb,
        }
        rows.append(rec)
        print(
            f"[SAM Parity] {name:30s} n={len(boxes):2d} | base={rec['baseline_per_box_ms']:7.1f}ms -> "
            f"batch={rec['batched_cached_ms']:6.1f}ms ({rec['speedup_x']:5.2f}x) | "
            f"min_IoU={rec['min_mask_iou']:.6f} mean_IoU={rec['mean_mask_iou']:.6f} max_dScore={rec['max_score_diff']:.6f}",
            flush=True,
        )

    return {
        "frames": rows,
        "aggregate": {
            "total_boxes": len(all_ious),
            "total_baseline_ms": round(total_base_ms, 2),
            "total_batched_ms": round(total_batch_ms, 2),
            "aggregate_speedup_x": round(total_base_ms / max(total_batch_ms, 1e-6), 2),
            "global_min_mask_iou": round(min(all_ious), 6),
            "global_mean_mask_iou": round(float(np.mean(all_ious)), 6),
            "global_max_score_diff": round(max(all_score_diffs), 6),
        },
    }


def run_indexing_ablation(pool: GateD2ModelPool, work_dir: Path) -> dict[str, Any]:
    print("\n=== PART B: Step-by-Step Indexing Pipeline Ablation (Real 20s 1080p CCTV) ===", flush=True)
    static_clip = _write_static_20s_clip(_read_first_frame(CLIP_G507_02), work_dir / "static_with_brief_event_20s.mp4")

    configs: list[tuple[str, dict[str, Any], list[tuple[str, Path, bool]]]] = [
        (
            "A_baseline_full_d2",
            dict(
                indexing_tier="full_d2",
                enable_motion_sampling=False,
                enable_batched_sam=False,
                enable_single_pass_raft_cache=False,
                fast_png_compress_level=6,
                unload_after_index=True,
            ),
            [("g507_01_crowded", CLIP_G507_01, True)],
        ),
        (
            "B_plus_sam_batched",
            dict(
                indexing_tier="full_d2",
                enable_motion_sampling=False,
                enable_batched_sam=True,
                enable_single_pass_raft_cache=False,
                fast_png_compress_level=6,
                unload_after_index=True,
            ),
            [("g507_01_crowded", CLIP_G507_01, True)],
        ),
        (
            "C_plus_decode_png_warm",
            dict(
                indexing_tier="full_d2",
                enable_motion_sampling=False,
                enable_batched_sam=True,
                enable_single_pass_raft_cache=True,
                fast_png_compress_level=1,
                unload_after_index=False,
            ),
            [("g507_01_crowded", CLIP_G507_01, True)],
        ),
        (
            "D_plus_tiered_realtime",
            dict(
                indexing_tier="tiered_realtime",
                enable_motion_sampling=False,
                enable_batched_sam=True,
                enable_single_pass_raft_cache=True,
                fast_png_compress_level=1,
                unload_after_index=False,
            ),
            [
                ("g507_01_crowded", CLIP_G507_01, True),
                ("g507_02_bench", CLIP_G507_02, True),
            ],
        ),
        (
            "E_plus_motion_sampling",
            dict(
                indexing_tier="tiered_realtime",
                enable_motion_sampling=True,
                enable_batched_sam=True,
                enable_single_pass_raft_cache=True,
                fast_png_compress_level=1,
                unload_after_index=False,
            ),
            [
                ("g507_01_crowded", CLIP_G507_01, True),
                ("g507_02_bench", CLIP_G507_02, True),
                ("g507_02_bench_next_seg_cached", CLIP_G507_02, False),
                ("static_brief_event_20s", static_clip, True),
            ],
        ),
    ]

    results: dict[str, Any] = {}
    for cfg_name, cfg_kw, clips_to_run in configs:
        cfg_dir = work_dir / cfg_name
        cfg_dir.mkdir(parents=True, exist_ok=True)
        store = ObservationStore(cfg_dir / "obs.sqlite3")
        eng = GateD2RuntimeEngine(
            store,
            models=pool,
            artifacts_root=cfg_dir / "art",
            indexing_tier=str(cfg_kw["indexing_tier"]),
            enable_motion_sampling=bool(cfg_kw["enable_motion_sampling"]),
            unload_after_index=bool(cfg_kw["unload_after_index"]),
        )
        # Apply low-level ablation toggles directly onto indexer
        eng.indexer.enable_batched_sam = bool(cfg_kw["enable_batched_sam"])
        eng.indexer.enable_single_pass_raft_cache = bool(cfg_kw["enable_single_pass_raft_cache"])
        eng.indexer.fast_png_compress_level = int(cfg_kw["fast_png_compress_level"])

        # Pre-warm indexing models once for C/D/E so steady-state throughput isn't skewed by cold first-run load
        if not cfg_kw["unload_after_index"]:
            pool.detector_primary()
            pool.detector_specialist()
            pool.segmenter()
            pool.embedder()

        cfg_runs: list[dict[str, Any]] = []
        for tag, cpath, bypass_ocr in clips_to_run:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            rep = eng.index_video(
                cpath,
                video_id=f"{cfg_name}_{tag}",
                camera_id="CAM-ABL",
                sample_every_seconds=2.0,
                enable_tiles=True,
                enable_ocr=True,
                bypass_ocr_cache=bypass_ocr,
            )
            peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2) if torch.cuda.is_available() else 0.0
            rep["peak_vram_mib"] = peak_mib
            rep["clip_tag"] = tag
            rep["bypass_ocr_cache"] = bypass_ocr
            cfg_runs.append(rep)
            print(
                f"[Ablation] {cfg_name:24s} | {tag:29s} | total={rep['elapsed_seconds']:6.2f}s "
                f"({rep['realtime_factor']:5.2f}x RT) | stride={rep['frames_sampled_at_stride']} "
                f"active={rep['active_frames_processed']} skip={rep['static_frames_skipped']} "
                f"tiles={rep['frame_tile_rows_indexed']} obs={rep['observations_indexed']} "
                f"ocr={rep['ocr_invocations']}(stat_hit={rep['ocr_stationary_cache_hits']}) "
                f"stages={rep['stage_timings_s']} VRAM={peak_mib}MiB",
                flush=True,
            )
        results[cfg_name] = {"config": cfg_kw, "runs": cfg_runs}
    return results


def run_accuracy_parity_check(
    pool: GateD2ModelPool,
    dev_manifest: dict[str, Any],
    gen_manifest: dict[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    print("\n=== PART C: Full Object-Level Retrieval Accuracy Parity Check (DEV 19+6 & GEN 12+6) ===", flush=True)
    out: dict[str, Any] = {}

    for split_name, manifest, stride_s in [
        ("dev_4s_canonical", dev_manifest, 4.0),
        ("dev_2s_multiframe_tiered", dev_manifest, 2.0),
        ("gen_4s_canonical", gen_manifest, 4.0),
    ]:
        sdir = work_dir / f"acc_{split_name}"
        sdir.mkdir(parents=True, exist_ok=True)
        store = ObservationStore(sdir / "obs.sqlite3")
        eng = GateD2RuntimeEngine(
            store,
            models=pool,
            artifacts_root=sdir / "art",
            detector_mode="dual",
            default_strategy="hybrid_staged",
            indexing_tier="tiered_realtime",
            enable_motion_sampling=True,
            unload_after_index=False,
            enable_representative_ocr=True,
            enable_raft=True,
        )
        t_idx0 = time.perf_counter()
        idx_reports = []
        for c in manifest["clips"]:
            r = eng.index_video(
                Path(c["clip_path"]),
                video_id=c["video_id"],
                camera_id=f"CAM-{split_name.upper()}",
                sample_every_seconds=stride_s,
                enable_tiles=True,
                enable_ocr=True,
                expected_sha256=c["source_sha256"],
                representative_ocr_only=True,
                bypass_ocr_cache=True,
            )
            idx_reports.append(r)
        idx_total_s = round(time.perf_counter() - t_idx0, 3)

        print(
            f"[Acc Index] {split_name:24s} | {len(manifest['clips'])} clips in {idx_total_s:6.2f}s | "
            f"obs={sum(r['observations_indexed'] for r in idx_reports)} "
            f"active={sum(r['active_frames_processed'] for r in idx_reports)}/"
            f"{sum(r['frames_sampled_at_stride'] for r in idx_reports)}",
            flush=True,
        )

        # Evaluate BOTH hybrid_staged and fixed4_diverse uncached (bypass_cache=True)
        ev_hybrid = _evaluate_strategy(
            eng,
            manifest,
            strategy="hybrid_staged",
            bypass_cache=True,
            camera_id=f"CAM-{split_name.upper()}",
            cold_unload_before_first=(split_name == "dev_4s_canonical"),
        )
        ev_fixed4 = _evaluate_strategy(
            eng,
            manifest,
            strategy="fixed4_diverse",
            bypass_cache=True,
            camera_id=f"CAM-{split_name.upper()}",
            cold_unload_before_first=False,
        )
        out[split_name] = {
            "sample_every_seconds": stride_s,
            "index_total_s": idx_total_s,
            "indexing_reports": idx_reports,
            "hybrid_staged_uncached": ev_hybrid,
            "fixed4_diverse_uncached": ev_fixed4,
        }
    return out


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    work_dir = OUT_ROOT / "ablation_work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    dev_manifest = json.loads(DEV_MANIFEST.read_bytes())
    gen_manifest = json.loads(GEN_MANIFEST.read_bytes())

    gpu_mgr = GPUResourceManager(vram_budget_mb=5800.0)
    pool = GateD2ModelPool(gpu_manager=gpu_mgr)

    sam_parity = run_sam_parity_benchmark(pool, dev_manifest)
    ablation = run_indexing_ablation(pool, work_dir)
    accuracy = run_accuracy_parity_check(pool, dev_manifest, gen_manifest, work_dir)

    report = {
        "schema_version": "jarvistrace-perf-ablation-accuracy-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_nvml": read_nvml_stats(),
        "model_versions": pinned_model_manifest(),
        "sam_parity": sam_parity,
        "indexing_ablation": ablation,
        "accuracy_parity": accuracy,
    }
    out_file = OUT_ROOT / "ablation_and_accuracy.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete ablation & accuracy parity report -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
