"""Resume ONLY unfinished CUDA accuracy arms + Wave-2 indexing ablation arm (zero wasted reruns).

Preserves completed Part A (SAM 2.1 parity) and Part B (A..E ablations) verbatim from
``outputs/PerfOpt/run1_preserved_ablation.log`` AND reuses the already-indexed SQLite databases
for ``dev_4s_canonical`` and ``dev_2s_multiframe_tiered`` under ``outputs/PerfOpt/ablation_work/``.

Enforces fail-fast CUDA verification (``allow_cpu_fallback=False`` + ``assert_adapter_on_cuda``)
so unintended CPU fallback is impossible.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any

import torch

from src.fine_grained.d2_models import GateD2ModelPool, pinned_model_manifest
from src.fine_grained.d2_search_service import GateD2RuntimeEngine
from src.fine_grained.gpu_manager import (
    GPUResourceManager,
    assert_adapter_on_cuda,
    read_nvml_stats,
)
from src.fine_grained.observation_store import ObservationStore
from tools.gate_d2_runtime_benchmark import _evaluate_strategy

REPO_ROOT = Path(__file__).resolve().parents[1]
RD_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd")
MEVID_DIR = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\datasets\mevid\G507\evaluation\clips")
CLIP_G507_01 = MEVID_DIR / "g507_01_arrival_ceec5d52ec15.mp4"
CLIP_G507_02 = MEVID_DIR / "g507_02_bench_a1f595ab998a.mp4"
DEV_MANIFEST = RD_ROOT / "datasets_rd" / "controlled_fine_grained" / "controlled_manifest.json"
GEN_MANIFEST = RD_ROOT / "datasets_rd" / "gate_d1_generalization" / "generalization_manifest.json"
OUT_ROOT = REPO_ROOT / "outputs" / "PerfOpt"
WORK_DIR = OUT_ROOT / "ablation_work"
PRESERVED_LOG = OUT_ROOT / "run1_preserved_ablation.log"


def _parse_preserved_wave1(log_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse completed Part A (SAM parity) and Part B (A..E ablations) verbatim from preserved log."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    sam_rows: list[dict[str, Any]] = []
    ablation_by_cfg: dict[str, list[dict[str, Any]]] = {}

    sam_re = re.compile(
        r"\[SAM Parity\]\s+(?P<frame>\S+)\s+n=\s*(?P<n>\d+)\s+\|\s+base=\s*(?P<base>[\d.]+)ms\s+->\s+"
        r"batch=\s*(?P<batch>[\d.]+)ms\s+\(\s*(?P<sp>[\d.]+)x\)\s+\|\s+"
        r"min_IoU=(?P<min_iou>[\d.]+)\s+mean_IoU=(?P<mean_iou>[\d.]+)\s+max_dScore=(?P<dscore>[\d.]+)"
    )
    abl_re = re.compile(
        r"\[Ablation\]\s+(?P<cfg>\S+)\s+\|\s+(?P<tag>\S+)\s+\|\s+total=\s*(?P<tot>[\d.]+)s\s+"
        r"\(\s*(?P<rt>[\d.]+)x RT\)\s+\|\s+stride=(?P<stride>\d+)\s+active=(?P<active>\d+)\s+"
        r"skip=(?P<skip>\d+)\s+tiles=(?P<tiles>\d+)\s+obs=(?P<obs>\d+)\s+"
        r"ocr=(?P<ocr>\d+)\(stat_hit=(?P<sh>\d+)\)\s+stages=(?P<stages>\{.*?\})\s+VRAM=(?P<vram>[\d.]+)MiB"
    )

    for line in text.splitlines():
        m = sam_re.search(line)
        if m:
            sam_rows.append({
                "frame": m.group("frame"),
                "num_boxes": int(m.group("n")),
                "baseline_per_box_ms": float(m.group("base")),
                "batched_cached_ms": float(m.group("batch")),
                "speedup_x": float(m.group("sp")),
                "min_mask_iou": float(m.group("min_iou")),
                "mean_mask_iou": float(m.group("mean_iou")),
                "max_score_diff": float(m.group("dscore")),
            })
            continue
        m2 = abl_re.search(line)
        if m2:
            cfg = m2.group("cfg")
            ablation_by_cfg.setdefault(cfg, []).append({
                "clip_tag": m2.group("tag"),
                "elapsed_seconds": float(m2.group("tot")),
                "realtime_factor": float(m2.group("rt")),
                "frames_sampled_at_stride": int(m2.group("stride")),
                "active_frames_processed": int(m2.group("active")),
                "static_frames_skipped": int(m2.group("skip")),
                "frame_tile_rows_indexed": int(m2.group("tiles")),
                "observations_indexed": int(m2.group("obs")),
                "ocr_invocations": int(m2.group("ocr")),
                "ocr_stationary_cache_hits": int(m2.group("sh")),
                "stage_timings_s": ast.literal_eval(m2.group("stages")),
                "peak_vram_mib": float(m2.group("vram")),
                "source": "preserved_run1_log",
            })

    tot_base = sum(r["baseline_per_box_ms"] for r in sam_rows)
    tot_batch = sum(r["batched_cached_ms"] for r in sam_rows)
    sam_out = {
        "source": str(log_path.name),
        "frames": sam_rows,
        "aggregate": {
            "total_boxes": sum(r["num_boxes"] for r in sam_rows),
            "total_baseline_ms": round(tot_base, 2),
            "total_batched_ms": round(tot_batch, 2),
            "aggregate_speedup_x": round(tot_base / max(tot_batch, 1e-6), 2),
            "global_min_mask_iou": min(r["min_mask_iou"] for r in sam_rows),
            "global_mean_mask_iou": round(
                sum(r["mean_mask_iou"] * r["num_boxes"] for r in sam_rows) / max(1, sum(r["num_boxes"] for r in sam_rows)),
                6,
            ),
            "global_max_score_diff": max(r["max_score_diff"] for r in sam_rows),
        },
    }
    return sam_out, {k: {"runs": v} for k, v in ablation_by_cfg.items()}


def run_wave2_ablation(pool: GateD2ModelPool) -> dict[str, Any]:
    """Run ONLY the new Wave-2 arm (F_plus_wave2_io_roi_batch) on the exact same clips as A..E."""
    print("\n=== PART B (Wave-2): F_plus_wave2_io_roi_batch Ablation Arm ===", flush=True)
    cfg_dir = WORK_DIR / "F_plus_wave2_io_roi_batch"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    static_clip = WORK_DIR / "static_with_brief_event_20s.mp4"
    if not static_clip.is_file():
        raise FileNotFoundError(f"Preserved static clip missing: {static_clip}")

    store = ObservationStore(cfg_dir / "obs.sqlite3")
    eng = GateD2RuntimeEngine(
        store,
        models=pool,
        artifacts_root=cfg_dir / "art",
        indexing_tier="tiered_realtime",
        enable_motion_sampling=True,
        unload_after_index=False,
    )

    # Warm indexing models once and enforce CUDA placement on every GPU model
    assert_adapter_on_cuda(pool.detector_primary(), "omdet")
    assert_adapter_on_cuda(pool.detector_specialist(), "gdino")
    assert_adapter_on_cuda(pool.segmenter(), "sam2")
    assert_adapter_on_cuda(pool.embedder(), "siglip2")

    runs: list[dict[str, Any]] = []
    for tag, cpath, bypass_ocr in [
        ("g507_01_crowded", CLIP_G507_01, True),
        ("g507_02_bench", CLIP_G507_02, True),
        ("g507_02_bench_next_seg_cached", CLIP_G507_02, False),
        ("static_brief_event_20s", static_clip, True),
    ]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        rep = eng.index_video(
            cpath,
            video_id=f"F_wave2_{tag}",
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
        runs.append(rep)
        print(
            f"[Ablation] F_plus_wave2_io_roi_batch | {tag:29s} | total={rep['elapsed_seconds']:6.2f}s "
            f"({rep['realtime_factor']:5.2f}x RT) | stride={rep['frames_sampled_at_stride']} "
            f"active={rep['active_frames_processed']} skip={rep['static_frames_skipped']} "
            f"tiles={rep['frame_tile_rows_indexed']} obs={rep['observations_indexed']} "
            f"ocr={rep['ocr_invocations']}(stat_hit={rep['ocr_stationary_cache_hits']}) "
            f"stages={rep['stage_timings_s']} VRAM={peak_mib}MiB",
            flush=True,
        )
    return {"config": {"indexing_tier": "tiered_realtime", "wave2_io_roi_batch_raft_fp16": True}, "runs": runs}


def _evaluate_cuda_verified(
    eng: GateD2RuntimeEngine,
    manifest: dict[str, Any],
    *,
    strategy: str,
    camera_id: str,
    cold_unload_before_first: bool,
) -> dict[str, Any]:
    res = _evaluate_strategy(
        eng,
        manifest,
        strategy=strategy,
        bypass_cache=True,
        camera_id=camera_id,
        cold_unload_before_first=cold_unload_before_first,
    )
    # Fail-fast verification: Qwen3-VL MUST be on CUDA and warm P95 MUST NOT reflect CPU execution!
    qwen_dev = assert_adapter_on_cuda(eng.models._verifier, f"qwen3_vl({strategy})")
    res["summary"]["qwen_verified_device"] = qwen_dev
    res["summary"]["gpu_manager_status"] = eng.models.gpu_manager.status()
    if res["summary"]["warm_p95_ms"] > 30000.0:
        raise RuntimeError(
            f"FAIL-FAST LATENCY GUARD: warm P95={res['summary']['warm_p95_ms']}ms > 30s on {strategy}!"
        )
    return res


def run_unfinished_cuda_accuracy(
    pool: GateD2ModelPool,
    dev_manifest: dict[str, Any],
    gen_manifest: dict[str, Any],
) -> dict[str, Any]:
    print("\n=== PART C (CUDA Verified): Resuming DEV 4s, DEV 2s & Unseen GEN 4s Accuracy Parity ===", flush=True)
    out: dict[str, Any] = {}

    # 1. Reuse already-indexed dev_4s_canonical SQLite DB (ZERO re-indexing!)
    sdir_dev4 = WORK_DIR / "acc_dev_4s_canonical"
    if not (sdir_dev4 / "obs.sqlite3").is_file():
        raise FileNotFoundError(f"Expected preserved DB missing: {sdir_dev4 / 'obs.sqlite3'}")
    eng_dev4 = GateD2RuntimeEngine(
        ObservationStore(sdir_dev4 / "obs.sqlite3"),
        models=pool,
        artifacts_root=sdir_dev4 / "art",
        default_strategy="hybrid_staged",
    )
    print(f"[Resume] Reusing preserved DB {sdir_dev4 / 'obs.sqlite3'} ({eng_dev4.store.stats()})", flush=True)
    out["dev_4s_canonical"] = {
        "sample_every_seconds": 4.0,
        "reused_preserved_index": True,
        "hybrid_staged_uncached": _evaluate_cuda_verified(
            eng_dev4, dev_manifest, strategy="hybrid_staged", camera_id="CAM-DEV_4S_CANONICAL", cold_unload_before_first=True
        ),
        "fixed4_diverse_uncached": _evaluate_cuda_verified(
            eng_dev4, dev_manifest, strategy="fixed4_diverse", camera_id="CAM-DEV_4S_CANONICAL", cold_unload_before_first=False
        ),
    }

    # 2. Reuse already-indexed dev_2s_multiframe_tiered SQLite DB (ZERO re-indexing!)
    sdir_dev2 = WORK_DIR / "acc_dev_2s_multiframe_tiered"
    if not (sdir_dev2 / "obs.sqlite3").is_file():
        raise FileNotFoundError(f"Expected preserved DB missing: {sdir_dev2 / 'obs.sqlite3'}")
    eng_dev2 = GateD2RuntimeEngine(
        ObservationStore(sdir_dev2 / "obs.sqlite3"),
        models=pool,
        artifacts_root=sdir_dev2 / "art",
        default_strategy="hybrid_staged",
    )
    print(f"[Resume] Reusing preserved DB {sdir_dev2 / 'obs.sqlite3'} ({eng_dev2.store.stats()})", flush=True)
    out["dev_2s_multiframe_tiered"] = {
        "sample_every_seconds": 2.0,
        "reused_preserved_index": True,
        "hybrid_staged_uncached": _evaluate_cuda_verified(
            eng_dev2, dev_manifest, strategy="hybrid_staged", camera_id="CAM-DEV_2S_MULTIFRAME_TIERED", cold_unload_before_first=False
        ),
        "fixed4_diverse_uncached": _evaluate_cuda_verified(
            eng_dev2, dev_manifest, strategy="fixed4_diverse", camera_id="CAM-DEV_2S_MULTIFRAME_TIERED", cold_unload_before_first=False
        ),
    }

    # 3. Unseen GEN 4s (was not started before interruption): index 3 clips with Wave-2 + CUDA evaluate
    sdir_gen4 = WORK_DIR / "acc_gen_4s_canonical"
    sdir_gen4.mkdir(parents=True, exist_ok=True)
    eng_gen4 = GateD2RuntimeEngine(
        ObservationStore(sdir_gen4 / "obs.sqlite3"),
        models=pool,
        artifacts_root=sdir_gen4 / "art",
        detector_mode="dual",
        default_strategy="hybrid_staged",
        indexing_tier="tiered_realtime",
        enable_motion_sampling=True,
        unload_after_index=False,
        enable_representative_ocr=True,
        enable_raft=True,
    )
    t_idx0 = time.perf_counter()
    gen_reports = []
    for c in gen_manifest["clips"]:
        r = eng_gen4.index_video(
            Path(c["clip_path"]),
            video_id=c["video_id"],
            camera_id="CAM-GEN_4S_CANONICAL",
            sample_every_seconds=4.0,
            enable_tiles=True,
            enable_ocr=True,
            expected_sha256=c["source_sha256"],
            representative_ocr_only=True,
            bypass_ocr_cache=True,
        )
        gen_reports.append(r)
    gen_idx_s = round(time.perf_counter() - t_idx0, 3)
    print(
        f"[Acc Index] gen_4s_canonical         | {len(gen_manifest['clips'])} clips in {gen_idx_s:6.2f}s | "
        f"obs={sum(r['observations_indexed'] for r in gen_reports)} "
        f"active={sum(r['active_frames_processed'] for r in gen_reports)}/"
        f"{sum(r['frames_sampled_at_stride'] for r in gen_reports)}",
        flush=True,
    )
    out["gen_4s_canonical"] = {
        "sample_every_seconds": 4.0,
        "reused_preserved_index": False,
        "index_total_s": gen_idx_s,
        "indexing_reports": gen_reports,
        "hybrid_staged_uncached": _evaluate_cuda_verified(
            eng_gen4, gen_manifest, strategy="hybrid_staged", camera_id="CAM-GEN_4S_CANONICAL", cold_unload_before_first=False
        ),
        "fixed4_diverse_uncached": _evaluate_cuda_verified(
            eng_gen4, gen_manifest, strategy="fixed4_diverse", camera_id="CAM-GEN_4S_CANONICAL", cold_unload_before_first=False
        ),
    }
    return out


def main() -> None:
    if not PRESERVED_LOG.is_file():
        raise FileNotFoundError(f"Preserved Wave-1 log missing: {PRESERVED_LOG}")

    dev_manifest = json.loads(DEV_MANIFEST.read_bytes())
    gen_manifest = json.loads(GEN_MANIFEST.read_bytes())

    sam_parity, wave1_ablation = _parse_preserved_wave1(PRESERVED_LOG)
    print(
        f"[Preserved Wave-1] Parsed {len(sam_parity['frames'])} SAM parity frames "
        f"(agg speedup={sam_parity['aggregate']['aggregate_speedup_x']}x, "
        f"min_IoU={sam_parity['aggregate']['global_min_mask_iou']}) & "
        f"{len(wave1_ablation)} ablation configs ({list(wave1_ablation.keys())})",
        flush=True,
    )

    # STRICT fail-fast CUDA manager: NEVER allow silent CPU fallback in GPU benchmarks!
    gpu_mgr = GPUResourceManager(vram_budget_mb=5800.0, allow_cpu_fallback=False, headroom_mb=512.0)
    pool = GateD2ModelPool(gpu_manager=gpu_mgr)

    wave2_ablation = run_wave2_ablation(pool)
    wave1_ablation["F_plus_wave2_io_roi_batch"] = wave2_ablation
    accuracy = run_unfinished_cuda_accuracy(pool, dev_manifest, gen_manifest)

    report = {
        "schema_version": "jarvistrace-perf-ablation-accuracy-v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fail_fast_cpu_fallback_disabled": True,
        "gpu_nvml": read_nvml_stats(),
        "model_versions": pinned_model_manifest(),
        "sam_parity": sam_parity,
        "indexing_ablation": wave1_ablation,
        "accuracy_parity": accuracy,
    }
    out_file = OUT_ROOT / "ablation_and_accuracy.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete CUDA-verified ablation & accuracy parity report -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
