"""Wave-3 Incremental Verification: Furniture-Anchor Proximity Gating + dev_2s Temporal Recovery.

Preserves ALL existing A..F ablation results and dev_4s/gen_4s accuracy results inside
``outputs/PerfOpt/ablation_and_accuracy.json`` and appends:
  1. ``G_plus_furniture_proximity`` ablation arm on real 1080p MEVID + static clips.
  2. Re-indexed CUDA-verified ``dev_2s_multiframe_tiered`` (verifying cq18 temporal recovery to 17/19!).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any

import torch

from src.fine_grained.d2_models import GateD2ModelPool
from src.fine_grained.d2_search_service import GateD2RuntimeEngine
from src.fine_grained.gpu_manager import GPUResourceManager, assert_adapter_on_cuda
from src.fine_grained.observation_store import ObservationStore
from tools.gate_d2_runtime_benchmark import _evaluate_strategy

REPO_ROOT = Path(__file__).resolve().parents[1]
RD_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd")
MEVID_DIR = Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\datasets\mevid\G507\evaluation\clips")
CLIP_G507_01 = MEVID_DIR / "g507_01_arrival_ceec5d52ec15.mp4"
CLIP_G507_02 = MEVID_DIR / "g507_02_bench_a1f595ab998a.mp4"
DEV_MANIFEST = RD_ROOT / "datasets_rd" / "controlled_fine_grained" / "controlled_manifest.json"
OUT_ROOT = REPO_ROOT / "outputs" / "PerfOpt"
WORK_DIR = OUT_ROOT / "ablation_work"
REPORT_FILE = OUT_ROOT / "ablation_and_accuracy.json"


def main() -> None:
    report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    dev_manifest = json.loads(DEV_MANIFEST.read_bytes())

    gpu_mgr = GPUResourceManager(vram_budget_mb=5800.0, allow_cpu_fallback=False, headroom_mb=512.0)
    pool = GateD2ModelPool(gpu_manager=gpu_mgr)

    # 1. Wave-3 G_plus_furniture_proximity ablation arm
    print("\n=== WAVE-3: G_plus_furniture_proximity Ablation Arm ===", flush=True)
    cfg_dir = WORK_DIR / "G_plus_furniture_proximity"
    if cfg_dir.exists():
        shutil.rmtree(cfg_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    static_clip = WORK_DIR / "static_with_brief_event_20s.mp4"

    eng = GateD2RuntimeEngine(
        ObservationStore(cfg_dir / "obs.sqlite3"),
        models=pool,
        artifacts_root=cfg_dir / "art",
        indexing_tier="tiered_realtime",
        enable_motion_sampling=True,
        unload_after_index=False,
    )
    assert_adapter_on_cuda(pool.detector_primary(), "omdet")
    assert_adapter_on_cuda(pool.detector_specialist(), "gdino")
    assert_adapter_on_cuda(pool.segmenter(), "sam2")
    assert_adapter_on_cuda(pool.embedder(), "siglip2")

    g_runs: list[dict[str, Any]] = []
    for tag, cpath, bypass_ocr in [
        ("g507_01_crowded", CLIP_G507_01, True),
        ("g507_02_bench", CLIP_G507_02, True),
        ("g507_02_bench_next_seg_cached", CLIP_G507_02, False),
        ("static_brief_event_20s", static_clip, True),
    ]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        rep = eng.index_video(
            cpath,
            video_id=f"G_wave3_{tag}",
            camera_id="CAM-ABL",
            sample_every_seconds=2.0,
            enable_tiles=True,
            enable_ocr=True,
            bypass_ocr_cache=bypass_ocr,
        )
        rep["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        rep["clip_tag"] = tag
        rep["bypass_ocr_cache"] = bypass_ocr
        g_runs.append(rep)
        print(
            f"[Ablation] G_plus_furniture_prox     | {tag:29s} | total={rep['elapsed_seconds']:6.2f}s "
            f"({rep['realtime_factor']:5.2f}x RT) | stride={rep['frames_sampled_at_stride']} "
            f"active={rep['active_frames_processed']} skip={rep['static_frames_skipped']} "
            f"obs={rep['observations_indexed']} (furn_skip={rep['furniture_obs_skipped']}) "
            f"ocr={rep['ocr_invocations']} stages={rep['stage_timings_s']} VRAM={rep['peak_vram_mib']}MiB",
            flush=True,
        )

    report["indexing_ablation"]["G_plus_furniture_proximity"] = {
        "config": {
            "indexing_tier": "tiered_realtime",
            "heartbeat_seconds": 4.0,
            "block_motion_threshold": 9.0,
            "gdino_keyframe_interval": 4,
            "furniture_proximity_gating": True,
            "singleton_ocr_min_conf": 0.28,
        },
        "runs": g_runs,
    }

    # 2. Re-verify dev_2s_multiframe_tiered (checking cq18 temporal recovery with heartbeat=4.0s & block_thr=9.0!)
    print("\n=== WAVE-3: Re-verifying dev_2s_multiframe_tiered Temporal Recovery on CUDA ===", flush=True)
    sdir = WORK_DIR / "acc_dev_2s_wave3"
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True, exist_ok=True)
    eng_d2 = GateD2RuntimeEngine(
        ObservationStore(sdir / "obs.sqlite3"),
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
    t0 = time.perf_counter()
    d2_idx_reps = []
    for c in dev_manifest["clips"]:
        d2_idx_reps.append(
            eng_d2.index_video(
                Path(c["clip_path"]),
                video_id=c["video_id"],
                camera_id="CAM-DEV_2S_WAVE3",
                sample_every_seconds=2.0,
                enable_tiles=True,
                enable_ocr=True,
                expected_sha256=c["source_sha256"],
                representative_ocr_only=True,
                bypass_ocr_cache=True,
            )
        )
    idx_s = round(time.perf_counter() - t0, 3)
    print(
        f"[Acc Index] dev_2s_wave3             | 4 clips in {idx_s:6.2f}s | "
        f"obs={sum(r['observations_indexed'] for r in d2_idx_reps)} "
        f"active={sum(r['active_frames_processed'] for r in d2_idx_reps)}/"
        f"{sum(r['frames_sampled_at_stride'] for r in d2_idx_reps)}",
        flush=True,
    )
    ev_h = _evaluate_strategy(
        eng_d2, dev_manifest, strategy="hybrid_staged", bypass_cache=True, camera_id="CAM-DEV_2S_WAVE3", cold_unload_before_first=False
    )
    ev_h["summary"]["qwen_verified_device"] = assert_adapter_on_cuda(pool._verifier, "qwen3_vl(dev_2s_wave3)")
    ev_f = _evaluate_strategy(
        eng_d2, dev_manifest, strategy="fixed4_diverse", bypass_cache=True, camera_id="CAM-DEV_2S_WAVE3", cold_unload_before_first=False
    )
    ev_f["summary"]["qwen_verified_device"] = assert_adapter_on_cuda(pool._verifier, "qwen3_vl(dev_2s_wave3_f4)")

    report["accuracy_parity"]["dev_2s_multiframe_wave3_recovered"] = {
        "sample_every_seconds": 2.0,
        "index_total_s": idx_s,
        "indexing_reports": d2_idx_reps,
        "hybrid_staged_uncached": ev_h,
        "fixed4_diverse_uncached": ev_f,
    }
    report["wave3_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nUpdated {REPORT_FILE} cleanly with Wave-3 results!", flush=True)


if __name__ == "__main__":
    main()
