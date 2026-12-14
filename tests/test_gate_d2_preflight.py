"""Preflight verification tests for Gate D.2 sealed physical scorer, freeze lock v2, and Tapo C200 intake rules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.eval_lab.interfaces import Detection
from src.fine_grained.d2_models import GateD2ModelPool, SIGLIP2_384_VERSION
from src.fine_grained.d2_search_service import GateD2RuntimeEngine
from src.fine_grained.gpu_manager import GPUResourceManager
from tools.gate_d_intake import ALLOWED_FRAME_RATES, TAKES, validate_set
from tools.gate_d_physical import evaluate_sealed_bundle_with_gate_d2
from tools.gate_d2_physical_freeze import FREEZE_PATH, verify_freeze


def test_freeze_v2_passes_live_and_fails_closed_on_tamper(tmp_path: Path) -> None:
    res = verify_freeze(FREEZE_PATH)
    assert res["status"] == "FROZEN_VERIFIED"
    assert res["freeze_version"] == "gate-d2-physical-freeze-v2"
    assert res["code_files_verified"] == 16
    assert res["checks_passed"] >= 70

    # Tampering ANY threshold, model pin, sampling config, acceptance target, or code hash must fail closed!
    base = json.loads(FREEZE_PATH.read_bytes())
    mutations = [
        ("threshold", lambda d: d["frozen_thresholds_and_rules"].__setitem__("dual_view_boundary_contradiction_comp_min", 0.75)),
        ("model_rev", lambda d: d["frozen_model_stack"]["semantic_embedder"].__setitem__("revision", "0" * 40)),
        ("sampling", lambda d: d["frozen_sampling_and_runtime"].__setitem__("sample_every_seconds", 4.0)),
        ("acceptance", lambda d: d["frozen_scoring_and_acceptance_criteria"]["level_5_acceptance_targets"].__setitem__("negative_query_false_acceptance_rate_max", 0.20)),
        ("code_hash", lambda d: d["frozen_code_sha256"].__setitem__("src/fine_grained/d2_search_service.py", "f" * 64)),
    ]
    for tag, mut in mutations:
        bad = json.loads(json.dumps(base))
        mut(bad)
        p = tmp_path / f"tampered_{tag}.json"
        p.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="freeze drift detected"):
            verify_freeze(p)


def test_tapo_c200_15fps_accepted_by_intake_and_invalid_rates_rejected() -> None:
    assert ALLOWED_FRAME_RATES == (15, 20, 24, 25, 30)
    # 21 sealed Tapo C200 clips at native 15 fps must pass validate_set()
    clips_15 = {
        f"sha_{i}": {
            "sha256": f"sha_{i}", "protocol": p, "session": p, "lighting": l, "take": t,
            "split": "sealed", "timezone": "Africa/Lagos", "rate": "15/1", "width": 1920, "height": 1080, "duration": 75.0,
        }
        for i, (p, l, t) in enumerate(TAKES)
    }
    validate_set(clips_15)

    # 10 fps (below Tapo C200 native floor) must fail closed!
    clips_10 = json.loads(json.dumps(clips_15))
    clips_10["sha_0"]["rate"] = "10/1"
    with pytest.raises(ValueError, match="Tapo C200"):
        validate_set(clips_10)


def test_sealed_physical_scorer_invokes_actual_gate_d2_runtime_engine(tmp_path: Path) -> None:
    """Prove tools.gate_d_physical.evaluate_sealed_bundle_with_gate_d2 runs GateD2RuntimeEngine & strict scoring."""
    bundle = tmp_path / "sealed_mini"
    bundle.mkdir()
    clip_path = bundle / "S01_standard_main.mp4"

    # Write a tiny 6-second 15fps synthetic clip strictly for unit-testing the scorer pipeline
    fps = 15.0
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for _ in range(90):
        frame = np.full((240, 320, 3), 185, dtype=np.uint8)
        frame[40:170, 40:180] = (180, 70, 30)  # blue notebook
        frame[75:125, 50:170] = (245, 245, 245)
        cv2.putText(frame, "SEN 403", (55, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
        writer.write(frame)
    writer.release()
    sha = hashlib.sha256(clip_path.read_bytes()).hexdigest()

    # Build valid sealed sheets (positive OCR query + negative absent query + unresolved uncertain query)
    (bundle / "clips.csv").write_text(
        "file,protocol,session,setup,split,lighting,take,timezone\n"
        "S01_standard_main.mp4,S01,S01,ROOM-A,sealed,standard,main,Africa/Lagos\n",
        encoding="utf-8",
    )
    queries = [
        {"sha256": sha, "query_id": "q_pos", "description": "Find a notebook labeled SEN 403", "required_attributes": ["label"], "required_action": None},
        {"sha256": sha, "query_id": "q_neg", "description": "Find an umbrella", "required_attributes": [], "required_action": None},
        {"sha256": sha, "query_id": "q_unc", "description": "Find a tiny distant sticker", "required_attributes": ["sticker"], "required_action": None},
    ]
    (bundle / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8")

    # Annotate on the exact 2.0s grid (frames 0, 30, 60 at 15fps)
    def _rows(reviewer: str) -> list[dict]:
        rows = []
        for fr in (0, 30, 60):
            rows.append({
                "sha256": sha, "query_id": "q_pos", "description": "Find a notebook labeled SEN 403",
                "state": "visible", "object_id": "nb_sen403", "category": "notebook",
                "frame": fr, "start_s": 0.0, "end_s": 6.0, "box": [40.0, 40.0, 180.0, 170.0],
                "attributes": {"label": "SEN 403"}, "action": None, "movement_start_s": None, "movement_end_s": None,
                "feature_px": 90.0, "distance_m": 2.5, "ruler_px": 150.0, "reviewer": reviewer, "full_review": True,
            })
        rows.append({
            "sha256": sha, "query_id": "q_neg", "description": "Find an umbrella",
            "state": "absent", "object_id": None, "category": None, "frame": None,
            "start_s": None, "end_s": None, "box": None, "attributes": None, "action": None,
            "movement_start_s": None, "movement_end_s": None, "feature_px": None, "distance_m": None,
            "ruler_px": None, "reviewer": reviewer, "full_review": True,
        })
        rows.append({
            "sha256": sha, "query_id": "q_unc", "description": "Find a tiny distant sticker",
            "state": "unreadable", "object_id": None, "category": None, "frame": None,
            "start_s": None, "end_s": None, "box": None, "attributes": None, "action": None,
            "movement_start_s": None, "movement_end_s": None, "feature_px": None, "distance_m": None,
            "ruler_px": None, "reviewer": reviewer, "full_review": True,
        })
        return rows

    for fname, rev in (("review-a.jsonl", "revA"), ("review-b.jsonl", "revB"), ("reconciled.jsonl", "reconciled")):
        (bundle / fname).write_text("\n".join(json.dumps(r) for r in _rows(rev)) + "\n", encoding="utf-8")

    sheets = {
        n: hashlib.sha256((bundle / n).read_bytes()).hexdigest()
        for n in ("clips.csv", "queries.jsonl", "review-a.jsonl", "review-b.jsonl", "reconciled.jsonl")
    }
    seal = {
        "version": "D1",
        "clips": {
            sha: {
                "file": "S01_standard_main.mp4", "protocol": "S01", "session": "S01", "setup": "ROOM-A",
                "split": "sealed", "lighting": "standard", "take": "main", "timezone": "Africa/Lagos",
                "sha256": sha, "duration": 6.0, "width": 320, "height": 240, "codec": "h264", "rate": "15/1",
            }
        },
        "sheets": sheets,
        "disagreement": False,
    }
    (bundle / "object-seal.json").write_text(json.dumps(seal), encoding="utf-8")

    # Stub only model weights inside the REAL GateD2RuntimeEngine so the test verifies genuine engine orchestration
    class _Det:
        model_id = "stub-det"
        def load(self) -> None: pass
        def unload(self) -> None: pass
        def detect(self, rgb, prompts=(), conf_threshold=0.18):
            return [Detection(bbox_xyxy=(40.0, 40.0, 180.0, 170.0), confidence=0.92, label="notebook", source_model="stub-det")]

    class _Seg:
        model_id = "stub-sam2"
        def load(self) -> None: pass
        def unload(self) -> None: pass
        def segment_box(self, rgb, box):
            m = np.zeros(rgb.shape[:2], dtype=bool)
            x1, y1, x2, y2 = [int(v) for v in box]
            m[y1:y2, x1:x2] = True
            return m, 0.96

    class _Emb:
        model_id = SIGLIP2_384_VERSION
        embedding_dim = 768
        def load(self) -> None: pass
        def unload(self) -> None: pass
        def encode_images(self, imgs, batch_size=16):
            v = np.zeros((len(imgs), 768), dtype=np.float32); v[:, 0] = 1.0; return v
        def encode_texts(self, txts):
            v = np.zeros((len(txts), 768), dtype=np.float32)
            for i, t in enumerate(txts):
                v[i, 1 if "umbrella" in t.lower() else 0] = 1.0
            return v

    class _Ver:
        model_id = "stub-qwen"
        def load(self) -> None: pass
        def unload(self) -> None: pass
        def score(self, q, imgs):
            return [0.001 if ("umbrella" in q.lower() or "tiny" in q.lower()) else 0.98 for _ in imgs]

    class _Ocr:
        model_id = "stub-ocr"
        def load(self) -> None: pass
        def read_text(self, rgb): return "SEN 403"

    def _factory(store, art_dir):
        pool = GateD2ModelPool(
            gpu_manager=GPUResourceManager(vram_budget_mb=4096.0),
            detector_primary=_Det(), detector_specialist=_Det(), segmenter=_Seg(),
            embedder=_Emb(), verifier=_Ver(), ocr=_Ocr(),
        )
        return GateD2RuntimeEngine(store, models=pool, artifacts_root=art_dir, detector_mode="omdet_only", enable_raft=False)

    out_report = tmp_path / "sealed_report.json"
    rep = evaluate_sealed_bundle_with_gate_d2(bundle, out_json=out_report, engine_factory=_factory)
    assert rep["engine_class"] == "GateD2RuntimeEngine"
    assert rep["freeze_verification"]["status"] == "FROZEN_VERIFIED"
    assert rep["summary"]["visible_total"] == 1
    assert rep["summary"]["overall_recall_at_1"] == 1.0
    assert rep["summary"]["fine_grained_recall_at_5"] == 1.0
    assert rep["summary"]["absent_total"] == 1
    assert rep["summary"]["negative_far"] == 0.0
    assert rep["summary"]["unresolved_reported_separately"] == 1
    assert rep["summary"]["wrong_box_count"] == 0
    assert out_report.is_file()
