"""Verify consistency between live Gate D.2 code pins and docs/rd/PHYSICAL_EVALUATION_FREEZE.json.

Must be executed before opening any sealed physical CCTV evaluation dataset to confirm
zero drift in pinned model revisions, thresholds, or intake/scoring governance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from src.fine_grained.d2_models import (
    GATE_D2_STACK_VERSION,
    GDINO_REPO,
    GDINO_REV,
    OMDET_REPO,
    OMDET_REV,
    PPOCRV6_DET_REV,
    PPOCRV6_REC_REV,
    QWEN_VL_REPO,
    QWEN_VL_REV,
    RAFT_SHA256,
    SAM2_REPO,
    SAM2_REV,
    SIGLIP2_384_REPO,
    SIGLIP2_384_REV,
)
from tools.gate_d_intake import FIELDS, TAKES

FREEZE_PATH = Path("docs/rd/PHYSICAL_EVALUATION_FREEZE.json")


def verify_freeze(freeze_path: Path = FREEZE_PATH) -> dict[str, object]:
    raw = freeze_path.read_bytes()
    doc = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()

    stack = doc["frozen_model_stack"]
    checks = [
        ("stack_version", stack["stack_version"] == GATE_D2_STACK_VERSION),
        ("omdet_pin", (stack["detector_primary"]["repo_id"], stack["detector_primary"]["revision"]) == (OMDET_REPO, OMDET_REV)),
        ("gdino_pin", (stack["detector_specialist"]["repo_id"], stack["detector_specialist"]["revision"]) == (GDINO_REPO, GDINO_REV)),
        ("sam2_pin", (stack["segmentation"]["repo_id"], stack["segmentation"]["revision"]) == (SAM2_REPO, SAM2_REV)),
        ("siglip2_pin", (stack["semantic_embedder"]["repo_id"], stack["semantic_embedder"]["revision"]) == (SIGLIP2_384_REPO, SIGLIP2_384_REV)),
        ("qwen_pin", (stack["visual_verifier"]["repo_id"], stack["visual_verifier"]["revision"]) == (QWEN_VL_REPO, QWEN_VL_REV)),
        ("ppocrv6_pin", (stack["ocr"]["det_revision"], stack["ocr"]["rec_revision"]) == (PPOCRV6_DET_REV, PPOCRV6_REC_REV)),
        ("raft_pin", stack["optical_flow"]["weights_sha256"] == RAFT_SHA256),
        ("takes_count_21", len(TAKES) == int(doc["protocol_requirements"]["recordings_required"]) == 21),
        ("annotation_fields_exact", list(FIELDS) == list(doc["protocol_requirements"]["annotation_spec"]["required_annotation_fields"])),
        ("sealed_unopened", doc["governance"]["sealed_dataset_opened"] is False),
        ("no_level5_premature", doc["governance"]["level_5_claim_permitted_before_pass"] is False),
        ("no_comotion_carry", doc["frozen_thresholds_and_rules"]["co_motion_upgraded_to_carrying"] is False),
        ("color_gate_enabled", doc["frozen_thresholds_and_rules"]["enforce_can_resolve_color_for_color_queries"] is True),
    ]
    failed = [name for name, ok in checks if not ok]
    if failed:
        raise ValueError(f"Physical evaluation freeze drift detected: {failed}")
    return {
        "status": "FROZEN_VERIFIED",
        "freeze_file": str(freeze_path),
        "freeze_sha256": digest,
        "checks_passed": len(checks),
        "recordings_required": 21,
        "sessions_required": 6,
    }


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else FREEZE_PATH
    print(json.dumps(verify_freeze(p), indent=2))
