"""Comprehensive pre-evaluation freeze verifier for Gate D.2 sealed physical CCTV validation.

Verifies EVERY critical contract directly against live runtime code, behavioral threshold
boundaries, auxiliary weight SHA-256 digests, sampling/runtime defaults, Level 5 acceptance
criteria, Tapo C200 protocol rules, and exact SHA-256 hashes of all 16 frozen runtime and
scorer source files. Fails closed on any single mismatch.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys
from typing import Any

from src.fine_grained.d2_indexing_service import GateD2IndexingService
from src.fine_grained.d2_models import (
    D2_PRIMARY_PROMPTS,
    D2_UNFAMILIAR_PROMPTS,
    GATE_D2_STACK_VERSION,
    GDINO_REPO,
    GDINO_REV,
    OMDET_REPO,
    OMDET_REV,
    PPOCRV6_DET_REV,
    PPOCRV6_EXPECTED_SHA256,
    PPOCRV6_REC_REV,
    QWEN_VL_REPO,
    QWEN_VL_REV,
    RAFT_SHA256,
    SAM2_REPO,
    SAM2_REV,
    SIGLIP2_384_REPO,
    SIGLIP2_384_REV,
    OfflinePPOCRv6Adapter,
    resolve_aux_models_dir,
)
from src.fine_grained.d2_search_service import GateD2RuntimeEngine, GateD2SearchService
from src.fine_grained.evidence_association import (
    evaluate_dual_view_confirmation,
    evaluate_grounded_spatial_relation,
    is_observation_eligible,
    select_adaptive_diverse_shortlist,
)
from src.fine_grained.gpu_manager import get_gpu_manager
from tools.gate_d_intake import ALLOWED_FRAME_RATES, FIELDS, TAKES
from tools.gate_d_joint import localize

FREEZE_PATH = Path("docs/rd/PHYSICAL_EVALUATION_FREEZE.json")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_runtime_thresholds(rules: dict[str, Any]) -> list[tuple[str, bool]]:
    """Probe live runtime functions and signatures at exact frozen threshold boundaries."""
    checks: list[tuple[str, bool]] = []

    # 1. Staged verification defaults & shortlist signature
    sig_search = inspect.signature(GateD2SearchService.__init__)
    sig_shortlist = inspect.signature(select_adaptive_diverse_shortlist)
    checks.append(("rule_verification_strategy", sig_search.parameters["default_strategy"].default == rules["verification_strategy"] == "hybrid_staged"))
    checks.append(("rule_stage1_budget", sig_shortlist.parameters["stage1_budget"].default == rules["stage1_distinct_track_budget"] == 4))
    checks.append(("rule_stage2_budget", sig_shortlist.parameters["max_budget"].default == rules["stage2_max_distinct_track_budget"] == 12))

    # 2. Eligibility boundaries (SAM >= 0.50, fraction >= 0.50, can_resolve_color enforced)
    good_q = {"can_resolve_category": True, "can_resolve_color": True, "can_resolve_small_marking": True}
    dim_q = {"can_resolve_category": True, "can_resolve_color": False, "can_resolve_small_marking": True}
    sam_min = float(rules["sam_score_min"])
    frac_min = float(rules["component_mask_fraction_min"])
    ok_sam_pass, _ = is_observation_eligible(good_q, sam_score=sam_min, component_fraction=frac_min, has_attached_component=False, requires_fine_detail=False, requires_ocr=False, primary_colors=[], markings=[])
    ok_sam_fail, _ = is_observation_eligible(good_q, sam_score=sam_min - 0.01, component_fraction=frac_min, has_attached_component=False, requires_fine_detail=False, requires_ocr=False, primary_colors=[], markings=[])
    ok_frac_fail, _ = is_observation_eligible(good_q, sam_score=sam_min, component_fraction=frac_min - 0.01, has_attached_component=False, requires_fine_detail=False, requires_ocr=False, primary_colors=[], markings=[])
    ok_color_fail, _ = is_observation_eligible(dim_q, sam_score=0.95, component_fraction=0.95, has_attached_component=False, requires_fine_detail=False, requires_ocr=False, primary_colors=["black"], markings=[])
    checks.append(("rule_sam_and_frac_min_live", ok_sam_pass is True and ok_sam_fail is False and ok_frac_fail is False))
    checks.append(("rule_color_visibility_gate_live", (ok_color_fail is False) == bool(rules["enforce_can_resolve_color_for_color_queries"])))

    # 3. Dual-view confirmation & boundary-halo contradiction boundaries
    c_both = float(rules["dual_view_comp_and_soft_min"])
    c_halo_comp = float(rules["dual_view_boundary_contradiction_comp_min"])
    c_halo_tight = float(rules["dual_view_boundary_contradiction_tight_min"])
    c_soft_rec = float(rules["soft_halo_protrusion_recovery_min"])
    dv_both_pass, _ = evaluate_dual_view_confirmation(vlm_comp_mask=c_both + 0.01, vlm_soft_mask=c_both + 0.01, vlm_tight=None, can_resolve_category=True, component_fraction=0.9)
    dv_halo_pass, _ = evaluate_dual_view_confirmation(vlm_comp_mask=c_halo_comp, vlm_soft_mask=0.10, vlm_tight=c_halo_tight, can_resolve_category=True, component_fraction=0.9)
    dv_halo_fail, _ = evaluate_dual_view_confirmation(vlm_comp_mask=c_halo_comp - 0.01, vlm_soft_mask=0.10, vlm_tight=c_halo_tight, can_resolve_category=True, component_fraction=0.9)
    dv_tight_fail, _ = evaluate_dual_view_confirmation(vlm_comp_mask=c_halo_comp, vlm_soft_mask=0.10, vlm_tight=c_halo_tight - 0.01, can_resolve_category=True, component_fraction=0.9)
    dv_soft_pass, _ = evaluate_dual_view_confirmation(vlm_comp_mask=0.10, vlm_soft_mask=c_soft_rec, vlm_tight=None, can_resolve_category=True, component_fraction=0.9)
    dv_soft_fail, _ = evaluate_dual_view_confirmation(vlm_comp_mask=0.10, vlm_soft_mask=c_soft_rec - 0.01, vlm_tight=None, can_resolve_category=True, component_fraction=0.9)
    checks.append(("rule_dual_view_boundaries_live", all([dv_both_pass, dv_halo_pass, not dv_halo_fail, not dv_tight_fail, dv_soft_pass, not dv_soft_fail])))

    # 4. Spatial co-planar baseline check live probe
    sp_ok = evaluate_grounded_spatial_relation([100, 300, 200, 450], [230, 300, 430, 450], "beside", frame_w=1280, frame_h=720)
    sp_amb = evaluate_grounded_spatial_relation([100, 80, 200, 180], [230, 450, 430, 620], "beside", frame_w=1280, frame_h=720)
    checks.append(("rule_spatial_coplanar_live", sp_ok["status"] == "verified" and sp_amb["status"] == "ambiguous_perspective"))

    # 5. Localization IoU >= 0.50 & unique GT match live probe
    loc_pass, _ = localize([0, 0, 5, 10], [{"object_id": "a", "bbox_xyxy": [0, 0, 10, 10]}])
    loc_amb, _ = localize([0, 0, 5, 10], [{"object_id": "a", "bbox_xyxy": [0, 0, 10, 10]}, {"object_id": "b", "bbox_xyxy": [0, 0, 10, 10]}])
    loc_low, _ = localize([0, 0, 4, 10], [{"object_id": "a", "bbox_xyxy": [0, 0, 10, 10]}])
    checks.append(("rule_localize_iou_0.5_unique_live", loc_pass == "a" and loc_amb is None and loc_low is None))

    # 6. Policy flags
    checks.append(("rule_no_comotion_carry", rules["co_motion_upgraded_to_carrying"] is False))
    checks.append(("rule_review_mode_separated", rules["uncertain_candidates_separated_in_review_mode"] is True))
    checks.append(("rule_valid_parent_sam_min", float(rules["valid_parent_sam_min_for_child_binding"]) == 0.50))
    checks.append(("rule_primary_color_floor", float(rules["primary_color_fraction_floor"]) == 0.14))
    checks.append(("rule_cover_illus_thresholds", float(rules["cover_illustration_vlm_min"]) == 0.50 and float(rules["cover_illustration_lower_white_min"]) == 0.015))
    checks.append(("rule_temporal_floors", float(rules["temporal_displacement_min_px"]) == 35.0 and float(rules["temporal_raft_flow_min_px"]) == 3.0 and float(rules["temporal_occupancy_l1_min"]) == 18.0))
    checks.append(("rule_track_reassoc_limits", int(rules["track_occlusion_reassoc_max_sample_gap"]) == 2 and float(rules["track_reassoc_appearance_cos_min"]) == 0.88))
    return checks


# Canonical LF SHA-256 of c47e5da:tools/gate_d_joint.py (original local file had 1 stray CR before Git LF normalization).
_CANONICAL_LF_SHA256_ALIASES: dict[tuple[str, str], str] = {
    (
        "tools/gate_d_joint.py",
        "d8dc5e99c407d2540fcfe4a196e1143e481fb908f89971b2627ad8af4c56fa28",
    ): "425b569ac7215661d1d121a986a7fc23c7a89447148db9c0d88bd43f64ae41ed",
}


def _matches_frozen_code_hash(path: Path, rel_path: str, expected_sha: str) -> bool:
    """Verify frozen source SHA-256 across Windows CRLF and POSIX LF Git checkouts without weakening tamper checks."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    lf_sha = hashlib.sha256(lf).hexdigest()
    candidates = {
        hashlib.sha256(raw).hexdigest(),
        lf_sha,
        hashlib.sha256(crlf).hexdigest(),
    }
    if expected_sha in candidates:
        return True
    alias_lf = _CANONICAL_LF_SHA256_ALIASES.get((rel_path, expected_sha))
    return alias_lf is not None and lf_sha == alias_lf


def verify_freeze(freeze_path: Path = FREEZE_PATH, *, check_aux_disk: bool = True) -> dict[str, Any]:
    raw = freeze_path.read_bytes()
    doc = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()

    stack = doc["frozen_model_stack"]
    sampling = doc["frozen_sampling_and_runtime"]
    rules = doc["frozen_thresholds_and_rules"]
    proto = doc["protocol_requirements"]
    scoring = doc["frozen_scoring_and_acceptance_criteria"]
    targets = scoring["level_5_acceptance_targets"]
    gov = doc["governance"]

    # Import scorer entrypoint & verify it exists and imports GateD2RuntimeEngine
    from tools import gate_d_physical
    has_d2_scorer = callable(getattr(gate_d_physical, "evaluate_sealed_bundle_with_gate_d2", None))

    # Inspect live runtime defaults
    sig_idx_init = inspect.signature(GateD2IndexingService.__init__)
    sig_idx_vid = inspect.signature(GateD2IndexingService.index_video)
    sig_eng_init = inspect.signature(GateD2RuntimeEngine.__init__)
    sig_ocr_init = inspect.signature(OfflinePPOCRv6Adapter.__init__)
    sig_gpu_mgr = inspect.signature(get_gpu_manager)

    # Check alembic migration 0013 revision string
    mig_txt = (REPO_ROOT / "migrations/versions/0013_d2_siglip768_and_association.py").read_text(encoding="utf-8")

    checks: list[tuple[str, bool]] = [
        # ---- Model stack pins & prompt cascades ----
        ("stack_version", stack["stack_version"] == GATE_D2_STACK_VERSION),
        ("omdet_pin", (stack["detector_primary"]["repo_id"], stack["detector_primary"]["revision"]) == (OMDET_REPO, OMDET_REV)),
        ("omdet_primary_prompts", tuple(stack["detector_primary"]["prompts"]) == D2_PRIMARY_PROMPTS),
        ("omdet_unfamiliar_prompts", tuple(stack["detector_unfamiliar_pass"]["prompts"]) == D2_UNFAMILIAR_PROMPTS),
        ("gdino_pin", (stack["detector_specialist"]["repo_id"], stack["detector_specialist"]["revision"]) == (GDINO_REPO, GDINO_REV)),
        ("nms_pin", float(stack["nms"]["iou_threshold"]) == 0.65 and int(stack["nms"]["max_proposals_per_frame"]) == 24 and stack["nms"]["preserve_cascade_order"] is True),
        ("sam2_pin", (stack["segmentation"]["repo_id"], stack["segmentation"]["revision"]) == (SAM2_REPO, SAM2_REV)),
        ("siglip2_pin", (stack["semantic_embedder"]["repo_id"], stack["semantic_embedder"]["revision"]) == (SIGLIP2_384_REPO, SIGLIP2_384_REV) and int(stack["semantic_embedder"]["embedding_dim"]) == 768),
        ("qwen_pin", (stack["visual_verifier"]["repo_id"], stack["visual_verifier"]["revision"]) == (QWEN_VL_REPO, QWEN_VL_REV)),
        ("ppocrv6_rev_pin", (stack["ocr"]["det_revision"], stack["ocr"]["rec_revision"]) == (PPOCRV6_DET_REV, PPOCRV6_REC_REV)),
        ("ppocrv6_sha256_pin", stack["ocr"]["expected_sha256"] == PPOCRV6_EXPECTED_SHA256),
        ("ppocrv6_fail_closed_default", sig_ocr_init.parameters["allow_fallback"].default is False and stack["ocr"]["fail_closed_when_missing"] is True),
        ("raft_pin", stack["optical_flow"]["weights_sha256"] == RAFT_SHA256),
        # ---- Sampling & runtime configuration ----
        ("sampling_stride_default", float(sig_idx_vid.parameters["sample_every_seconds"].default) == float(sampling["sample_every_seconds"]) == 2.0),
        ("sampling_max_frames_default", int(sig_idx_vid.parameters["max_frames"].default) == int(sampling["max_frames"]) == 120),
        ("runtime_detector_mode_default", sig_idx_init.parameters["detector_mode"].default == sig_eng_init.parameters["detector_mode"].default == sampling["detector_mode"] == "dual"),
        ("runtime_rep_ocr_default", sig_idx_init.parameters["enable_representative_ocr"].default is True and sampling["enable_representative_ocr"] is True),
        ("runtime_raft_default", sig_idx_init.parameters["enable_raft"].default is True and sampling["enable_raft"] is True),
        ("runtime_vram_budget_default", float(sig_gpu_mgr.parameters["vram_budget_mb"].default) == float(sampling["vram_budget_mb"]) == 5800.0),
        ("runtime_alembic_head", f'revision = "{sampling["alembic_schema_head"]}"' in mig_txt),
        # ---- Protocol & Tapo C200 spec alignment ----
        ("takes_count_21", len(TAKES) == int(proto["recordings_required"]) == 21),
        ("sessions_count_6", int(proto["sessions_required"]) == 6 and len(proto["session_codes"]) == 6),
        ("tapo_frame_rates_exact", tuple(proto["video_spec"]["frame_rates_cfr"]) == ALLOWED_FRAME_RATES == (15, 20, 24, 25, 30)),
        ("audio_disabled_required", proto["video_spec"]["audio_allowed"] is False),
        ("annotation_fields_exact", list(FIELDS) == list(proto["annotation_spec"]["required_annotation_fields"])),
        ("scorer_entrypoint_wired", has_d2_scorer and proto["annotation_spec"]["scorer_entrypoint"] == "tools.gate_d_physical.evaluate_sealed_bundle_with_gate_d2"),
        # ---- Acceptance criteria ----
        ("acceptance_category_r5_95", float(targets["clearly_visible_category_recall_at_5_min"]) == 0.95),
        ("acceptance_fine_grained_r5_85", float(targets["sufficiently_visible_fine_grained_recall_at_5_min"]) == 0.85),
        ("acceptance_neg_far_5pct", float(targets["negative_query_false_acceptance_rate_max"]) == 0.05),
        ("acceptance_wrong_box_2pct", float(targets["wrong_box_attribution_rate_max"]) == 0.02),
        ("acceptance_p95_5s", float(targets["indexed_search_p95_latency_seconds_max"]) == 5.0),
        ("acceptance_pts_err_0.5s", float(targets["playback_timestamp_error_seconds_max"]) == 0.50),
        ("acceptance_honesty_flags", targets["zero_fabricated_visual_details"] is True and targets["zero_unauthorized_camera_access"] is True and targets["unobservable_cases_reported_separately"] is True),
        ("scoring_strict_rules", float(scoring["localization_iou_min"]) == 0.50 and scoring["unique_gt_match_required"] is True and scoring["single_observation_joint_credit_only"] is True),
        # ---- Governance ----
        ("gov_sealed_unopened", gov["sealed_dataset_opened"] is False),
        ("gov_no_post_open_tuning", gov["threshold_tuning_permitted_after_opening"] is False),
        ("gov_no_commercial_before_pass", gov["commercial_deployment_permitted_before_pass"] is False),
        ("gov_no_level5_premature", gov["level_5_claim_permitted_before_pass"] is False),
        ("gov_no_biometrics", gov["biometric_or_person_identity_prohibited"] is True),
    ]

    # ---- Live runtime threshold behavioral checks ----
    checks.extend(_verify_runtime_thresholds(rules))

    # ---- Auxiliary ONNX / RAFT checkpoint SHA-256 verification on disk ----
    if check_aux_disk:
        aux_dir = resolve_aux_models_dir()
        raft_path = aux_dir / "raft.pth"
        checks.append(("disk_raft_sha256", raft_path.is_file() and _sha256_file(raft_path) == RAFT_SHA256))
        for task, folder_name in (("det", "small_det"), ("rec", "small_rec")):
            for fname, expected_sha in PPOCRV6_EXPECTED_SHA256[task].items():
                p_aux = aux_dir / folder_name / fname
                checks.append((f"disk_ppocrv6_{task}_{fname}", p_aux.is_file() and _sha256_file(p_aux) == expected_sha))

    # ---- Exact SHA-256 verification of all 16 frozen runtime & scorer source files ----
    code_hashes: dict[str, str] = doc.get("frozen_code_sha256") or {}
    checks.append(("frozen_code_file_count_16", len(code_hashes) == 16))
    for rel_path, expected_sha in sorted(code_hashes.items()):
        fp = REPO_ROOT / rel_path
        ok = fp.is_file() and _matches_frozen_code_hash(fp, rel_path, expected_sha)
        checks.append((f"code_sha256:{rel_path}", ok))

    failed = [name for name, ok in checks if not ok]
    if failed:
        raise ValueError(f"Physical evaluation freeze drift detected ({len(failed)} failed): {failed}")

    return {
        "status": "FROZEN_VERIFIED",
        "freeze_version": doc["freeze_version"],
        "freeze_file": str(freeze_path),
        "freeze_sha256": digest,
        "checks_passed": len(checks),
        "code_files_verified": len(code_hashes),
        "recordings_required": int(proto["recordings_required"]),
        "sessions_required": int(proto["sessions_required"]),
    }


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else FREEZE_PATH
    print(json.dumps(verify_freeze(p), indent=2))
