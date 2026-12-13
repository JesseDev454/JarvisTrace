"""Unit tests for Gate D.1 Evidence Association, Non-Destructive Masking, Spatial & Temporal Reasoning.

All unit fixtures use minimal synthetic arrays/boxes strictly isolated from benchmark datasets.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.fine_grained.evidence_association import (
    associate_frame_observations,
    build_multi_observation_tracks,
    build_observation_views,
    classify_box_relationship,
    classify_product_outcome,
    corroborate_temporal_components,
    evaluate_grounded_spatial_relation,
    evaluate_temporal_state_transition,
    extract_component_preserving_attributes,
    select_adaptive_diverse_shortlist,
)


def test_scene_background_and_supporting_container_do_not_erase_object() -> None:
    rgb = np.full((200, 300, 3), 40, dtype=np.uint8)
    # Foreground backpack-like patch at [100, 60, 180, 150]
    rgb[60:150, 100:180] = [25, 25, 30]
    rgb[95:102, 110:170] = [220, 30, 30]  # red horizontal zipper

    sam_parent = np.zeros((200, 300), dtype=bool)
    sam_parent[60:150, 100:180] = True

    frame_obs = [
        {"id": 0, "box": [100, 60, 180, 150], "label": "backpack"},
        {"id": 1, "box": [80, 30, 200, 190], "label": "chair"},        # supporting container
        {"id": 2, "box": [1, 1, 299, 199], "label": "notebook"},       # giant scene background box
        {"id": 3, "box": [110, 90, 170, 140], "label": "pocket"},      # interior component
    ]
    graph = associate_frame_observations(frame_obs, {0: sam_parent}, 300, 200)
    rec = graph[0]
    assert len(rec["supporting_containers"]) == 1 and rec["supporting_containers"][0]["other_id"] == 1
    assert len(rec["interior_components"]) == 1 and rec["interior_components"][0]["other_id"] == 3
    assert rec["independent_neighbors"] == []

    # Chair must NEVER absorb the portable backpack sitting on it as an interior component!
    chair_rec = graph[1]
    assert chair_rec["interior_components"] == []
    assert any(nb["other_id"] == 0 for nb in chair_rec["independent_neighbors"])

    views = build_observation_views(
        rgb, [100, 60, 180, 150], sam_parent, rec,
        all_other_boxes_for_baseline=[[80, 30, 200, 190], [1, 1, 299, 199], [110, 90, 170, 140]],
    )
    # Gate D destructive baseline erased 100%; component-preserving mask retains 100% + red zipper!
    assert views["gate_d_destructive_fraction"] == 0.0
    assert views["component_fraction"] == 1.0
    attrs = extract_component_preserving_attributes(
        views["component_preserving_mask"], views["component_keep"],
        obs_id=0, source_sha256="unit", frame=0, extended_box=views["extended_box"],
        mask_hash=views["hashes"]["component_mask"],
    )
    assert attrs["red_horiz_bar"] is True


def test_containment_alone_outside_sam_silhouette_rejected() -> None:
    # Box is inside parent's bounding rectangle, but parent's SAM mask is False at that corner
    sam_parent = np.zeros((200, 200), dtype=bool)
    sam_parent[40:160, 40:120] = True  # left half only
    rel = classify_box_relationship(
        [40, 40, 160, 160], [125, 125, 155, 155],
        parent_label="laptop", other_label="charger",
        parent_mask_full=sam_parent, frame_w=200, frame_h=200,
    )
    assert rel["relation"] == "independent_neighbor"
    assert rel["mask_action"] == "exclude_neighbor"

    # Containment without a SAM mask must ALSO never claim interior component ownership
    rel_nomask = classify_box_relationship(
        [40, 40, 160, 160], [60, 60, 90, 90],
        parent_label="laptop", other_label="sticker",
        parent_mask_full=None, frame_w=200, frame_h=200,
    )
    assert rel_nomask["relation"] == "independent_neighbor"
    assert rel_nomask["ownership_claim"] == "rejected_no_sam_mask"


def test_temporal_component_detachment_downgrades_coincidental_overlap() -> None:
    # Frame 0: parent at [100,100,300,250] overlaps child at [140,140,180,180].
    # Frame 16: parent moved to [500,100,700,250], while child box stayed behind at [140,140,180,180]!
    all_obs = [
        {"id": 0, "vid": "v1", "frame": 0, "box": [100, 100, 300, 250]},
        {"id": 1, "vid": "v1", "frame": 0, "box": [140, 140, 180, 180]},
        {"id": 2, "vid": "v1", "frame": 16, "box": [500, 100, 700, 250]},
        {"id": 3, "vid": "v1", "frame": 16, "box": [140, 140, 180, 180]},
    ]
    assoc_by_id = {
        0: {
            "interior_components": [{"other_id": 1, "other_box": [140, 140, 180, 180], "ownership_claim": "candidate_surface_feature"}],
            "attached_top_components": [],
        },
        2: {"interior_components": [], "attached_top_components": []},
    }
    tracks = [{"track_id": "v1::tr0", "member_ids": [0, 2]}]
    corroborate_temporal_components(all_obs, assoc_by_id, tracks)
    ch = assoc_by_id[0]["interior_components"][0]
    assert ch["temporal_corroborated"] is False
    assert ch["temporal_detached"] is True
    assert ch["ownership_claim"] == "detached_coincidental_overlap"


def test_independent_neighbor_strictly_excluded_no_color_leakage() -> None:
    rgb = np.full((120, 200, 3), 25, dtype=np.uint8)
    # Neighboring bright red object abutting right edge [90..150]
    rgb[20:100, 90:150] = [235, 25, 25]
    sam_parent = np.zeros((120, 200), dtype=bool)
    sam_parent[20:100, 20:105] = True
    sam_neighbor = np.zeros((120, 200), dtype=bool)
    sam_neighbor[20:100, 90:150] = True

    frame_obs = [
        {"id": 0, "box": [20, 20, 105, 100], "label": "laptop"},
        {"id": 1, "box": [90, 20, 150, 100], "label": "bottle"},
    ]
    graph = associate_frame_observations(frame_obs, {0: sam_parent, 1: sam_neighbor}, 200, 120)
    assert len(graph[0]["independent_neighbors"]) == 1

    views = build_observation_views(rgb, [20, 20, 105, 100], sam_parent, graph[0], {1: sam_neighbor})
    # Neighbor pixels [y=20..100, x=90..105] inside parent crop MUST be neutral gray 128 in BOTH masks!
    assert np.all(views["component_preserving_mask"][:, 70:] == 128)
    sy0 = 20 - views["soft_box"][1]
    sy1 = 100 - views["soft_box"][1]
    sx0 = 90 - views["soft_box"][0]
    sx1 = 105 - views["soft_box"][0]
    assert np.all(views["soft_mask"][sy0:sy1, sx0:sx1] == 128)


def test_attached_top_cap_vs_unrelated_object_above() -> None:
    # Bottle body [100, 100, 160, 220] with cap [115, 70, 145, 102] -> attached_top_component
    rel_cap = classify_box_relationship([100, 100, 160, 220], [115, 70, 145, 102], parent_label="bottle", other_label="cap")
    assert rel_cap["relation"] == "attached_top_component"

    # Wider cardboard box [90, 20, 220, 88] above mug [100, 100, 160, 170] -> disjoint / NOT attached!
    rel_box = classify_box_relationship([100, 100, 160, 170], [90, 20, 220, 88], parent_label="cup", other_label="box")
    assert rel_box["relation"] != "attached_top_component"


def test_grounded_spatial_reasoning_and_perspective_abstention() -> None:
    # Valid beside on same desk baseline
    res_ok = evaluate_grounded_spatial_relation([395, 345, 463, 520], [110, 340, 380, 525], "beside")
    assert res_ok["status"] == "verified"

    # Intervening object between subject and anchor -> rejected
    res_blocked = evaluate_grounded_spatial_relation(
        [100, 340, 200, 500], [420, 340, 540, 500], "beside",
        other_boxes=[[250, 350, 370, 495]],
    )
    assert res_blocked["status"] == "rejected"

    # Image-plane horizontal proximity but huge vertical plane mismatch -> perspective ambiguous (abstain!)
    res_persp = evaluate_grounded_spatial_relation([400, 60, 460, 140], [120, 380, 380, 560], "beside")
    assert res_persp["status"] == "ambiguous_perspective"

    # Valid backpack seated on chair
    res_on = evaluate_grounded_spatial_relation([958, 305, 1127, 505], [920, 260, 1170, 650], "on")
    assert res_on["status"] == "verified"


def test_temporal_transitions_distinguish_moved_placed_and_stationary() -> None:
    f0 = np.full((300, 600, 3), 150, dtype=np.uint8)
    f16 = f0.copy()
    f32 = f0.copy()
    # Stationary object present from f=0..32 -> NO placement and NO movement
    f0[100:180, 50:120] = 30
    f16[100:180, 50:120] = 30
    f32[100:180, 50:120] = 30
    # Placed object absent at f=0, appears at f=16, persists at f=32
    f16[100:180, 350:430] = [20, 20, 200]
    f32[100:180, 350:430] = [20, 20, 200]

    frames_rgb = {0: f0, 16: f16, 32: f32}
    stat_tr = {"track_id": "t1", "video_id": "v", "member_ids": [0, 1, 2], "frames": [0, 16, 32],
               "timestamps": [0.0, 4.0, 8.0], "boxes": [[50, 100, 120, 180]] * 3, "max_step_displacement_px": 0.0}
    assert evaluate_temporal_state_transition(stat_tr, video_frames_rgb=frames_rgb, all_video_frames_sorted=[0, 16, 32]) == []

    placed_tr = {"track_id": "t2", "video_id": "v", "member_ids": [3, 4], "frames": [16, 32],
                 "timestamps": [4.0, 8.0], "boxes": [[350, 100, 430, 180]] * 2, "max_step_displacement_px": 0.0}
    evs = evaluate_temporal_state_transition(placed_tr, video_frames_rgb=frames_rgb, all_video_frames_sorted=[0, 16, 32])
    assert len(evs) == 1 and evs[0]["event"] == "placed" and evs[0]["frame"] == 16


def test_adaptive_shortlist_diversity_and_review_mode_separation() -> None:
    # Ranked IDs 0,1,2 belong to same track tA; 3,4,5,6 belong to distinct tracks tB..tE
    ranked = [0, 1, 2, 3, 4, 5, 6]
    o2t = {0: "tA", 1: "tA", 2: "tA", 3: "tB", 4: "tC", 5: "tD", 6: "tE"}
    elig = set(ranked)
    s1 = select_adaptive_diverse_shortlist(ranked, o2t, elig, stage1_budget=4, max_budget=12, stage1_confirmed=True)
    assert s1 == [0, 3, 4, 5]  # 4 distinct tracks, NOT 3 copies of tA!
    s2 = select_adaptive_diverse_shortlist(ranked, o2t, elig, stage1_budget=4, max_budget=12, stage1_confirmed=False)
    assert s2 == [0, 3, 4, 5, 6]

    out = classify_product_outcome(confirmed_candidates=[], review_candidates=[{"obs_id": 29}])
    assert out["product_outcome"] == "possible_match_review_only"
    assert out["confirmed_count"] == 0 and out["review_mode_count"] == 1


def test_temporal_corroboration_of_child_components() -> None:
    obs = [
        {"id": 0, "vid": "v", "source": "s", "frame": 0, "t": 0.0, "box": [100, 100, 300, 250], "extended_box": [100, 100, 300, 250]},
        {"id": 1, "vid": "v", "source": "s", "frame": 16, "t": 4.0, "box": [100, 100, 300, 250], "extended_box": [100, 100, 300, 250]},
    ]
    assoc = {
        0: {"interior_components": [{"other_id": 10, "other_box": [150, 130, 210, 180], "temporal_corroborated": False}], "attached_top_components": []},
        1: {"interior_components": [{"other_id": 11, "other_box": [151, 130, 211, 180], "temporal_corroborated": False}], "attached_top_components": []},
    }
    embs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    tracks = build_multi_observation_tracks(obs, embs)
    assert len(tracks) == 1 and tracks[0]["member_ids"] == [0, 1]
    corroborate_temporal_components(obs, assoc, tracks)
    assert assoc[0]["interior_components"][0]["temporal_corroborated"] is True
    assert assoc[1]["interior_components"][0]["ownership_claim"] == "temporally_corroborated_component"
