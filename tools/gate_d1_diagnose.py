"""Gate D.1 Step 1 Diagnostic: Produce complete failure matrix for all 12 declined Gate D positive queries.

Reads ONLY the immutable Gate D baseline artifacts in ``outputs/GateD`` and writes
machine-readable diagnostics to ``outputs/GateD1/failure_matrix.json`` without modifying Gate D.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.fine_grained.query_parser import parse_query
from tools.gate_d_joint import evidence, localize, overlap

GATE_D_ROOT = Path("outputs/GateD")
GATE_D1_ROOT = Path("outputs/GateD1")
MANIFEST_PATH = Path("datasets_rd/controlled_fine_grained/controlled_manifest.json")


def _box_area(box: list[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _inter_area(a: list[float], b: list[float]) -> float:
    x = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    y = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    return x * y


def diagnose_gate_d(
    gate_d_root: Path = GATE_D_ROOT,
    manifest_path: Path = MANIFEST_PATH,
    out_path: Path | None = None,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_bytes())
    clips = {c["video_id"]: c for c in manifest["clips"]}
    obs = json.loads((gate_d_root / "expanded/regions.json").read_bytes())["rows"]
    feats = json.loads((gate_d_root / "expanded/features.json").read_bytes())["rows"]
    iso = {(r["q"], r["id"]): r for r in json.loads((gate_d_root / "expanded/isolated.json").read_bytes())["rows"]}
    s384 = {r["q"]: r["scores"] for r in json.loads((gate_d_root / "expanded/384-regions.json").read_bytes())["rows"]}
    sclip = {r["q"]: r["scores"] for r in json.loads((gate_d_root / "expanded/openclip-regions.json").read_bytes())["rows"]}
    bench = json.loads((gate_d_root / "benchmark.json").read_bytes())

    obs_gt: list[tuple[str | None, float]] = []
    for o in obs:
        frame = clips[o["vid"]]["frames_gt"][o["frame"]]
        obs_gt.append(localize(o["box"], frame["objects"]))

    rows: list[dict[str, Any]] = []
    for q in manifest["queries"]:
        qid = q["query_id"]
        parsed = parse_query(q["query"])
        tr384 = next(x for x in bench["traces"]["expanded/384/verified"] if x["query"] == qid)
        trclip = next(x for x in bench["traces"]["expanded/openclip/verified"] if x["query"] == qid)
        top384 = tr384["pred"][:1]
        status384 = ("joint" if top384[0]["joint"] else "incomplete") if top384 else ("abstain" if q["present"] else "rejected")
        topclip = trclip["pred"][:1]
        statusclip = ("joint" if topclip[0]["joint"] else "incomplete") if topclip else ("abstain" if q["present"] else "rejected")

        scoped = [j for j, o in enumerate(obs) if o["vid"] in q.get("scope_videos", clips)]
        order384 = sorted(scoped, key=lambda j: -s384[qid]["tight"][j])
        rank384 = {j: r + 1 for r, j in enumerate(order384)}
        orderclip = sorted(scoped, key=lambda j: -sclip[qid]["tight"][j])
        rankclip = {j: r + 1 for r, j in enumerate(orderclip)}

        target_candidates: list[dict[str, Any]] = []
        for j in scoped:
            o = obs[j]
            oid, sc = obs_gt[j]
            if not (oid in q["target_object_ids"] and o["vid"] in q["target_videos"]):
                continue
            ivs = q.get("relevant_intervals", [])
            t_ok = (not ivs) or any(
                iv["video_id"] == o["vid"] and iv["start_seconds"] <= o["t"] < iv["end_seconds"]
                for iv in ivs
            )
            f = feats[j]
            cl = evidence(o, f)
            v = iso.get((qid, j))
            overlaps: list[dict[str, Any]] = []
            for k, other in enumerate(obs):
                if k == j or other["vid"] != o["vid"] or other["frame"] != o["frame"]:
                    continue
                inter = _inter_area(o["box"], other["box"])
                if inter > 0:
                    oa = max(1.0, _box_area(o["box"]))
                    ota = max(1.0, _box_area(other["box"]))
                    overlaps.append({
                        "other_id": k,
                        "other_label": other["label"],
                        "other_box": other["box"],
                        "other_gt": obs_gt[k][0],
                        "cov_self": round(inter / oa, 4),
                        "cov_other": round(inter / ota, 4),
                        "area_ratio": round(ota / oa, 4),
                        "iou": round(overlap(o["box"], other["box"]), 4),
                    })
            fail_stages: list[str] = []
            if not t_ok:
                fail_stages.append("temporal_interval_mismatch")
            if parsed.complexity == "spatial":
                fail_stages.append("spatial_relationship_reasoning_unimplemented")
            if parsed.complexity == "temporal":
                fail_stages.append("temporal_event_reasoning_unimplemented")
            if o["fraction"] < 0.5:
                fail_stages.append(f"destructive_masking(fraction={o['fraction']:.2f}<0.5)")
            if o["sam"] < 0.5:
                fail_stages.append(f"segmentation_low_score(sam={o['sam']:.2f}<0.5)")
            if not o["quality"]["can_resolve_category"]:
                fail_stages.append("crop_quality_category")
            if parsed.requires_fine_detail and not o["quality"]["can_resolve_small_marking"]:
                fail_stages.append("crop_quality_small_marking")
            if parsed.requires_ocr and not all(cl.get("text") == term.casefold() for term in parsed.ocr_terms):
                if (f["tight"] or "").casefold() in {t.casefold() for t in parsed.ocr_terms} and not (f["mask"] or ""):
                    fail_stages.append("destructive_masking_erased_ocr")
                else:
                    fail_stages.append("ocr_mismatch")
            if parsed.primary_colors and cl.get("color") not in parsed.primary_colors:
                fail_stages.append(f"attribute_color_missing(need={parsed.primary_colors},got={cl.get('color')})")
            if v is not None:
                if v["tight"] > 0.5 and v["mask"] <= 0.5:
                    fail_stages.append(f"destructive_masking_failed_vlm(tight={v['tight']:.4f},mask={v['mask']:.4f})")
                elif v["tight"] <= 0.5 and v["mask"] <= 0.5:
                    fail_stages.append(f"verification_rejected_both_views(tight={v['tight']:.4f},mask={v['mask']:.4f})")
            elif not fail_stages:
                fail_stages.append("candidate_eligibility_top4_cutoff")

            target_candidates.append({
                "obs_id": j,
                "video_id": o["vid"],
                "frame": o["frame"],
                "timestamp_s": o["t"],
                "time_valid": t_ok,
                "gt_object_id": oid,
                "gt_iou": round(sc, 4),
                "detector": o["detector"],
                "detector_label": o["label"],
                "box": o["box"],
                "frame_image": f"outputs/GateD/expanded/{o['vid']}-{o['frame']}.png",
                "tight_crop": f"outputs/GateD/expanded/{j}-tight.png",
                "mask_crop": f"outputs/GateD/expanded/{j}-mask.png",
                "sam_score": round(o["sam"], 4),
                "mask_fraction": round(o["fraction"], 4),
                "pixel_size": [o["quality"]["pixel_width"], o["quality"]["pixel_height"]],
                "rank_384_tight": rank384[j],
                "score_384_tight": round(s384[qid]["tight"][j], 5),
                "rank_openclip_tight": rankclip[j],
                "score_openclip_tight": round(sclip[qid]["tight"][j], 5),
                "ocr_tight": f["tight"],
                "ocr_mask": f["mask"],
                "bound_claims": cl,
                "vlm_mask_score": round(v["mask"], 5) if v else None,
                "vlm_tight_score": round(v["tight"], 5) if v else None,
                "overlapping_boxes": overlaps,
                "fail_stages": fail_stages,
            })

        target_candidates.sort(key=lambda x: (not x["time_valid"], x["rank_384_tight"]))
        shortlist_384 = [
            {
                "obs_id": r["id"],
                "gt_object_id": obs_gt[r["id"]][0],
                "gt_iou": round(obs_gt[r["id"]][1], 4),
                "rank_384_tight": rank384[r["id"]],
                "vlm_mask": round(r["mask"], 5),
                "vlm_tight": round(r["tight"], 5),
            }
            for (rq, _), r in iso.items()
            if rq == qid and "384" in r["profiles"]
        ]
        shortlist_384.sort(key=lambda x: x["rank_384_tight"])

        # Determine earliest failing stage for declined positive queries
        earliest_stage = "none_passed"
        if not q["present"]:
            earliest_stage = "correctly_rejected_negative" if status384 == "rejected" else "false_positive_negative"
        elif status384 != "joint":
            valid_targets = [c for c in target_candidates if c["time_valid"]]
            if not valid_targets:
                earliest_stage = "candidate_generation_or_localization"
            else:
                # Choose the most diagnostic failure across valid target observations
                first_t = valid_targets[0]
                if parsed.complexity == "spatial":
                    if any(c["mask_fraction"] < 0.5 for c in valid_targets):
                        earliest_stage = "destructive_masking + spatial_relationship_reasoning"
                    else:
                        earliest_stage = "spatial_relationship_reasoning"
                elif parsed.complexity == "temporal":
                    if any(c["mask_fraction"] < 0.5 for c in valid_targets):
                        earliest_stage = "destructive_masking + temporal_event_reasoning"
                    else:
                        earliest_stage = "temporal_event_reasoning"
                elif qid == "cq07":
                    earliest_stage = "object_localization_split_component + destructive_masking"
                elif any("destructive_masking" in s for s in first_t["fail_stages"]):
                    earliest_stage = first_t["fail_stages"][0]
                elif any("verification_rejected" in s for s in first_t["fail_stages"]):
                    earliest_stage = first_t["fail_stages"][0]
                else:
                    earliest_stage = first_t["fail_stages"][0] if first_t["fail_stages"] else "unknown"

        rows.append({
            "query_id": qid,
            "query": q["query"],
            "capability": q["capability"],
            "present": bool(q["present"]),
            "gate_d_384_status": status384,
            "gate_d_openclip_status": statusclip,
            "earliest_failing_stage": earliest_stage,
            "parsed_query": parsed.to_dict(),
            "target_videos": q["target_videos"],
            "target_object_ids": q["target_object_ids"],
            "relevant_intervals": q.get("relevant_intervals", []),
            "target_candidates": target_candidates,
            "gate_d_384_shortlist": shortlist_384,
        })

    declined = [r for r in rows if r["present"] and r["gate_d_384_status"] != "joint"]
    result = {
        "baseline_checkpoint": "50256fe",
        "total_queries": len(rows),
        "positive_total": sum(1 for r in rows if r["present"]),
        "positive_passed_gate_d_384": sum(1 for r in rows if r["present"] and r["gate_d_384_status"] == "joint"),
        "positive_declined_gate_d_384": len(declined),
        "negative_rejected_gate_d_384": sum(1 for r in rows if not r["present"] and r["gate_d_384_status"] == "rejected"),
        "declined_query_ids": [r["query_id"] for r in declined],
        "queries": rows,
    }
    dest = out_path or (GATE_D1_ROOT / "failure_matrix.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = diagnose_gate_d()
    print(
        f"Gate D baseline: {res['positive_passed_gate_d_384']}/{res['positive_total']} positive, "
        f"{res['positive_declined_gate_d_384']} declined, {res['negative_rejected_gate_d_384']}/6 negatives rejected."
    )
    for r in res["queries"]:
        if r["present"] and r["gate_d_384_status"] != "joint":
            print(f"  {r['query_id']:4s} | {r['earliest_failing_stage']:56s} | {r['query']}")
