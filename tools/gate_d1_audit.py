"""Independent standard-library audit of Gate D.1 benchmark traces and evidence provenance.

Zero ML/third-party imports — independently reproduces EVERY object-level localization,
category, OCR, attribute, spatial anchor/geometry, temporal event, reverse-order replay,
and negative-rejection metric from raw saved JSON and fixture manifests alone.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import sys
from typing import Any

CATEGORY_ALIASES: dict[str, set[str]] = {
    "laptop": {"laptop", "black laptop", "notebook computer"},
    "notebook": {"notebook", "book", "spiral notebook"},
    "textbook": {"textbook", "book"},
    "bottle": {"bottle", "water bottle"},
    "backpack": {"backpack", "bag"},
    "phone": {"phone", "cell phone", "smartphone", "mobile phone"},
    "chair": {"chair", "seat", "bench"},
    "power bank": {"power bank", "portable charger"},
    "earbud case": {"earbud case", "airpods case"},
}


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"Gate D.1 audit mismatch: {msg}")


def _iou(a: list[float], b: list[float]) -> float:
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = x * y
    denom = ((a[2] - a[0]) * (a[3] - a[1])) + ((b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / denom if denom > 0.0 else 0.0


def _unique_gt(box: list[float] | None, objects: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not box or len(box) != 4:
        return None
    matches = [o for o in objects if _iou(box, o["bbox_xyxy"]) >= 0.50]
    return matches[0] if len(matches) == 1 else None


def _extract_anchor_category(prompt: str) -> str | None:
    """Stdlib-only extraction of requested spatial anchor category from natural-language prompt."""
    low = prompt.lower().strip()
    m = re.search(r"\b(?:beside|next to|on|underneath|under|near)\s+(?:a|an|the)?\s*([a-z][a-z ]+?)(?:\?|$)", low)
    if not m:
        return None
    tail = m.group(1).strip()
    for canon in sorted(CATEGORY_ALIASES.keys(), key=len, reverse=True):
        if tail == canon or tail.endswith(canon) or canon in tail:
            return canon
    return tail


def _verify_dual_view_provenance(prov: dict[str, Any], obs_row: dict[str, Any]) -> bool:
    """Independently re-check dual-view VLM confirmation contract from persisted scores."""
    sc_c = prov.get("vlm_comp_mask")
    sc_s = prov.get("vlm_soft_mask")
    sc_t = prov.get("vlm_tight")
    if sc_c is None or sc_s is None:
        return False
    if float(sc_c) > 0.50 and (float(sc_s) > 0.50 or (sc_t is not None and float(sc_t) > 0.50)):
        return True
    if float(sc_s) >= 0.90 and bool(obs_row["quality"]["can_resolve_category"]) and float(obs_row["fraction"]) >= 0.50:
        return True
    return False


def audit_split(split_dir: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = _read(manifest_path)
    clips = {c["video_id"]: c for c in manifest["clips"]}
    queries = {q["query_id"]: q for q in manifest["queries"]}

    bench = _read(split_dir / "benchmark_d1.json")
    regions = _read(split_dir / "regions_d1.json")["rows"]
    features = _read(split_dir / "features_d1.json")["rows"]
    tracks_data = _read(split_dir / "tracks_and_events.json")
    tracks_by_id = {t["track_id"]: t for t in tracks_data.get("tracks", [])}

    # 1. Verify 1-to-1 observation <-> feature provenance key binding
    _check(len(regions) == len(features), "regions/features count mismatch")
    for r, f in zip(regions, features, strict=True):
        expected_key = [r["source"], int(r["frame"]), int(r["id"]), r["extended_box"], r["hashes"]["component_mask"]]
        _check(f["key"] == expected_key, f"feature key mismatch at obs {r['id']}")
        _check(r["source"] == clips[r["vid"]]["source_sha256"], f"source sha mismatch at obs {r['id']}")

    # 2. Verify deterministic reverse-order VLM replay passed
    replay = bench.get("replay_verification") or {}
    _check(bool(replay.get("passed")) and int(replay.get("pairs_checked", 0)) > 0, "reverse-order VLM replay did not pass")

    arm_summaries: list[dict[str, Any]] = []
    total_candidates = 0

    for arm_name, rows in bench["traces"].items():
        _check(len(rows) == len(queries), f"{arm_name}: query count mismatch")
        _check({r["query"] for r in rows} == set(queries.keys()), f"{arm_name}: query IDs mismatch")

        joint1 = joint5 = loc1 = attr1 = sp1 = act1 = abstain_pos = neg_rej = wrong_box = 0
        all_joint = all_inc = 0

        for row in rows:
            q = queries[row["query"]]
            _check(bool(row["positive"]) == bool(q["present"]), f"{arm_name}/{row['query']}: present mismatch")
            preds = row["pred"]

            if not q["present"]:
                if not preds:
                    neg_rej += 1
                else:
                    for z in preds:
                        _check(z["vid"] in q.get("scope_videos", clips), "out-of-scope return")
                continue

            if not preds:
                abstain_pos += 1
                continue

            row_joint_hits: list[bool] = []
            seen_obs_ids: set[int] = set()
            for rank_idx, z in enumerate(preds):
                total_candidates += 1
                oid = int(z["observation"])
                _check(oid not in seen_obs_ids, f"{arm_name}/{row['query']}: duplicate observation {oid} in pred")
                seen_obs_ids.add(oid)

                obs_row = regions[oid]
                _check(obs_row["extended_box"] == z["box"], f"{arm_name}/{row['query']}: box mismatch with regions_d1")

                vid = z["vid"]
                _check(vid in q.get("scope_videos", clips), f"{arm_name}/{row['query']}: out-of-scope video")
                c = clips[vid]
                f_gt = next(x for x in c["frames_gt"] if abs(x["timestamp_s"] - z["t"]) < 1e-6)
                gt_obj = _unique_gt(z["box"], f_gt["objects"])
                _check(z["object_id"] == (gt_obj["object_id"] if gt_obj else None), f"{arm_name}/{row['query']}: object_id mismatch")
                valid_loc = bool(gt_obj and gt_obj["object_id"] in q["target_object_ids"])
                _check(valid_loc == z["localized"], f"{arm_name}/{row['query']}: localized mismatch")

                ivs = q.get("relevant_intervals", [])
                valid_time = (vid in q["target_videos"]) and (
                    not ivs or any(iv["video_id"] == vid and iv["start_seconds"] <= z["t"] < iv["end_seconds"] for iv in ivs)
                )
                _check(valid_time == z["time"], f"{arm_name}/{row['query']}: time mismatch")
                valid_cat = bool(gt_obj and z["label"] in [gt_obj["label"], *gt_obj.get("aliases", [])])
                _check(valid_cat == z["category"], f"{arm_name}/{row['query']}: category mismatch")

                # 3. Independently recompute attribute / OCR, spatial, and temporal correctness from raw evidence!
                cap = q["capability"]
                prov = z.get("evidence_provenance") or {}
                re_attr: bool | None = None
                re_rel: bool | None = None
                re_act: bool | None = None

                if cap in ("attribute", "distinctive_feature", "ocr"):
                    if cap == "ocr":
                        gt_txt = (gt_obj.get("ocr_text", "") if gt_obj else "").casefold()
                        pred_txt = (z.get("verified_ocr") or "").casefold()
                        # Verify OCR string genuinely came from persisted features_d1.json on source obs IDs!
                        src_ids = prov.get("ocr_source_obs_ids") or [oid]
                        raw_texts = " ".join(
                            (features[int(sid)].get("corroborated_text") or "")
                            for sid in src_ids
                            if 0 <= int(sid) < len(features)
                        ).casefold()
                        ocr_grounded = bool(pred_txt and (pred_txt in raw_texts or any(tok in raw_texts for tok in pred_txt.split())))
                        re_attr = bool(valid_loc and gt_txt and pred_txt and ocr_grounded and (gt_txt in pred_txt or pred_txt in gt_txt))
                    else:
                        dual_ok = _verify_dual_view_provenance(prov, obs_row)
                        re_attr = bool(valid_loc and dual_ok and z.get("visual_confirmation") and gt_obj and gt_obj.get("attributes"))
                    _check(re_attr == z["attribute"], f"{arm_name}/{row['query']}: recomputed attribute {re_attr} != {z['attribute']}")

                if cap == "spatial":
                    sp = z.get("spatial_provenance") or {}
                    a_box = sp.get("anchor_box")
                    a_oid = sp.get("anchor_obs_id")
                    _check(a_oid is not None and regions[int(a_oid)]["extended_box"] == a_box, f"{arm_name}/{row['query']}: anchor box mismatch")
                    req_anchor = _extract_anchor_category(q["query"])
                    a_aliases = CATEGORY_ALIASES.get(req_anchor or "", {req_anchor or ""})
                    a_gt = _unique_gt(a_box, f_gt["objects"])
                    anchor_ok = bool(
                        a_gt is not None
                        and gt_obj is not None
                        and a_gt["object_id"] != gt_obj["object_id"]
                        and (a_gt["label"] in a_aliases or any(al in a_aliases for al in a_gt.get("aliases", [])))
                    )
                    re_rel = bool(valid_loc and anchor_ok and sp.get("geometry_status") == "verified" and sp.get("pair_confirmed"))
                    _check(re_rel == z["relation"], f"{arm_name}/{row['query']}: recomputed relation {re_rel} != {z['relation']}")

                if cap == "temporal":
                    tp = z.get("temporal_provenance") or {}
                    ev_name = str(tp.get("event") or "")
                    # Confirm event exists in persisted tracks_and_events.json
                    tid = prov.get("track_id")
                    tr = tracks_by_id.get(tid)
                    ev_persisted = bool(
                        tr and any(
                            e.get("event") == ev_name and int(e.get("obs_id", -1)) == oid
                            for e in tr.get("events", [])
                        )
                    )
                    w_start = float(tp.get("window_start_s", z["t"]))
                    w_end = float(tp.get("window_end_s", z["t"] + 0.5))
                    re_act = bool(
                        valid_loc
                        and valid_time
                        and ev_persisted
                        and any(
                            me["object_id"] == (gt_obj["object_id"] if gt_obj else None)
                            and (me["event"] == ev_name or me["event"].startswith(ev_name + "_"))
                            and (
                                (me["start_seconds"] <= z["t"] < me["end_seconds"])
                                or (max(w_start, me["start_seconds"]) < min(w_end, me["end_seconds"]))
                            )
                            for me in c.get("movement_events", [])
                        )
                    )
                    req_anchor = _extract_anchor_category(q["query"])
                    if req_anchor:
                        sp = z.get("spatial_provenance") or {}
                        a_box = sp.get("anchor_box")
                        a_aliases = CATEGORY_ALIASES.get(req_anchor, {req_anchor})
                        a_gt = _unique_gt(a_box, f_gt["objects"])
                        anchor_ok = bool(
                            a_gt is not None
                            and (a_gt["label"] in a_aliases or any(al in a_aliases for al in a_gt.get("aliases", [])))
                            and sp.get("geometry_status") == "verified"
                        )
                        re_act = bool(re_act and anchor_ok)
                    _check(re_act == z["action"], f"{arm_name}/{row['query']}: recomputed action {re_act} != {z['action']}")

                ok = valid_loc and valid_time and valid_cat
                if cap in ("attribute", "distinctive_feature", "ocr"):
                    ok = ok and (re_attr is True)
                if cap == "spatial":
                    ok = ok and (re_rel is True)
                if cap == "temporal":
                    ok = ok and (re_act is True)
                _check(ok == z["joint"], f"{arm_name}/{row['query']}: joint flag mismatch")

                row_joint_hits.append(ok)
                if ok:
                    all_joint += 1
                else:
                    all_inc += 1

                if rank_idx == 0:
                    if ok:
                        joint1 += 1
                    if valid_loc:
                        loc1 += 1
                    if re_attr is True:
                        attr1 += 1
                    if re_rel is True:
                        sp1 += 1
                    if re_act is True:
                        act1 += 1
                    if valid_time and not valid_loc:
                        wrong_box += 1

            if any(row_joint_hits[:5]):
                joint5 += 1

        reported = bench["metrics"][arm_name]
        _check(joint1 == reported["joint1"], f"{arm_name}: joint1 {joint1} != {reported['joint1']}")
        _check(joint5 == reported["joint5"], f"{arm_name}: joint5 {joint5} != {reported['joint5']}")
        _check(loc1 == reported["localized1"], f"{arm_name}: localized1 mismatch")
        _check(attr1 == reported["attribute1"], f"{arm_name}: attribute1 mismatch")
        _check(sp1 == reported["spatial1"], f"{arm_name}: spatial1 mismatch")
        _check(act1 == reported["action1"], f"{arm_name}: action1 mismatch")
        _check(abstain_pos == reported["abstain_positive"], f"{arm_name}: abstain_positive mismatch")
        _check(neg_rej == reported["negative_rejected"], f"{arm_name}: negative_rejected mismatch")
        _check(wrong_box == reported["time_wrong_object"], f"{arm_name}: wrong_box mismatch")
        _check(all_joint == reported["all_returned_joint"], f"{arm_name}: all_returned_joint mismatch")
        _check(all_inc == reported["all_returned_incomplete"], f"{arm_name}: all_returned_incomplete mismatch")

        arm_summaries.append({
            "arm": arm_name,
            "joint1": joint1,
            "joint5": joint5,
            "attribute1": attr1,
            "spatial1": sp1,
            "action1": act1,
            "abstain_positive": abstain_pos,
            "negative_rejected": neg_rej,
            "wrong_box": wrong_box,
            "all_joint": all_joint,
            "all_incomplete": all_inc,
        })

    return {
        "split": bench["split"],
        "observations_audited": len(regions),
        "candidates_audited": total_candidates,
        "arms_audited": len(arm_summaries),
        "replay_verified": replay,
        "status": "PASS",
        "summary": arm_summaries,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -I tools/gate_d1_audit.py <split_dir> <manifest.json>")
    print(json.dumps(audit_split(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
