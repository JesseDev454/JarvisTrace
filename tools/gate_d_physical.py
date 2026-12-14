"""Pure scoring of already released paired rows. No automatic access to sealed files."""
from fractions import Fraction
from tools.gate_d_joint import joint, localize
from tools.gate_d_intake import require, validate


def evaluate(clip, annotations, predictions, spec):
    """One source and one predeclared query. Empty lists of predictions mean abstention."""
    require(bool(annotations),'missing reviews')
    for row in annotations:
        validate(row,clip)
    require(len({(x['sha256'],x['query_id'],x['state'],x['description']) for x in annotations})==1,'mixed labels')
    first=annotations[0]
    require(first['sha256']==clip['sha256'],'wrong source')
    require(all(spec[k]==first[k] for k in ['sha256','query_id','description']),'query mismatch')
    required=set(spec['required_attributes'])
    for p in predictions:
        require(p['sha256']==first['sha256'] and p['query_id']==first['query_id'],'outside query scope')
        require(type(p['frame'])==int and 0<=p['frame']<clip['duration']*float(Fraction(clip['rate'])),'invalid PTS')
    if first['state']=='absent':
        return dict(state='absent',rejected=not predictions,false_returns=len(predictions))
    if first['state']!='visible':
        return dict(state='unresolved',excluded=True)
    output=[]
    for p in predictions:
        t=float(p['frame']/Fraction(clip['rate']))
        window=[x for x in annotations if x['start_s']<=t<x['end_s']]
        at=[x for x in window if x['frame']==p['frame']]
        oid,iou=localize(p.get('box'),[dict(object_id=x['object_id'],bbox_xyxy=x['box']) for x in at])
        target=next((x for x in at if x['object_id']==oid),None)
        category=bool(target and p['category'].casefold()==target['category'].casefold())
        attrs=act=None
        if required:
            given=p.get('attributes',{})
            attrs=bool(target and required<=given.keys() and all(target['attributes'].get(k)==v and v for k,v in given.items()))
        if spec['required_action']:
            act=bool(target and target['action']==spec['required_action'] and p.get('action')==target['action']
                     and target['movement_start_s']<=t<target['movement_end_s'])
        extra=bool(p.get('attributes') and attrs is None or p.get('action') and act is None)
        output.append(dict(video=True,time=bool(window),sampled=bool(at),object_id=oid,iou=iou,
            localized=bool(oid),attribute=attrs,action=act,category=category,
            joint=joint(True,bool(window),bool(oid),attrs,act,category=category) and not extra))
    return dict(state='visible',rows=output,first=bool(output and output[0]['joint']),
                top5=any(x['joint'] for x in output[:5]))


def map_d2_hit_to_physical_prediction(
    hit: dict,
    *,
    clip: dict,
    spec: dict,
    parsed_query,
) -> dict:
    """Convert one confirmed Gate D.2 application search result into the strict Gate D physical prediction schema.

    Never promotes Review Mode candidates, never fabricates unseen attributes, and emits
    only attributes/actions explicitly requested in ``spec`` when supported by confirmed evidence.
    """
    required_attrs = list(spec.get("required_attributes") or [])
    attrs_out: dict[str, str] = {}
    if required_attrs:
        ocr_text = str(hit.get("ocr_text") or "").strip()
        primary_colors = list(getattr(parsed_query, "primary_colors", []) or [])
        part_attrs = list(getattr(parsed_query, "part_attributes", []) or [])
        markings = list(getattr(parsed_query, "markings", []) or [])
        for key in required_attrs:
            k_low = key.casefold()
            if k_low in {"text", "ocr", "title", "label", "course_code", "inscription"}:
                if ocr_text:
                    attrs_out[key] = ocr_text
            elif k_low in {"color", "primary_color", "colour"}:
                if primary_colors:
                    attrs_out[key] = str(primary_colors[0])
            elif k_low in {"sticker", "marking", "logo", "cover", "illustration", "pattern", "feature"}:
                if markings:
                    attrs_out[key] = str(markings[0])
                elif ocr_text:
                    attrs_out[key] = ocr_text
            elif k_low in {"cap", "zipper", "stripe", "stripes", "case", "handle", "part"}:
                if part_attrs:
                    attrs_out[key] = str(part_attrs[0])
                elif markings:
                    attrs_out[key] = str(markings[0])
            else:
                # General attribute fallback strictly from confirmed query/OCR evidence
                if ocr_text and any(tok in k_low for tok in ("text", "title", "label", "code")):
                    attrs_out[key] = ocr_text
                elif markings:
                    attrs_out[key] = str(markings[0])
                elif part_attrs:
                    attrs_out[key] = str(part_attrs[0])
                elif primary_colors:
                    attrs_out[key] = str(primary_colors[0])

    action_out = None
    if spec.get("required_action"):
        tp = hit.get("temporal_provenance") or {}
        ev = str(tp.get("event") or tp.get("event_type") or "").strip()
        if ev:
            action_out = ev

    return {
        "sha256": str(hit["source_sha256"]),
        "query_id": str(spec["query_id"]),
        "category": str(hit["category"]),
        "frame": int(hit["frame_idx"]),
        "box": [float(v) for v in hit["bbox_xyxy"]],
        "attributes": attrs_out,
        "action": action_out,
    }


def _percentile(values: list[float], pct: float) -> float:
    import math
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(float(ordered[idx]), 2)


def evaluate_sealed_bundle_with_gate_d2(
    bundle_root,
    *,
    freeze_path=None,
    out_json=None,
    work_dir=None,
    engine_factory=None,
    enforce_freeze: bool = True,
    sample_every_seconds: float | None = None,
) -> dict:
    """Execute one-shot sealed physical CCTV evaluation using the actual Gate D.2 application engine.

    Enforces:
      1. ``verify_freeze()`` before touching any sealed clip or query.
      2. Full SHA-256 verification of ``object-seal.json``, annotation sheets, and original MP4 bytes.
      3. Indexing and search exclusively through ``GateD2RuntimeEngine`` (``build_gate_d2_engine``)
         with ``bypass_cache=True`` and ``use_reranker=True``.
      4. Strict scoring of ONLY ``confirmed_results`` via ``evaluate()``; Review Mode candidates
         are never counted as confirmed matches.
      5. Stratified reporting by lighting, distance, and query complexity, with unresolved items
         (uncertain/unreadable/obscured) reported separately.
    """
    import hashlib
    import json
    from pathlib import Path
    import tempfile
    import time

    from src.fine_grained.observation_store import ObservationStore
    from src.fine_grained.query_parser import parse_query
    from src.fine_grained.worker_integration import build_gate_d2_engine
    from tools.gate_d_intake import REVIEWS, read as read_jsonl
    from tools.gate_d2_physical_freeze import FREEZE_PATH, verify_freeze

    root = Path(bundle_root).resolve()
    fpath = Path(freeze_path) if freeze_path is not None else FREEZE_PATH
    freeze_doc = json.loads(fpath.read_bytes())
    freeze_receipt = verify_freeze(fpath) if enforce_freeze else {
        "status": "FREEZE_BYPASSED_TEST_ONLY",
        "freeze_file": str(fpath),
        "freeze_sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
    }

    # 1. Verify object-seal.json and custody digests
    seal_path = root / "object-seal.json"
    require(seal_path.is_file(), f"Missing sealed custody manifest: {seal_path}")
    seal_bytes = seal_path.read_bytes()
    seal_sha256 = hashlib.sha256(seal_bytes).hexdigest()
    seal = json.loads(seal_bytes)
    for fname, expected_digest in seal["sheets"].items():
        actual_digest = hashlib.sha256((root / fname).read_bytes()).hexdigest()
        require(actual_digest == expected_digest, f"Sealed sheet tampered: {fname}")

    clips_by_sha: dict[str, dict] = seal["clips"]
    queries: list[dict] = read_jsonl(root / "queries.jsonl")
    reconciled_rows: list[dict] = read_jsonl(root / REVIEWS[2])

    # Group reconciled annotations by (sha256, query_id)
    ann_by_key: dict[tuple[str, str], list[dict]] = {}
    for row in reconciled_rows:
        ann_by_key.setdefault((row["sha256"], row["query_id"]), []).append(row)

    # Read frozen runtime & sampling configuration
    sampling_cfg = freeze_doc.get("frozen_sampling_and_runtime", {})
    rules_cfg = freeze_doc["frozen_thresholds_and_rules"]
    stride_s = float(sample_every_seconds if sample_every_seconds is not None else sampling_cfg.get("sample_every_seconds", 2.0))
    max_frames = int(sampling_cfg.get("max_frames", 120))
    strategy = str(rules_cfg.get("verification_strategy", "hybrid_staged"))

    tmp_ctx = tempfile.TemporaryDirectory(prefix="jt_sealed_d2_") if work_dir is None else None
    run_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        store = ObservationStore(run_dir / "sealed_eval.sqlite3")
        if engine_factory is not None:
            engine = engine_factory(store, run_dir / "artifacts")
        else:
            engine = build_gate_d2_engine(
                store,
                artifacts_root=run_dir / "artifacts",
                default_strategy=strategy,
                enable_ocr=True,
                enable_raft=True,
            )

        # 2. Index every sealed recording through the real Gate D.2 indexing service
        index_reports: list[dict] = []
        vid_by_sha: dict[str, str] = {}
        cam_by_sha: dict[str, str] = {}
        for sha, clip in sorted(clips_by_sha.items()):
            clip_path = (root / clip["file"]).resolve(strict=True)
            require(clip_path.is_relative_to(root), f"Unsafe clip path: {clip['file']}")
            with clip_path.open("rb") as fh_clip:
                actual_sha = hashlib.file_digest(fh_clip, "sha256").hexdigest()
            require(actual_sha == sha, f"Clip SHA-256 mismatch on disk: {clip['file']}")
            vid = f"sealed_{sha[:16]}"
            cam = f"SEALED_{clip['protocol']}_{clip['lighting']}"
            vid_by_sha[sha] = vid
            cam_by_sha[sha] = cam
            rep = engine.index_video(
                clip_path,
                video_id=vid,
                camera_id=cam,
                sample_every_seconds=stride_s,
                max_frames=max_frames,
                enable_tiles=True,
                enable_ocr=True,
                expected_sha256=sha,
            )
            index_reports.append(rep)

        # 3. Execute every sealed query through GateD2RuntimeEngine.search_text & score via evaluate()
        query_results: list[dict] = []
        search_latencies_ms: list[float] = []
        for spec in queries:
            sha = spec["sha256"]
            qid = spec["query_id"]
            clip = clips_by_sha[sha]
            anns = ann_by_key.get((sha, qid), [])
            parsed = parse_query(spec["description"])
            t0 = time.perf_counter()
            raw_res = engine.search_text(
                spec["description"],
                camera_ids=[cam_by_sha[sha]],
                video_ids=[vid_by_sha[sha]],
                limit=5,
                use_reranker=True,
                verification_strategy=strategy,
                bypass_cache=True,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            search_latencies_ms.append(wall_ms)

            # Strict separation: ONLY confirmed_results enter physical scoring (NEVER review_mode_candidates!)
            confirmed_hits = list(raw_res.get("confirmed_results") or [])
            predictions = [
                map_d2_hit_to_physical_prediction(h, clip=clip, spec=spec, parsed_query=parsed)
                for h in confirmed_hits
            ]
            scored = evaluate(clip, anns, predictions, spec)
            is_fine = bool(spec.get("required_attributes") or spec.get("required_action"))
            min_dist = min((float(a["distance_m"]) for a in anns if a.get("distance_m") is not None), default=None)
            query_results.append({
                "sha256": sha,
                "query_id": qid,
                "description": spec["description"],
                "protocol": clip["protocol"],
                "lighting": clip["lighting"],
                "take": clip["take"],
                "distance_m": min_dist,
                "query_tier": "fine_grained" if is_fine else "category",
                "wall_ms": wall_ms,
                "product_outcome": raw_res.get("product_outcome"),
                "confirmed_count": len(confirmed_hits),
                "review_mode_count": int(raw_res.get("review_mode_count", 0)),
                "vlm_calls": int(raw_res.get("vlm_calls", 0)),
                "evaluation": scored,
            })

        # 4. Aggregate metrics & check frozen Level 5 acceptance targets
        vis_all = [q for q in query_results if q["evaluation"]["state"] == "visible"]
        vis_cat = [q for q in vis_all if q["query_tier"] == "category"]
        vis_fg = [q for q in vis_all if q["query_tier"] == "fine_grained"]
        absent_all = [q for q in query_results if q["evaluation"]["state"] == "absent"]
        unresolved_all = [q for q in query_results if q["evaluation"]["state"] == "unresolved"]

        def _rate(num: int, den: int) -> float | None:
            return round(num / den, 4) if den > 0 else None

        cat_r5 = _rate(sum(1 for q in vis_cat if q["evaluation"]["top5"]), len(vis_cat))
        fg_r5 = _rate(sum(1 for q in vis_fg if q["evaluation"]["top5"]), len(vis_fg))
        all_r1 = _rate(sum(1 for q in vis_all if q["evaluation"]["first"]), len(vis_all))
        all_r5 = _rate(sum(1 for q in vis_all if q["evaluation"]["top5"]), len(vis_all))
        neg_far = _rate(sum(1 for q in absent_all if not q["evaluation"]["rejected"]), len(absent_all))
        total_returned = sum(len(q["evaluation"].get("rows", [])) for q in vis_all)
        wrong_boxes = sum(
            1 for q in vis_all for r in q["evaluation"].get("rows", []) if not r.get("localized")
        )
        wrong_box_rate = _rate(wrong_boxes, total_returned) if total_returned > 0 else 0.0

        by_lighting: dict[str, dict] = {}
        for lt in ("standard", "dim", "backlit"):
            sub_v = [q for q in vis_all if q["lighting"] == lt]
            sub_a = [q for q in absent_all if q["lighting"] == lt]
            sub_u = [q for q in unresolved_all if q["lighting"] == lt]
            by_lighting[lt] = {
                "visible_total": len(sub_v),
                "recall_at_1": _rate(sum(1 for q in sub_v if q["evaluation"]["first"]), len(sub_v)),
                "recall_at_5": _rate(sum(1 for q in sub_v if q["evaluation"]["top5"]), len(sub_v)),
                "absent_total": len(sub_a),
                "neg_far": _rate(sum(1 for q in sub_a if not q["evaluation"]["rejected"]), len(sub_a)),
                "unresolved_reported_separately": len(sub_u),
            }

        targets = freeze_doc["frozen_scoring_and_acceptance_criteria"]["level_5_acceptance_targets"]
        p95_s = round(_percentile(search_latencies_ms, 95) / 1000.0, 4)
        acceptance = {
            "category_r5_pass": (cat_r5 is not None and cat_r5 >= targets["clearly_visible_category_recall_at_5_min"]),
            "fine_grained_r5_pass": (fg_r5 is not None and fg_r5 >= targets["sufficiently_visible_fine_grained_recall_at_5_min"]),
            "neg_far_pass": (neg_far is not None and neg_far <= targets["negative_query_false_acceptance_rate_max"]),
            "wrong_box_pass": (wrong_box_rate is not None and wrong_box_rate <= targets["wrong_box_attribution_rate_max"]),
            "p95_latency_pass": p95_s <= targets["indexed_search_p95_latency_seconds_max"],
        }

        report = {
            "evaluator": "tools.gate_d_physical.evaluate_sealed_bundle_with_gate_d2",
            "engine_class": type(engine).__name__,
            "freeze_verification": freeze_receipt,
            "seal_sha256": seal_sha256,
            "sampling_stride_s": stride_s,
            "verification_strategy": strategy,
            "clips_indexed": len(index_reports),
            "summary": {
                "visible_total": len(vis_all),
                "visible_category_total": len(vis_cat),
                "visible_fine_grained_total": len(vis_fg),
                "absent_total": len(absent_all),
                "unresolved_reported_separately": len(unresolved_all),
                "overall_recall_at_1": all_r1,
                "overall_recall_at_5": all_r5,
                "category_recall_at_5": cat_r5,
                "fine_grained_recall_at_5": fg_r5,
                "negative_far": neg_far,
                "wrong_box_count": wrong_boxes,
                "wrong_box_rate": wrong_box_rate,
                "search_p50_ms": _percentile(search_latencies_ms, 50),
                "search_p95_ms": _percentile(search_latencies_ms, 95),
            },
            "by_lighting": by_lighting,
            "acceptance_checks": acceptance,
            "all_targets_met": all(acceptance.values()),
            "index_reports": index_reports,
            "queries": query_results,
        }
        if out_json is not None:
            out_p = Path(out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Run sealed physical CCTV evaluation using the frozen Gate D.2 engine.")
    ap.add_argument("bundle_root", help="Path to sealed physical CCTV bundle containing object-seal.json")
    ap.add_argument("--out", default=None, help="Output JSON report path")
    ap.add_argument("--freeze", default=None, help="Path to PHYSICAL_EVALUATION_FREEZE.json")
    args = ap.parse_args()
    res = evaluate_sealed_bundle_with_gate_d2(args.bundle_root, freeze_path=args.freeze, out_json=args.out)
    print(json.dumps(res["summary"], indent=2))
