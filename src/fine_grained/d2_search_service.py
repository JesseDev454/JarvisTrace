"""Reusable Gate D.2 Retrieval, Verification & Reference-Image Search Service.

Consumes persisted PostgreSQL/SQLite observations produced by ``GateD2IndexingService``:
  - Enforces strict fail-closed camera/video/time RBAC scoping (C-01)
  - Supports configurable verification strategies:
      * ``fixed4_diverse``: lightweight Stage 1 (up to 4 distinct physical tracks)
      * ``adaptive_d1``: Stage 1 (4 tracks) -> bounded Stage 2 escalation (up to 12 tracks)
      * ``hybrid_staged`` (recommended default): Stage 1 ``fixed4_diverse``; escalates to
        Stage 2 ONLY when Stage 1 produces zero confirmed matches
  - Enforces Gate D.2 structural defect fixes (``can_resolve_color`` gate + boundary-halo
    contradiction guard) without weakening thresholds
  - Caches VLM verifications cleanly by ``(model_version, prompt, view_sha256)`` with
    optional ``bypass_cache=True`` for uncached production benchmarking
  - Returns strictly separated ``confirmed_results`` vs ``review_candidates`` alongside
    full backward-compatible Gate B response fields
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import hashlib
import math
from pathlib import Path
import threading
import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from src.fine_grained.d2_indexing_service import GateD2IndexingService
from src.fine_grained.d2_models import (
    GATE_D2_STACK_VERSION,
    GateD2ModelPool,
    QWEN_VL_VERSION,
    SIGLIP2_384_VERSION,
    pinned_model_manifest,
)
from src.fine_grained.evidence_association import (
    box_union,
    classify_product_outcome,
    evaluate_dual_view_confirmation,
    evaluate_grounded_spatial_relation,
    is_observation_eligible,
    select_adaptive_diverse_shortlist,
)
from src.fine_grained.query_parser import CATEGORY_SYNONYMS, ParsedQuery, parse_query

VALID_STRATEGIES = ("hybrid_staged", "fixed4_diverse", "adaptive_d1")


def _cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _color_eligible(det_attrs: dict[str, Any], requested_colors: Sequence[str]) -> bool:
    if not requested_colors:
        return True
    fracs = det_attrs.get("color_fractions") or {}
    dom = str(det_attrs.get("dominant_color", "unknown")).lower()
    for rc in requested_colors:
        c = rc.lower()
        if c == dom:
            return True
        if float(fracs.get(c, 0.0)) >= 0.14:
            return True
        if c == "silver" and float(fracs.get("white", 0.0)) + float(fracs.get("silver", 0.0)) >= 0.14:
            return True
    return False


def _ocr_matches(ocr_text: str | None, terms: Sequence[str]) -> bool:
    if not terms:
        return True
    if not ocr_text:
        return False
    norm = " ".join(ocr_text.lower().split())
    norm_compact = norm.replace(" ", "")
    for term in terms:
        t = " ".join(term.lower().split())
        if t in norm or t.replace(" ", "") in norm_compact:
            return True
        words = [w for w in t.split() if len(w) >= 3]
        if words and all(w in norm for w in words):
            return True
    return False


class BoundedVLMCache:
    """Thread-safe bounded LRU cache for deterministic Qwen3-VL view scores."""

    def __init__(self, max_entries: int = 2048, ttl_seconds: float = 1800.0) -> None:
        self.max_entries = int(max_entries)
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str, str], tuple[float, float]] = OrderedDict()

    def get(self, key: tuple[str, str, str]) -> float | None:
        now = time.monotonic()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            val, ts = item
            if now - ts > self.ttl_seconds:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return val

    def put(self, key: tuple[str, str, str], val: float) -> None:
        with self._lock:
            self._entries[key] = (float(val), time.monotonic())
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class GateD2SearchService:
    """Production Gate D.2 natural-language & reference-image retrieval service."""

    def __init__(
        self,
        store: Any,
        models: GateD2ModelPool,
        *,
        artifacts_root: Path | None = None,
        default_strategy: str = "hybrid_staged",
        vlm_cache: BoundedVLMCache | None = None,
    ) -> None:
        self.store = store
        self.models = models
        self.artifacts_root = Path(
            artifacts_root
            or getattr(getattr(store, "db_path", None), "parent", None)
            or Path("outputs/fine_grained")
        )
        self.default_strategy = default_strategy if default_strategy in VALID_STRATEGIES else "hybrid_staged"
        self.vlm_cache = vlm_cache or BoundedVLMCache()

    def _resolve_view_image(self, obs_row: dict[str, Any], kind: str) -> tuple[Image.Image, str] | None:
        """Load and SHA-256 verify a persisted observation crop view (comp_mask, soft_mask, tight)."""
        ev = self._extract_evidence(obs_row)
        vid = obs_row["video_id"]
        vfiles = ev.get("view_files") or {}
        hashes = ev.get("hashes") or {}

        cand_path: Path | None = None
        expected_hash: str | None = None
        if kind == "comp_mask":
            expected_hash = hashes.get("component_mask")
            if vfiles.get("comp_mask"):
                cand_path = self.artifacts_root / "d2_crops" / vid / vfiles["comp_mask"]
            elif obs_row.get("crop_path"):
                cand_path = Path(obs_row["crop_path"])
        elif kind == "soft_mask":
            expected_hash = hashes.get("soft_mask")
            if vfiles.get("soft_mask"):
                cand_path = self.artifacts_root / "d2_crops" / vid / vfiles["soft_mask"]
            elif obs_row.get("mask_path"):
                cand_path = Path(obs_row["mask_path"])
        elif kind == "tight":
            expected_hash = hashes.get("tight")
            if vfiles.get("tight"):
                cand_path = self.artifacts_root / "d2_crops" / vid / vfiles["tight"]
        elif kind == "frame":
            if vfiles.get("frame"):
                cand_path = self.artifacts_root / "d2_crops" / vid / vfiles["frame"]

        if cand_path is None or not cand_path.is_file():
            return None
        with Image.open(cand_path) as im_raw:
            im = im_raw.convert("RGB")
        actual_hash = hashlib.sha256(im.tobytes()).hexdigest()
        if expected_hash and actual_hash != expected_hash:
            raise ValueError(f"Persisted view digest mismatch for {obs_row['observation_id']} ({kind})")
        return im, actual_hash

    @staticmethod
    def _extract_evidence(obs_row: dict[str, Any]) -> dict[str, Any]:
        ev = obs_row.get("evidence")
        if isinstance(ev, dict) and ev:
            return ev
        attrs = obs_row.get("attributes") or {}
        if isinstance(attrs.get("d2_evidence"), dict):
            return attrs["d2_evidence"]
        return {}

    def _pair_union_crop(
        self,
        subj: dict[str, Any],
        anch: dict[str, Any],
        same_frame_obs: Sequence[dict[str, Any]],
    ) -> tuple[Image.Image, str] | None:
        loaded = self._resolve_view_image(subj, "frame")
        if loaded is None:
            return None
        frame_im, _ = loaded
        rgb = np.asarray(frame_im, dtype=np.uint8).copy()
        h, w = rgb.shape[:2]
        ux1, uy1, ux2, uy2 = box_union([subj["bbox_xyxy"], anch["bbox_xyxy"]], w, h)
        pad = 12
        ux1, uy1 = max(0, ux1 - pad), max(0, uy1 - pad)
        ux2, uy2 = min(w, ux2 + pad), min(h, uy2 + pad)

        # Mask unrelated third-party boxes inside the union crop to neutral gray 128
        keep_ids = {subj["observation_id"], anch["observation_id"]}
        for o in same_frame_obs:
            if o["observation_id"] in keep_ids:
                continue
            bx1, by1, bx2, by2 = [int(round(v)) for v in o["bbox_xyxy"]]
            if min(bx2, ux2) > max(bx1, ux1) and min(by2, uy2) > max(by1, uy1):
                # Do not erase interior child components of subject or anchor
                s_ev = self._extract_evidence(subj)
                a_ev = self._extract_evidence(anch)
                o_ev = self._extract_evidence(o)
                oloc = o_ev.get("local_obs_id")
                child_ids = {
                    int(c["other_id"])
                    for c in (
                        s_ev.get("interior_components", [])
                        + s_ev.get("attached_top_components", [])
                        + a_ev.get("interior_components", [])
                        + a_ev.get("attached_top_components", [])
                    )
                }
                if oloc is not None and int(oloc) in child_ids:
                    continue
                rgb[max(uy1, by1) : min(uy2, by2), max(ux1, bx1) : min(ux2, bx2)] = 128

        crop = Image.fromarray(rgb[uy1:uy2, ux1:ux2])
        return crop, hashlib.sha256(crop.tobytes()).hexdigest()

    def search_text(
        self,
        query: str,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        limit: int = 10,
        use_reranker: bool = True,
        enable_deep_fallback: bool = False,
        verification_strategy: str | None = None,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        """Run full Gate D.2 object-centric + frame-safeguard retrieval over persisted observations."""
        t0 = time.perf_counter()
        parsed = parse_query(query)
        strategy = (verification_strategy or self.default_strategy).strip().lower()
        if strategy not in VALID_STRATEGIES:
            strategy = self.default_strategy

        # Strict fail-closed RBAC scoping (C-01)
        if (camera_ids is not None and len(camera_ids) == 0) or (video_ids is not None and len(video_ids) == 0):
            return self._build_response(
                query=query,
                parsed=parsed,
                confirmed=[],
                review=[],
                strategy=strategy,
                vlm_calls=0,
                vlm_cache_hits=0,
                stage_used="scoped_empty",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Embed query (+ auxiliary subject/anchor prompts for spatial/temporal) via SigLIP 2 Base 384
        # Computing query vector upfront lets PostgreSQL use the 768-dim pgvector HNSW index instead of
        # scanning 10,000+ observation rows on long continuous CCTV histories!
        embedder = self.models.embedder()
        text_prompts = [query]
        subj_prompt = anc_prompt = cat_prompt = None
        if parsed.complexity == "spatial" and parsed.spatial_relation:
            subj_prompt = f"a {parsed.spatial_relation['subject']}"
            anc_prompt = f"a {parsed.spatial_relation['anchor']}"
            text_prompts.extend([subj_prompt, anc_prompt])
        elif parsed.complexity == "temporal" and parsed.target_category:
            cat_prompt = f"a {parsed.target_category}"
            text_prompts.append(cat_prompt)

        t_vecs = embedder.encode_texts(text_prompts)
        q_vec = t_vecs[0]
        aux_vecs = {p: t_vecs[i] for i, p in enumerate(text_prompts)}

        # Use O(log N) pgvector HNSW top-300 prefilter when available for standard category/attribute queries
        use_pgv_prefilter = (
            hasattr(self.store, "search_observations_vector_768")
            and hasattr(self.store, "load_observations_by_ids")
            and parsed.complexity not in ("spatial", "temporal")
            and not parsed.ocr_terms
            and start_seconds is None
            and end_seconds is None
        )
        if use_pgv_prefilter:
            # First run unscoped-category HNSW top-300 (ef_search=600) AND, when target_category is
            # known, union with category-filtered HNSW top-120 so 15k+ repetitive non-target rows
            # never crowd out valid target-category observations!
            hits_768 = self.store.search_observations_vector_768(
                q_vec,
                camera_ids=camera_ids,
                video_ids=video_ids,
                limit=300,
            )
            hit_ids = [h["observation_id"] for h in hits_768]
            if parsed.target_category:
                cat_aliases = sorted(set(CATEGORY_SYNONYMS.get(parsed.target_category, (parsed.target_category,))))
                cat_hits = self.store.search_observations_vector_768(
                    q_vec,
                    camera_ids=camera_ids,
                    video_ids=video_ids,
                    categories=cat_aliases,
                    limit=120,
                )
                seen_ids = set(hit_ids)
                for h in cat_hits:
                    if h["observation_id"] not in seen_ids:
                        hit_ids.append(h["observation_id"])
                        seen_ids.add(h["observation_id"])
            all_obs = self.store.load_observations_by_ids(hit_ids, camera_ids=camera_ids)
        else:
            all_obs = self.store.load_observations(
                camera_ids=camera_ids,
                video_ids=video_ids,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
            )
        scoped_vids = sorted({o["video_id"] for o in all_obs})
        track_histories = self.store.load_track_histories(video_ids=scoped_vids) if scoped_vids else {}

        # Filter out child-only component observations from standalone ranking (children stay bound on parents)
        obs_list: list[dict[str, Any]] = []
        by_vf: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for o in all_obs:
            ev = self._extract_evidence(o)
            if ev.get("is_child_component"):
                continue
            obs_list.append(o)
            by_vf[(o["video_id"], int(o["frame_idx"]))].append(o)

        if not obs_list:
            # Mandatory frame-level recall safeguard (routed to Review Mode only!)
            review_fb = self._frame_safeguard_review(
                query,
                camera_ids=camera_ids,
                video_ids=video_ids,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                limit=min(3, limit),
            )
            return self._build_response(
                query=query,
                parsed=parsed,
                confirmed=[],
                review=review_fb,
                strategy=strategy,
                vlm_calls=0,
                vlm_cache_hits=0,
                stage_used="frame_safeguard_only",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Compute combined soft_mask + tight SigLIP 2 cosine similarity (exact Gate D.1 fusion!)
        comb_sim: list[float] = []
        for o in obs_list:
            s_vec = o.get("semantic_vec")
            t_vec = o.get("appearance_vec")
            s_sim = _cosine(q_vec, s_vec)
            t_sim = _cosine(q_vec, t_vec) if (t_vec is not None and s_vec is not None and t_vec.shape == s_vec.shape) else s_sim
            comb_sim.append(0.5 * s_sim + 0.5 * t_sim)

        ranked_indices = sorted(range(len(obs_list)), key=lambda i: -comb_sim[i])
        idx_to_track: dict[int, str] = {}
        for i, o in enumerate(obs_list):
            ev = self._extract_evidence(o)
            idx_to_track[i] = str(ev.get("track_key") or f"{o['video_id']}::t{o['track_id']}")

        vlm_calls_executed = 0
        vlm_cache_hits = 0

        def _score_vlm(prompt_txt: str, img: Image.Image, view_hash: str) -> float:
            nonlocal vlm_calls_executed, vlm_cache_hits
            ck = (QWEN_VL_VERSION, prompt_txt, view_hash)
            if not bypass_cache:
                hit = self.vlm_cache.get(ck)
                if hit is not None:
                    vlm_cache_hits += 1
                    return hit
            verifier = self.models.verifier()
            val = float(verifier.score(prompt_txt, [img])[0])
            if not math.isfinite(val):
                raise ValueError("Non-finite VLM score")
            vlm_calls_executed += 1
            self.vlm_cache.put(ck, val)
            return val

        def _score_pair(prompt_txt: str, obs_row: dict[str, Any]) -> dict[str, float | None]:
            c_pair = self._resolve_view_image(obs_row, "comp_mask")
            s_pair = self._resolve_view_image(obs_row, "soft_mask")
            if c_pair is None or s_pair is None:
                return {"comp_mask": None, "soft_mask": None, "tight": None, "illus_vlm": None}
            sc_c = _score_vlm(prompt_txt, c_pair[0], c_pair[1])
            sc_s = _score_vlm(prompt_txt, s_pair[0], s_pair[1])
            return {"comp_mask": sc_c, "soft_mask": sc_s, "tight": None, "illus_vlm": None}

        confirmed: list[dict[str, Any]] = []
        review_only: list[dict[str, Any]] = []
        stage_used = "stage1_fixed4_diverse"

        # ---- Branch 1: Grounded Spatial Queries ----
        if parsed.complexity == "spatial" and parsed.spatial_relation:
            subj_cat = parsed.spatial_relation["subject"]
            anch_cat = parsed.spatial_relation["anchor"]
            rel_name = parsed.spatial_relation["relation"]
            s_qvec = aux_vecs.get(subj_prompt or "", q_vec)
            a_qvec = aux_vecs.get(anc_prompt or "", q_vec)
            subj_aliases = set(CATEGORY_SYNONYMS.get(subj_cat, (subj_cat,)))
            anch_aliases = set(CATEGORY_SYNONYMS.get(anch_cat, (anch_cat,)))

            geom_pairs: list[tuple[float, int, dict[str, Any], dict[str, Any]]] = []
            for i in ranked_indices:
                so = obs_list[i]
                ev_s = self._extract_evidence(so)
                qual_s = so.get("quality") or {}
                if not qual_s.get("can_resolve_category", False):
                    continue
                if float(ev_s.get("sam_score", 1.0)) < 0.50 or float(ev_s.get("component_fraction", 1.0)) < 0.50:
                    continue
                same_f = by_vf[(so["video_id"], int(so["frame_idx"]))]
                fw, fh = ev_s.get("frame_shape", [1280, 720])
                s_bound_ids = {
                    int(c["other_id"])
                    for c in (
                        ev_s.get("interior_components", [])
                        + ev_s.get("attached_top_components", [])
                        + ev_s.get("duplicate_fragments", [])
                    )
                }
                s_local_id = ev_s.get("local_obs_id")
                other_boxes = [
                    z["bbox_xyxy"]
                    for z in same_f
                    if z["observation_id"] != so["observation_id"]
                    and float(self._extract_evidence(z).get("sam_score", 1.0)) >= 0.50
                ]
                for ao in same_f:
                    if ao["observation_id"] == so["observation_id"]:
                        continue
                    a_ev_pre = self._extract_evidence(ao)
                    a_local_id = a_ev_pre.get("local_obs_id")
                    a_bound_ids = {
                        int(c["other_id"])
                        for c in (
                            a_ev_pre.get("interior_components", [])
                            + a_ev_pre.get("attached_top_components", [])
                            + a_ev_pre.get("duplicate_fragments", [])
                        )
                    }
                    if (a_local_id is not None and int(a_local_id) in s_bound_ids) or (
                        s_local_id is not None and int(s_local_id) in a_bound_ids
                    ):
                        continue
                    gres = evaluate_grounded_spatial_relation(
                        so["bbox_xyxy"], ao["bbox_xyxy"], rel_name, frame_w=int(fw), frame_h=int(fh), other_boxes=other_boxes
                    )
                    if gres["status"] != "verified":
                        continue
                    s_sim = _cosine(s_qvec, so.get("semantic_vec"))
                    a_sim = _cosine(a_qvec, ao.get("semantic_vec"))
                    s_bonus = 0.08 if so["category"].lower() in subj_aliases else 0.0
                    a_bonus = 0.08 if ao["category"].lower() in anch_aliases else 0.0
                    p_rank = 0.40 * s_sim + 0.35 * a_sim + 0.25 * comb_sim[i] + s_bonus + a_bonus + 0.05 * gres["score"]
                    geom_pairs.append((p_rank, i, ao, gres))

            geom_pairs.sort(key=lambda x: -x[0])
            stage1_lim = 4
            max_lim = 4 if strategy == "fixed4_diverse" else 12
            seen_pair_tracks: set[tuple[str, str]] = set()
            confirmed_subj_tracks: set[str] = set()
            confirmed_obs_ids: set[str] = set()
            checked = 0
            for p_rank, s_idx, ao, gres in geom_pairs:
                so = obs_list[s_idx]
                s_tid = idx_to_track[s_idx]
                a_ev = self._extract_evidence(ao)
                a_tid = str(a_ev.get("track_key") or f"{ao['video_id']}::t{ao['track_id']}")
                if so["observation_id"] in confirmed_obs_ids or s_tid in confirmed_subj_tracks:
                    continue
                if (s_tid, a_tid) in seen_pair_tracks:
                    continue
                # Escalation boundary between Stage 1 and Stage 2
                if checked >= stage1_lim:
                    if confirmed or strategy == "fixed4_diverse" or checked >= max_lim:
                        break
                    stage_used = "stage2_adaptive_escalation"
                seen_pair_tracks.add((s_tid, a_tid))
                checked += 1

                if use_reranker:
                    a_vs = _score_pair(f"Find a {anch_cat}", ao)
                    a_sc = max(float(a_vs["comp_mask"] or 0.0), float(a_vs["soft_mask"] or 0.0))
                    anchor_ok = (a_sc > 0.50) or (ao["category"].lower() in anch_aliases and float(ao["detector_confidence"]) >= 0.30)
                    if not anchor_ok:
                        continue
                    s_vs = _score_pair(f"Find a {subj_cat}", so)
                    s_sc = max(float(s_vs["comp_mask"] or 0.0), float(s_vs["soft_mask"] or 0.0))
                    subj_ok = (s_sc > 0.50) or (so["category"].lower() in subj_aliases and float(so["detector_confidence"]) >= 0.30)
                    if not subj_ok:
                        continue
                    pair_loaded = self._pair_union_crop(so, ao, by_vf[(so["video_id"], int(so["frame_idx"]))])
                    pair_sc = _score_vlm(query, pair_loaded[0], pair_loaded[1]) if pair_loaded else 0.0
                    pair_ok = (pair_sc > 0.50) or (s_sc >= 0.90 and anchor_ok and gres["score"] >= 0.85)
                else:
                    a_sc = 1.0 if ao["category"].lower() in anch_aliases else 0.0
                    s_sc = 1.0 if so["category"].lower() in subj_aliases else 0.0
                    pair_sc = gres["score"]
                    anchor_ok = ao["category"].lower() in anch_aliases
                    subj_ok = so["category"].lower() in subj_aliases
                    pair_ok = anchor_ok and subj_ok

                if pair_ok:
                    confirmed_subj_tracks.add(s_tid)
                    confirmed_obs_ids.add(so["observation_id"])
                    confirmed.append(self._format_confirmed(
                        so,
                        rank_score=p_rank,
                        category_override=subj_cat,
                        track_history=track_histories.get(f"{so['video_id']}::t{so['track_id']}"),
                        evidence_provenance={"mode": "grounded_spatial", "track_id": s_tid},
                        spatial_provenance={
                            "relation": rel_name,
                            "anchor_observation_id": ao["observation_id"],
                            "anchor_box": ao["bbox_xyxy"],
                            "anchor_vlm": round(a_sc, 5),
                            "subject_vlm": round(s_sc, 5),
                            "pair_vlm": round(pair_sc, 5),
                            "pair_confirmed": True,
                            "geometry_status": gres["status"],
                            "geometry_score": gres["score"],
                        },
                    ))
                else:
                    review_only.append(self._format_review(
                        so,
                        rank_score=p_rank,
                        uncertainty_reason=f"spatial_pair_unconfirmed(subj={s_sc:.3f},anch={a_sc:.3f},pair={pair_sc:.3f})",
                    ))

        # ---- Branch 2: Grounded Temporal Queries ----
        elif parsed.complexity == "temporal" and parsed.temporal_intent:
            req_ev = parsed.temporal_intent
            req_cat = parsed.target_category or ""
            cat_aliases = set(CATEGORY_SYNONYMS.get(req_cat, (req_cat,)))
            c_qvec = aux_vecs.get(cat_prompt or "", q_vec)

            obs_by_vid_local: dict[tuple[str, int], int] = {}
            for i, o in enumerate(obs_list):
                ev = self._extract_evidence(o)
                if "local_obs_id" in ev:
                    obs_by_vid_local[(o["video_id"], int(ev["local_obs_id"]))] = i

            ev_cands: list[tuple[float, dict[str, Any], dict[str, Any], int]] = []
            for tkey, hist in track_histories.items():
                vid = hist["video_id"]
                if req_ev in ("first_appeared", "last_appeared"):
                    target_ts = hist["first_seen_s"] if req_ev == "first_appeared" else hist["last_seen_s"]
                    matching_idx = [
                        i for i, o in enumerate(obs_list)
                        if o["video_id"] == vid and int(o["track_id"]) == int(hist["track_id"])
                        and abs(float(o["timestamp_s"]) - float(target_ts)) <= 0.5
                    ]
                    if matching_idx:
                        oi = matching_idx[0]
                        ev_syn = {"event": req_ev, "timestamp_s": target_ts, "window_start_s": target_ts, "window_end_s": target_ts + 1.0}
                        ev_cands.append((0.55 * _cosine(c_qvec, obs_list[oi].get("semantic_vec")) + 0.45 * comb_sim[oi], ev_syn, hist, oi))
                    continue
                for ev in hist.get("events", []):
                    ev_name = str(ev.get("event") or ev.get("event_type") or "")
                    if ev_name == req_ev:
                        oi = obs_by_vid_local.get((vid, int(ev.get("obs_id", -1))))
                        if oi is None:
                            # Fallback match by track_id + timestamp
                            ev_t = float(ev.get("timestamp_s", ev.get("start_seconds", 0.0)))
                            c_idx = [
                                i for i, o in enumerate(obs_list)
                                if o["video_id"] == vid and int(o["track_id"]) == int(hist["track_id"])
                                and abs(float(o["timestamp_s"]) - ev_t) <= 0.6
                            ]
                            oi = c_idx[0] if c_idx else None
                        if oi is None:
                            continue
                        o = obs_list[oi]
                        ev_o = self._extract_evidence(o)
                        if not (o.get("quality") or {}).get("can_resolve_category", False):
                            continue
                        if float(ev_o.get("sam_score", 1.0)) < 0.50 or float(ev_o.get("component_fraction", 1.0)) < 0.50:
                            continue
                        sc = 0.55 * _cosine(c_qvec, o.get("semantic_vec")) + 0.45 * comb_sim[oi]
                        ev_cands.append((sc, ev, hist, oi))

            ev_cands.sort(key=lambda x: -x[0])
            lim_ev = 4 if strategy == "fixed4_diverse" else 12
            for idx_e, (sc_ev, ev_rec, hist, oi) in enumerate(ev_cands[:lim_ev]):
                if idx_e >= 4 and confirmed:
                    break
                if idx_e >= 4:
                    stage_used = "stage2_adaptive_escalation"
                o = obs_list[oi]
                if use_reranker:
                    cat_vs = _score_pair(f"Find a {req_cat}", o)
                    cat_vlm = max(float(cat_vs["comp_mask"] or 0.0), float(cat_vs["soft_mask"] or 0.0))
                    cat_ok = (cat_vlm > 0.50) or (o["category"].lower() in cat_aliases and float(o["detector_confidence"]) >= 0.30)
                else:
                    cat_vlm = 1.0 if o["category"].lower() in cat_aliases else 0.0
                    cat_ok = o["category"].lower() in cat_aliases
                if not cat_ok:
                    review_only.append(self._format_review(
                        o, rank_score=sc_ev, uncertainty_reason=f"temporal_category_unconfirmed(vlm={cat_vlm:.3f})"
                    ))
                    continue

                sp_prov = None
                if parsed.spatial_relation:
                    anch_cat = parsed.spatial_relation["anchor"]
                    rel_name = parsed.spatial_relation["relation"]
                    anch_aliases = set(CATEGORY_SYNONYMS.get(anch_cat, (anch_cat,)))
                    same_f = by_vf[(o["video_id"], int(o["frame_idx"]))]
                    ev_o = self._extract_evidence(o)
                    fw, fh = ev_o.get("frame_shape", [1280, 720])
                    other_boxes = [z["bbox_xyxy"] for z in same_f if z["observation_id"] != o["observation_id"]]
                    for ao in same_f:
                        if ao["observation_id"] == o["observation_id"]:
                            continue
                        gres = evaluate_grounded_spatial_relation(
                            o["bbox_xyxy"], ao["bbox_xyxy"], rel_name, frame_w=int(fw), frame_h=int(fh), other_boxes=other_boxes
                        )
                        if gres["status"] != "verified":
                            continue
                        if use_reranker:
                            s_loaded = self._resolve_view_image(ao, "soft_mask")
                            a_sc = _score_vlm(f"Find a {anch_cat}", s_loaded[0], s_loaded[1]) if s_loaded else 0.0
                            a_ok = (a_sc > 0.50) or (ao["category"].lower() in anch_aliases and float(ao["detector_confidence"]) >= 0.30)
                        else:
                            a_sc = 1.0 if ao["category"].lower() in anch_aliases else 0.0
                            a_ok = ao["category"].lower() in anch_aliases
                        if a_ok:
                            sp_prov = {
                                "relation": rel_name,
                                "anchor_observation_id": ao["observation_id"],
                                "anchor_box": ao["bbox_xyxy"],
                                "anchor_vlm": round(a_sc, 5),
                                "geometry_status": gres["status"],
                                "geometry_score": gres["score"],
                            }
                            break
                    if sp_prov is None:
                        continue

                confirmed.append(self._format_confirmed(
                    o,
                    rank_score=sc_ev,
                    category_override=req_cat or o["category"],
                    track_history=hist,
                    evidence_provenance={
                        "mode": "grounded_temporal",
                        "track_id": hist.get("d2_track_key") or f"{o['video_id']}::t{o['track_id']}",
                        "category_vlm": round(cat_vlm, 5),
                        "gap_warnings": hist.get("gap_warnings", []),
                    },
                    temporal_provenance=ev_rec,
                    spatial_provenance=sp_prov,
                ))

        # ---- Branch 3: Category / Attribute / Distinctive-Feature / OCR Queries ----
        else:
            eligible: set[int] = set()
            ineligible_review: list[dict[str, Any]] = []
            for i in ranked_indices:
                o = obs_list[i]
                ev = self._extract_evidence(o)
                qual = o.get("quality") or {}
                det_attrs = ev.get("deterministic_attributes") or (o.get("attributes") or {})
                ok_el, el_reason = is_observation_eligible(
                    qual,
                    sam_score=float(ev.get("sam_score", 1.0)),
                    component_fraction=float(ev.get("component_fraction", 1.0)),
                    has_attached_component=bool(ev.get("has_attached_component", False)),
                    requires_fine_detail=parsed.requires_fine_detail,
                    requires_ocr=parsed.requires_ocr,
                    primary_colors=parsed.primary_colors,
                    markings=parsed.markings,
                )
                if not ok_el:
                    # Keep top visibility-blocked candidates visible in separated Review Mode only!
                    if el_reason == "insufficient_color_visibility" and len(ineligible_review) < 2:
                        ineligible_review.append(self._format_review(o, rank_score=comb_sim[i], uncertainty_reason=el_reason))
                    continue
                if parsed.requires_ocr and not _ocr_matches(o.get("ocr_flat_text"), parsed.ocr_terms):
                    continue
                if parsed.primary_colors and not _color_eligible(det_attrs, parsed.primary_colors):
                    continue
                eligible.add(i)

            stage1 = select_adaptive_diverse_shortlist(
                ranked_indices, idx_to_track, eligible, stage1_budget=4, max_budget=4, stage1_confirmed=True
            )

            def _eval_batch(idxs: list[int]) -> list[dict[str, Any]]:
                hits: list[dict[str, Any]] = []
                for idx_c in idxs:
                    o = obs_list[idx_c]
                    ev = self._extract_evidence(o)
                    qual = o.get("quality") or {}
                    det_attrs = ev.get("deterministic_attributes") or (o.get("attributes") or {})
                    if not use_reranker:
                        # Lightweight non-VLM path (used strictly when caller explicitly sets use_reranker=False)
                        req_cat = parsed.target_category
                        aliases = set(CATEGORY_SYNONYMS.get(req_cat or "", (req_cat or "",))) if req_cat else set()
                        cat_hit = (not req_cat) or (o["category"].lower() in aliases) or (comb_sim[idx_c] >= 0.14)
                        if cat_hit and comb_sim[idx_c] >= 0.08:
                            hits.append(self._format_confirmed(
                                o,
                                rank_score=comb_sim[idx_c],
                                category_override=parsed.target_category or o["category"],
                                track_history=track_histories.get(f"{o['video_id']}::t{o['track_id']}"),
                                evidence_provenance={"mode": "siglip2_embedding_no_vlm", "cosine_score": round(comb_sim[idx_c], 5)},
                            ))
                        continue

                    vscores = _score_pair(query, o)
                    if vscores["comp_mask"] is None or vscores["soft_mask"] is None:
                        review_only.append(self._format_review(o, rank_score=comb_sim[idx_c], uncertainty_reason="missing_persisted_mask_views"))
                        continue
                    sc_c = float(vscores["comp_mask"])
                    sc_s = float(vscores["soft_mask"])
                    sc_t: float | None = None
                    # Lazy tight evaluation ONLY when comp_mask > 0.50 and soft_mask <= 0.50
                    if sc_c > 0.50 and sc_s <= 0.50:
                        t_loaded = self._resolve_view_image(o, "tight")
                        if t_loaded is not None:
                            sc_t = _score_vlm(query, t_loaded[0], t_loaded[1])
                            vscores["tight"] = sc_t

                    ok_v, basis = evaluate_dual_view_confirmation(
                        vlm_comp_mask=sc_c,
                        vlm_soft_mask=sc_s,
                        vlm_tight=sc_t,
                        can_resolve_category=bool(qual.get("can_resolve_category", False)),
                        component_fraction=float(ev.get("component_fraction", 1.0)),
                    )
                    # Targeted cover-illustration anti-distractor guard
                    if ok_v and any("illustration" in m for m in parsed.markings):
                        c_loaded = self._resolve_view_image(o, "comp_mask")
                        illus_sc = _score_vlm(
                            "Does this book cover clearly contain a drawn geometric or graphic illustration below the title (not just plain text)?",
                            c_loaded[0],
                            c_loaded[1],
                        ) if c_loaded else 0.0
                        vscores["illus_vlm"] = illus_sc
                        if illus_sc <= 0.50 or float(det_attrs.get("lower_white_ratio", 0.0)) < 0.015:
                            ok_v = False
                            basis = f"illustration_distractor_rejected(illus_vlm={illus_sc:.4f})"

                    if ok_v:
                        hits.append(self._format_confirmed(
                            o,
                            rank_score=comb_sim[idx_c],
                            category_override=parsed.target_category or o["category"],
                            track_history=track_histories.get(f"{o['video_id']}::t{o['track_id']}"),
                            evidence_provenance={
                                "mode": "dual_view_component_preserving",
                                "verification_basis": basis,
                                "vlm_comp_mask": round(sc_c, 5),
                                "vlm_soft_mask": round(sc_s, 5),
                                "vlm_tight": (round(sc_t, 5) if sc_t is not None else None),
                                "vlm_illus": (round(float(vscores["illus_vlm"]), 5) if vscores["illus_vlm"] is not None else None),
                                "ocr_source_obs_ids": ev.get("ocr_source_obs_ids", []) if parsed.requires_ocr else [],
                                "track_id": idx_to_track[idx_c],
                            },
                        ))
                    else:
                        review_only.append(self._format_review(
                            o,
                            rank_score=comb_sim[idx_c],
                            uncertainty_reason=basis,
                            vlm_comp=sc_c,
                            vlm_soft=sc_s,
                        ))
                return hits

            confirmed = _eval_batch(stage1)

            # Stage 2 bounded adaptive escalation ONLY when Stage 1 yields 0 confirmations and strategy permits!
            if not confirmed and strategy in ("hybrid_staged", "adaptive_d1"):
                stage_used = "stage2_adaptive_escalation"
                stage2_full = select_adaptive_diverse_shortlist(
                    ranked_indices, idx_to_track, eligible, stage1_budget=4, max_budget=12, stage1_confirmed=False
                )
                extra = [i for i in stage2_full if i not in stage1]
                # Also check 1 corroborating sibling frame per top-3 Stage-1 tracks
                track_to_idxs: dict[str, list[int]] = defaultdict(list)
                for i in ranked_indices:
                    if i in eligible:
                        track_to_idxs[idx_to_track[i]].append(i)
                for s1_idx in stage1[:3]:
                    for sib in track_to_idxs.get(idx_to_track[s1_idx], []):
                        if sib != s1_idx and sib not in stage1 and sib not in extra:
                            extra.append(sib)
                            break
                for idx_c in extra:
                    new_hits = _eval_batch([idx_c])
                    if new_hits:
                        confirmed.extend(new_hits)
                        break

            review_only.extend(ineligible_review)

        # Sort confirmed hits cleanly and cap to requested limit
        confirmed.sort(key=lambda r: (-float(r["rank_score"]), str(r["observation_id"])))
        confirmed = confirmed[: max(1, int(limit))]
        review_only.sort(key=lambda r: -float(r.get("rank_score", 0.0)))
        review_only = review_only[: max(3, min(10, int(limit)))]

        # Optional frame-level safeguard appended ONLY to review_candidates when confirmed is empty
        if not confirmed and enable_deep_fallback and not review_only:
            review_only = self._frame_safeguard_review(
                query,
                camera_ids=camera_ids,
                video_ids=video_ids,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                limit=min(3, limit),
            )

        return self._build_response(
            query=query,
            parsed=parsed,
            confirmed=confirmed,
            review=review_only,
            strategy=strategy,
            vlm_calls=vlm_calls_executed,
            vlm_cache_hits=vlm_cache_hits,
            stage_used=stage_used,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _frame_safeguard_review(
        self,
        query: str,
        *,
        camera_ids: list[str] | None,
        video_ids: list[str] | None,
        start_seconds: float | None,
        end_seconds: float | None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        frames = self.store.load_frames(
            camera_ids=camera_ids, video_ids=video_ids, start_seconds=start_seconds, end_seconds=end_seconds
        )
        if not frames:
            return []
        q_vec = self.models.embedder().encode_texts([query])[0]
        scored = [(_cosine(q_vec, f.get("semantic_vec")), f) for f in frames]
        scored.sort(key=lambda x: -x[0])
        out: list[dict[str, Any]] = []
        for sc, f in scored[:limit]:
            if sc < 0.06:
                continue
            out.append({
                "observation_id": f["frame_id"],
                "video_id": f["video_id"],
                "camera_id": f["camera_id"],
                "source_sha256": f["source_sha256"],
                "best_timestamp_s": float(f["timestamp_s"]),
                "frame_idx": int(f["frame_idx"]),
                "bbox_xyxy": f["tile_bbox_xyxy"],
                "rank_score": round(float(sc), 5),
                "uncertainty_reason": "frame_tile_recall_safeguard_unlocalized_review_only",
            })
        return out

    def search_reference_image(
        self,
        reference_image_rgb: np.ndarray,
        *,
        camera_ids: list[str] | None = None,
        video_ids: list[str] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Retrieve visually similar historical observations using SigLIP 2 + SIFT RANSAC (hypothesis only)."""
        t0 = time.perf_counter()
        if (camera_ids is not None and len(camera_ids) == 0) or (video_ids is not None and len(video_ids) == 0):
            return {
                "overall_outcome": "no_reliable_match",
                "product_outcome": "insufficient_evidence",
                "accepted_count": 0,
                "confirmed_count": 0,
                "accepted_results": [],
                "confirmed_results": [],
                "review_mode_candidates": [],
                "identity_disclaimer": "Visual similarity is an investigative hypothesis only, never confirmed physical identity.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        obs_rows = self.store.load_observations(camera_ids=camera_ids, video_ids=video_ids)
        obs_rows = [o for o in obs_rows if not self._extract_evidence(o).get("is_child_component")]
        if not obs_rows:
            return {
                "overall_outcome": "no_reliable_match",
                "product_outcome": "insufficient_evidence",
                "accepted_count": 0,
                "confirmed_count": 0,
                "accepted_results": [],
                "confirmed_results": [],
                "review_mode_candidates": [],
                "identity_disclaimer": "Visual similarity is an investigative hypothesis only, never confirmed physical identity.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        ref_vec = self.models.embedder().encode_images([reference_image_rgb], batch_size=1)[0]
        scored = [(_cosine(ref_vec, o.get("semantic_vec")), o) for o in obs_rows]
        scored.sort(key=lambda x: -x[0])

        from src.eval_lab.adapters.matching_seg_track import OpenCVLocalMatcher
        sift = OpenCVLocalMatcher("sift")
        confirmed: list[dict[str, Any]] = []
        review: list[dict[str, Any]] = []
        for sim, o in scored[: max(12, limit * 2)]:
            loaded = self._resolve_view_image(o, "comp_mask")
            inliers = 0
            geom_ok = False
            if loaded is not None:
                m = sift.match(reference_image_rgb, np.asarray(loaded[0]))
                inliers = int(m.inlier_count)
                geom_ok = bool(m.geometric_verified)
            item = self._format_confirmed(
                o,
                rank_score=float(sim) + (0.15 if geom_ok else 0.0),
                category_override=o["category"],
                track_history=None,
                evidence_provenance={
                    "mode": "reference_image_siglip2_sift",
                    "siglip2_cosine": round(float(sim), 5),
                    "sift_inliers": inliers,
                    "geometric_verified": geom_ok,
                    "identity_claim": "hypothesis_only",
                },
            )
            if geom_ok or sim >= 0.72:
                confirmed.append(item)
            elif sim >= 0.45:
                review.append(self._format_review(o, rank_score=float(sim), uncertainty_reason=f"visual_hypothesis_only(sim={sim:.3f},inliers={inliers})"))

        confirmed = confirmed[:limit]
        review = review[: min(5, limit)]
        prod = classify_product_outcome(confirmed_candidates=confirmed, review_candidates=review)
        return {
            "overall_outcome": "possible_match" if confirmed else "no_reliable_match",
            "product_outcome": prod["product_outcome"],
            "accepted_count": len(confirmed),
            "confirmed_count": len(confirmed),
            "accepted_results": confirmed,
            "confirmed_results": confirmed,
            "review_mode_count": len(review),
            "review_mode_candidates": review,
            "identity_disclaimer": "Visual similarity is an investigative hypothesis only, never confirmed physical identity.",
            "model_versions": pinned_model_manifest(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @staticmethod
    def _format_confirmed(
        obs_row: dict[str, Any],
        *,
        rank_score: float,
        category_override: str,
        track_history: dict[str, Any] | None,
        evidence_provenance: dict[str, Any],
        spatial_provenance: dict[str, Any] | None = None,
        temporal_provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "observation_id": obs_row["observation_id"],
            "video_id": obs_row["video_id"],
            "camera_id": obs_row["camera_id"],
            "source_sha256": obs_row["source_sha256"],
            "frame_idx": int(obs_row["frame_idx"]),
            "best_timestamp_s": round(float(obs_row["timestamp_s"]), 4),
            "duration_s": round(float(obs_row["duration_s"]), 4),
            "track_id": int(obs_row["track_id"]),
            "category": category_override,
            "detector_category": obs_row["category"],
            "bbox_xyxy": obs_row["bbox_xyxy"],
            "rank_score": round(float(rank_score), 5),
            "ocr_text": obs_row.get("ocr_flat_text", ""),
            "quality": obs_row.get("quality", {}),
            "evidence_provenance": evidence_provenance,
            "spatial_provenance": spatial_provenance,
            "temporal_provenance": temporal_provenance,
            "track_history": (
                {
                    "first_seen_s": track_history.get("first_seen_s"),
                    "last_seen_s": track_history.get("last_seen_s"),
                    "status": track_history.get("status"),
                    "gap_warnings": track_history.get("gap_warnings", []),
                }
                if track_history
                else None
            ),
        }

    @staticmethod
    def _format_review(
        obs_row: dict[str, Any],
        *,
        rank_score: float,
        uncertainty_reason: str,
        vlm_comp: float | None = None,
        vlm_soft: float | None = None,
    ) -> dict[str, Any]:
        return {
            "observation_id": obs_row["observation_id"],
            "video_id": obs_row["video_id"],
            "camera_id": obs_row["camera_id"],
            "source_sha256": obs_row["source_sha256"],
            "frame_idx": int(obs_row["frame_idx"]),
            "best_timestamp_s": round(float(obs_row["timestamp_s"]), 4),
            "bbox_xyxy": obs_row["bbox_xyxy"],
            "category": obs_row["category"],
            "rank_score": round(float(rank_score), 5),
            "vlm_comp_mask": round(vlm_comp, 5) if vlm_comp is not None else None,
            "vlm_soft_mask": round(vlm_soft, 5) if vlm_soft is not None else None,
            "uncertainty_reason": uncertainty_reason,
        }

    @staticmethod
    def _build_response(
        *,
        query: str,
        parsed: ParsedQuery,
        confirmed: list[dict[str, Any]],
        review: list[dict[str, Any]],
        strategy: str,
        vlm_calls: int,
        vlm_cache_hits: int,
        stage_used: str,
        elapsed_ms: float,
    ) -> dict[str, Any]:
        prod = classify_product_outcome(confirmed_candidates=confirmed, review_candidates=review)
        overall = (
            "strong_match"
            if prod["product_outcome"] == "confirmed_match"
            else ("possible_match" if prod["product_outcome"] == "possible_match_review_only" else "no_reliable_match")
        )
        return {
            "query": query,
            "parsed_query": parsed.to_dict(),
            "overall_outcome": overall,
            "product_outcome": prod["product_outcome"],
            "accepted_count": prod["confirmed_count"],
            "confirmed_count": prod["confirmed_count"],
            "accepted_results": prod["confirmed_results"],
            "confirmed_results": prod["confirmed_results"],
            "review_mode_count": prod["review_mode_count"],
            "review_mode_candidates": prod["review_mode_candidates"],
            "uncertain_results": prod["review_mode_candidates"],
            "review_mode_notice": prod["review_mode_notice"],
            "verification_strategy": strategy,
            "verification_stage_used": stage_used,
            "vlm_calls": int(vlm_calls),
            "vlm_cache_hits": int(vlm_cache_hits),
            "stack_version": GATE_D2_STACK_VERSION,
            "semantic_model": SIGLIP2_384_VERSION,
            "model_versions": pinned_model_manifest(),
            "latency_ms": round(float(elapsed_ms), 2),
        }


class GateD2RuntimeEngine:
    """Unified runtime engine facade exposing ``index_video``, ``search_text``, and ``search_reference_image``."""

    def __init__(
        self,
        store: Any,
        *,
        models: GateD2ModelPool | None = None,
        artifacts_root: Path | None = None,
        detector_mode: str = "dual",
        default_strategy: str = "hybrid_staged",
        indexing_tier: str = "tiered_realtime",
        enable_motion_sampling: bool = True,
        unload_after_index: bool = False,
        enable_representative_ocr: bool = True,
        enable_raft: bool = True,
    ) -> None:
        self.store = store
        self.models = models or GateD2ModelPool()
        self.indexer = GateD2IndexingService(
            store,
            self.models,
            artifacts_root=artifacts_root,
            detector_mode=detector_mode,
            indexing_tier=indexing_tier,
            enable_motion_sampling=enable_motion_sampling,
            enable_representative_ocr=enable_representative_ocr,
            enable_raft=enable_raft,
            unload_after_index=unload_after_index,
        )
        self.searcher = GateD2SearchService(
            store,
            self.models,
            artifacts_root=artifacts_root,
            default_strategy=default_strategy,
        )
        # Expose embedder handle for startup pre-warming compatibility
        self.embedder = self.models._embedder

    def _acquire_adapter(self, slot: str, adapter: Any, *, estimated_vram_mb: float = 850.0) -> Any:
        # Route prewarm 'embedder' slot to canonical models.embedder() key so SigLIP 2 is never double-counted
        if slot in ("embedder", "siglip2") and adapter is self.models._embedder:
            return self.models.embedder()
        return self.models._acquire_gpu(slot, adapter, est_vram_mb=estimated_vram_mb)

    def prepare_index_bundle(self, video_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        self.indexer.store = self.store
        return self.indexer.prepare_index_bundle(video_path, **kwargs)

    def persist_index_bundle(self, bundle: dict[str, Any], *, store: Any | None = None) -> dict[str, Any]:
        target = store if store is not None else self.store
        return self.indexer.persist_index_bundle(bundle, store=target)

    def index_video(self, video_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        # Sync store in case publish_claim() swapped a transaction-scoped copy onto self.store
        self.indexer.store = self.store
        return self.indexer.index_video(video_path, **kwargs)

    def search_text(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self.searcher.store = self.store
        return self.searcher.search_text(query, **kwargs)

    def search_reference_image(self, reference_image_rgb: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        self.searcher.store = self.store
        return self.searcher.search_reference_image(reference_image_rgb, **kwargs)
