"""PostgreSQL 17 + pgvector HNSW Scale & Camera-Scoped RBAC Validation (>= 14,227 rows).

Re-validates the fixed pgvector HNSW retrieval (ef_search >= 100, hnsw.iterative_scan=relaxed_order,
and unscoped top-300 U category-filtered top-120 union) plus defense-in-depth camera-scoped RBAC
against a live PostgreSQL 17 + pgvector 0.8.7 database populated with 15,000 observations
(strictly >= 14,227, reproducing the 30-minute 1-camera chair/suitcase clutter dominance regime
using authentic SigLIP 2 Base 384 768-dim embeddings).

Verifies BOTH:
  1. Direct HNSW index scan (SET LOCAL enable_seqscan = off, EXPLAIN confirms Index Scan using HNSW)
     comparing legacy (ef_search=40, iterative_scan=off) vs fixed (ef_search>=240, iterative_scan=relaxed_order).
  2. Production PostgresObservationStore.search_observations_vector_768() + load_observations_by_ids()
     and GateD2SearchService.search_text() end-to-end on CUDA with Qwen3-VL verification and strict RBAC.

Usage:
    python -m tools.perf_hnsw_scale_validation --rows 15000 --out outputs/PerfOpt/hnsw_scale_validation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from psycopg import sql
from pgvector import Vector

from src.fine_grained.d2_models import GateD2ModelPool, SIGLIP2_384_VERSION
from src.fine_grained.d2_search_service import GateD2SearchService
from src.fine_grained.gpu_manager import GPUResourceManager, assert_adapter_on_cuda
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.pg_store import PostgresObservationStore
from src.fine_grained.query_parser import CATEGORY_SYNONYMS, parse_query
from src.pg_config import connection_parameters, migrate, open_database


PERF_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-perf")
RD_ROOT = Path(r"C:\Users\hp\Documents\ChatGPT\jarvistrace-rd")
ABLATION_WORK = PERF_ROOT / "outputs" / "PerfOpt" / "ablation_work"

# Exact verified dev_4s_canonical observations (from ablation_and_accuracy.json) for E2E VLM grounding
VERIFIED_DEV4S_OBS_IDS: dict[str, str] = {
    "laptop": "c78cf17444a79cc05fe4f3457118c065",
    "water bottle": "b2fc314f63f868bca458f8bbce582d3e",
    "backpack": "bc48ff8ac555d0f837f9feda297f7399",
    "notebook": "e79b3c828dff70ca275a340b32227234",
    "book": "f5b3385a9099b32c57bd3c06f7acd0f3",
}


def _load_real_seed_observations() -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Load authentic SigLIP 2 768-dim embeddings + crop/mask metadata from preserved ablation caches."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    sources = [
        ("mevid_g", ABLATION_WORK / "G_plus_furniture_proximity" / "obs.sqlite3"),
        ("dev_4s", ABLATION_WORK / "acc_dev_4s_canonical" / "obs.sqlite3"),
        ("gen_4s", ABLATION_WORK / "acc_gen_4s_canonical" / "obs.sqlite3"),
    ]
    for src_tag, db_path in sources:
        if not db_path.is_file():
            continue
        st = ObservationStore(db_path)
        for r in st.load_observations():
            s_vec = r.get("semantic_vec")
            if s_vec is None:
                continue
            vec = np.asarray(s_vec, dtype=np.float32).copy()
            if vec.shape != (768,) or not np.all(np.isfinite(vec)):
                continue
            a_vec = r.get("appearance_vec")
            app_vec = np.asarray(a_vec, dtype=np.float32).copy() if a_vec is not None else vec.copy()
            if app_vec.shape != (768,) or not np.all(np.isfinite(app_vec)):
                app_vec = vec.copy()
            ev = dict(r.get("evidence") or {})
            if ev.get("is_child_component"):
                continue
            cat = str(r.get("category") or "").strip().lower()
            if not cat:
                continue
            item = {
                "src_tag": src_tag,
                "src_obs_id": str(r["observation_id"]),
                "category": cat,
                "detector_confidence": float(r.get("detector_confidence") or 0.5),
                "detector_model": str(r.get("detector_model") or "omdet-turbo"),
                "bbox_xyxy": list(r.get("bbox_xyxy") or [10.0, 10.0, 100.0, 100.0]),
                "crop_path": str(r.get("crop_path") or ""),
                "mask_path": str(r.get("mask_path") or ""),
                "quality": dict(r.get("quality") or {}),
                "attributes": dict(r.get("attributes") or {}),
                "ocr_spans": list(r.get("ocr_spans") or []),
                "spatial_relations": list(r.get("spatial_relations") or []),
                "semantic_vec": vec,
                "appearance_vec": app_vec,
                "evidence": ev,
            }
            by_cat.setdefault(cat, []).append(item)
            by_id[item["src_obs_id"]] = item
    return by_cat, by_id


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-9 else v.astype(np.float32)


def _hnsw_scan_query(
    store: PostgresObservationStore,
    q_vec: np.ndarray,
    *,
    camera_ids: list[str] | None,
    categories: list[str] | None = None,
    limit: int = 300,
    ef_search: int = 40,
    iterative_scan: str = "off",
    force_index_only: bool = True,
) -> list[dict[str, Any]]:
    """Run an HNSW index scan with explicit pgvector GUC settings to compare legacy vs fixed behavior."""
    if camera_ids is not None and len(camera_ids) == 0:
        return []
    q = _normalize(np.asarray(q_vec, dtype=np.float32))
    where = ["embedding_768 IS NOT NULL"]
    params: list[Any] = [Vector(q)]
    if camera_ids is not None:
        where.append("camera_id = ANY(%s)")
        params.append(list(camera_ids))
    if categories:
        where.append("LOWER(category) = ANY(%s)")
        params.append([c.lower() for c in categories])
    params.append(Vector(q))
    params.append(int(limit))
    with store._connect(readonly=True) as db:
        if force_index_only:
            db.execute("SET LOCAL enable_seqscan = off")
            db.execute("SET LOCAL enable_bitmapscan = off")
        db.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
        db.execute(f"SET LOCAL hnsw.iterative_scan = {iterative_scan}")
        rows = db.execute(
            f"""
            SELECT observation_id, camera_id, video_id, category,
                   1.0 - (embedding_768 <=> %s) AS similarity
            FROM fg_observations
            WHERE {' AND '.join(where)}
            ORDER BY embedding_768 <=> %s ASC
            LIMIT %s
            """,
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def run_validation(
    *,
    total_rows: int = 15000,
    seed: int = 42,
    run_e2e_vlm: bool = True,
) -> dict[str, Any]:
    if total_rows < 14227:
        raise ValueError(f"total_rows must be >= 14227 (got {total_rows})")

    seeds_by_cat, seeds_by_id = _load_real_seed_observations()
    clutter_pool: list[dict[str, Any]] = []
    # Replicate MEVID 30-min waiting-room clutter distribution (dominated by chairs + distant suitcases)
    for c in ("chair", "suitcase"):
        clutter_pool.extend(seeds_by_cat.get(c, []))
    if len(clutter_pool) < 50:
        raise RuntimeError(f"Insufficient real MEVID clutter embeddings loaded: {len(clutter_pool)}")

    # Camera-isolated rare target populations (12 rows each = 0.08% selectivity inside 15,000 rows!)
    # Each target category exists ONLY on its assigned camera for strict cross-camera RBAC verification.
    target_specs = [
        ("CAM-SCALE-A", "Find a backpack", "backpack", ("backpack",), 12, "vid_scale_a_01"),
        ("CAM-SCALE-A", "Find a black laptop", "laptop", ("laptop", "laptop notebook"), 12, "vid_scale_a_02"),
        ("CAM-SCALE-A", "Find a blue spiral notebook", "notebook", ("notebook",), 12, "vid_scale_a_03"),
        ("CAM-SCALE-A", "Find a phone", "phone", ("phone",), 12, "vid_scale_a_04"),
        ("CAM-SCALE-B", "Find a water bottle", "water bottle", ("water bottle", "bottle"), 12, "vid_scale_b_01"),
        ("CAM-SCALE-B", "Find a red textbook with a white cover illustration", "book", ("book",), 12, "vid_scale_b_02"),
        ("CAM-SCALE-B", "Find a power bank", "power bank", ("power bank",), 12, "vid_scale_b_03"),
        ("CAM-SCALE-C", "Find a charger", "charger", ("charger",), 12, "vid_scale_c_01"),
    ]
    target_total = sum(spec[4] for spec in target_specs)
    clutter_total = total_rows - target_total

    schema = f"hnsw_scale_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(**connection_parameters()) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))

    t_start = time.perf_counter()
    try:
        with open_database(schema=schema) as conn:
            conn.execute("""CREATE TABLE video_recordings (
                video_id TEXT PRIMARY KEY, local_video_path TEXT NOT NULL, camera_id TEXT NOT NULL,
                fps DOUBLE PRECISION NOT NULL, duration_seconds DOUBLE PRECISION NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
            conn.execute("""CREATE TABLE scenes (id BIGSERIAL PRIMARY KEY, video_id TEXT NOT NULL,
                camera_id TEXT NOT NULL, start_seconds NUMERIC NOT NULL, end_seconds NUMERIC NOT NULL,
                description TEXT NOT NULL, embedding_model TEXT NOT NULL, embedding vector(384) NOT NULL)""")
            conn.execute("""CREATE TABLE frame_candidates (id BIGSERIAL PRIMARY KEY,
                video_id TEXT REFERENCES video_recordings(video_id), timestamp_seconds NUMERIC, frame_path TEXT)""")
            conn.execute("""CREATE TABLE temporal_window_index (video_id TEXT REFERENCES video_recordings(video_id),
                scene_id BIGINT REFERENCES scenes(id))""")
        migrate(schema=schema)

        pg_store = PostgresObservationStore(
            connect=lambda **kw: open_database(schema=schema, **kw),
            schema=schema,
            artifacts_root=ABLATION_WORK / "acc_dev_4s_canonical" / "art",
        )

        cam_videos = [
            ("vid_clutter_a", "CAM-SCALE-A"),
            ("vid_clutter_b", "CAM-SCALE-B"),
            ("vid_clutter_c", "CAM-SCALE-C"),
        ] + [(spec[5], spec[0]) for spec in target_specs]
        with pg_store._connect() as db:
            for vid, cam in cam_videos:
                db.execute(
                    "INSERT INTO video_recordings(video_id, local_video_path, camera_id, fps, duration_seconds) "
                    "VALUES (%s, %s, %s, 15.0, 20.0) ON CONFLICT DO NOTHING",
                    (vid, f"/scale/{vid}.mp4", cam),
                )

        rng = np.random.default_rng(seed)
        t_ins0 = time.perf_counter()
        rows_to_insert: list[tuple[Any, ...]] = []
        target_ids_by_spec: dict[str, set[str]] = {}
        target_ids_by_cam: dict[str, list[str]] = {"CAM-SCALE-A": [], "CAM-SCALE-B": [], "CAM-SCALE-C": []}

        # 1. Clutter rows distributed across CAM-SCALE-A (60%), CAM-SCALE-B (30%), CAM-SCALE-C (10%)
        clutter_cams = (
            ["CAM-SCALE-A"] * int(clutter_total * 0.60)
            + ["CAM-SCALE-B"] * int(clutter_total * 0.30)
            + ["CAM-SCALE-C"] * (clutter_total - int(clutter_total * 0.60) - int(clutter_total * 0.30))
        )
        clutter_vid_map = {
            "CAM-SCALE-A": "vid_clutter_a",
            "CAM-SCALE-B": "vid_clutter_b",
            "CAM-SCALE-C": "vid_clutter_c",
        }
        dummy_sha = hashlib.sha256(b"scale-clutter").hexdigest()
        for idx, cam in enumerate(clutter_cams):
            src = clutter_pool[idx % len(clutter_pool)]
            jitter = rng.normal(0.0, 0.015, size=768).astype(np.float32)
            s_vec = _normalize(src["semantic_vec"] + jitter)
            a_vec = _normalize(src["appearance_vec"] + jitter)
            oid = f"clutter_{idx:05d}"
            rows_to_insert.append(
                (
                    oid, cam, clutter_vid_map[cam], dummy_sha, f"/scale/{clutter_vid_map[cam]}.mp4",
                    idx % 300, float((idx % 300) * 2.0), 20.0, (idx % 50) + 1, src["category"],
                    src["detector_confidence"], src["detector_model"],
                    json.dumps(src["bbox_xyxy"]), src["crop_path"], src["mask_path"],
                    json.dumps(src["quality"]), json.dumps(src["attributes"]), "",
                    json.dumps(src["ocr_spans"]), json.dumps(src["spatial_relations"]),
                    SIGLIP2_384_VERSION, s_vec.tobytes(),
                    f"{SIGLIP2_384_VERSION}:tight", a_vec.tobytes(),
                    None, Vector(s_vec),
                    json.dumps({"is_child_component": False, "track_key": f"{clutter_vid_map[cam]}::t{(idx % 50) + 1}"}),
                )
            )

        # 2. Buried authentic target rows (using verified dev_4s clear observations when available!)
        for cam, q_txt, t_cat, seed_cats, count, vid in target_specs:
            pool: list[dict[str, Any]] = []
            verified_id = VERIFIED_DEV4S_OBS_IDS.get(t_cat)
            if verified_id and verified_id in seeds_by_id:
                pool.append(seeds_by_id[verified_id])
            for sc in seed_cats:
                for cand in seeds_by_cat.get(sc, []):
                    if cand["src_obs_id"] != verified_id:
                        pool.append(cand)
            if not pool:
                raise RuntimeError(f"No real seed embeddings found for {t_cat} ({seed_cats})")
            tids: set[str] = set()
            for j in range(count):
                # Anchor first 4 instances on the verified dev_4s crop (if present) for clean E2E VLM grounding
                if verified_id and verified_id in seeds_by_id and j < 4:
                    src = seeds_by_id[verified_id]
                    jitter_sd = 0.0 if j == 0 else 0.005
                else:
                    src = pool[j % len(pool)]
                    jitter_sd = 0.0 if j < len(pool) else 0.008
                s_vec = _normalize(src["semantic_vec"] + (rng.normal(0.0, jitter_sd, size=768).astype(np.float32) if jitter_sd > 0 else 0.0))
                a_vec = _normalize(src["appearance_vec"] + (rng.normal(0.0, jitter_sd, size=768).astype(np.float32) if jitter_sd > 0 else 0.0))
                oid = f"target_{t_cat.replace(' ', '_')}_{cam}_{j:02d}"
                tids.add(oid)
                target_ids_by_cam[cam].append(oid)
                ev = dict(src["evidence"])
                ev["is_child_component"] = False
                ev["track_key"] = f"{vid}::tr{j + 1:03d}"
                # Ensure view_files resolve cleanly even when video_id is renamed for scale isolation
                if src["crop_path"] and src["mask_path"]:
                    ev["view_files"] = {
                        "comp_mask": src["crop_path"],
                        "soft_mask": src["mask_path"],
                        "tight": src["crop_path"].replace("_comp.png", "_tight.png") if "_comp.png" in src["crop_path"] else src["crop_path"],
                    }
                ocr_flat = " ".join(
                    str(s.get("text", "")).strip() for s in src["ocr_spans"] if str(s.get("text", "")).strip()
                )
                rows_to_insert.append(
                    (
                        oid, cam, vid, dummy_sha, f"/scale/{vid}.mp4",
                        j * 4, float(j * 2.0), 20.0, j + 1, t_cat,
                        src["detector_confidence"], src["detector_model"],
                        json.dumps(src["bbox_xyxy"]), src["crop_path"], src["mask_path"],
                        json.dumps(src["quality"]), json.dumps(src["attributes"]), ocr_flat,
                        json.dumps(src["ocr_spans"]), json.dumps(src["spatial_relations"]),
                        SIGLIP2_384_VERSION, s_vec.tobytes(),
                        f"{SIGLIP2_384_VERSION}:tight", a_vec.tobytes(),
                        None, Vector(s_vec),
                        json.dumps(ev),
                    )
                )
            target_ids_by_spec[q_txt] = tids

        insert_sql = """
            INSERT INTO fg_observations(
                observation_id, camera_id, video_id, source_sha256, source_video_path,
                frame_idx, timestamp_seconds, duration_seconds, track_id, category,
                detector_confidence, detector_model, bbox_json, crop_path, mask_ref,
                quality_json, attributes_json, ocr_flat_text, ocr_json, spatial_json,
                semantic_model, semantic_vec,
                appearance_model, appearance_vec,
                embedding_512, embedding_768, evidence_json
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s
            )
        """
        with pg_store._connect() as db:
            with db.cursor() as cur:
                cur.executemany(insert_sql, rows_to_insert)
            db.execute("ANALYZE fg_observations")
            actual_count = int(db.execute("SELECT COUNT(*) AS n FROM fg_observations").fetchone()["n"])
            pgv_ver = str(db.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()["extversion"])
            cat_dist = {
                r["category"]: int(r["n"])
                for r in db.execute(
                    "SELECT category, COUNT(*) AS n FROM fg_observations GROUP BY category ORDER BY n DESC"
                ).fetchall()
            }
        insert_s = round(time.perf_counter() - t_ins0, 3)

        gm = GPUResourceManager(allow_cpu_fallback=False)
        hub = GateD2ModelPool(gpu_manager=gm, aux_dir=RD_ROOT / "outputs" / "GateC")
        emb = hub.embedder()
        assert_adapter_on_cuda(emb, "siglip2_hnsw_scale")

        # Verify HNSW index ix_fg_observations_cosine_768 exists in pg_indexes AND is used by EXPLAIN
        # (both under enable_seqscan=off matching Arms 1 & 2, plus recording default planner choice transparently)
        q_probe = _normalize(emb.encode_texts(["Find a backpack"])[0])
        with pg_store._connect(readonly=True) as db:
            idx_defs = {
                r["indexname"]: r["indexdef"]
                for r in db.execute(
                    "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = 'fg_observations'",
                    (schema,),
                ).fetchall()
            }
            db.execute("SET LOCAL hnsw.ef_search = 240")
            db.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            explain_default_planner = [
                r["QUERY PLAN"]
                for r in db.execute(
                    """
                    EXPLAIN SELECT observation_id, 1.0 - (embedding_768 <=> %s) AS sim
                    FROM fg_observations
                    WHERE embedding_768 IS NOT NULL AND camera_id = ANY(%s)
                    ORDER BY embedding_768 <=> %s ASC LIMIT 120
                    """,
                    (Vector(q_probe), ["CAM-SCALE-A"], Vector(q_probe)),
                ).fetchall()
            ]
            db.execute("SET LOCAL enable_seqscan = off")
            db.execute("SET LOCAL enable_bitmapscan = off")
            explain_hnsw_index = [
                r["QUERY PLAN"]
                for r in db.execute(
                    """
                    EXPLAIN SELECT observation_id, 1.0 - (embedding_768 <=> %s) AS sim
                    FROM fg_observations
                    WHERE embedding_768 IS NOT NULL
                    ORDER BY embedding_768 <=> %s ASC LIMIT 120
                    """,
                    (Vector(q_probe), Vector(q_probe)),
                ).fetchall()
            ]
        hnsw_index_verified = (
            "ix_fg_observations_cosine_768" in idx_defs
            and "using hnsw" in idx_defs["ix_fg_observations_cosine_768"].lower()
            and any("ix_fg_observations_cosine_768" in ln for ln in explain_hnsw_index)
        )

        # Run 3-arm retrieval comparison across all 8 buried positive targets (12 rows each = 96 targets inside 15,000 rows)
        positive_results: list[dict[str, Any]] = []
        legacy_latencies_ms: list[float] = []
        hnsw_forced_latencies_ms: list[float] = []
        prod_latencies_ms: list[float] = []

        for cam, q_txt, t_cat, _seed_cats, count, _vid in target_specs:
            parsed = parse_query(q_txt)
            q_vec = _normalize(emb.encode_texts([q_txt])[0])
            expected_ids = target_ids_by_spec[q_txt]
            cat_aliases = sorted(set(CATEGORY_SYNONYMS.get(parsed.target_category or t_cat, (t_cat,)) + (t_cat,)))

            # Arm 1: Legacy HNSW (ef_search=40, iterative_scan=off, no category union)
            t0 = time.perf_counter()
            leg_hits = _hnsw_scan_query(
                pg_store, q_vec, camera_ids=[cam], limit=300, ef_search=40, iterative_scan="off", force_index_only=True
            )
            leg_ms = (time.perf_counter() - t0) * 1000.0
            legacy_latencies_ms.append(leg_ms)
            leg_matched = [h["observation_id"] for h in leg_hits if h["observation_id"] in expected_ids]

            # Arm 2: Forced HNSW Index Scan ONLY with fixed iterative_scan=relaxed_order + category union
            t_h0 = time.perf_counter()
            fh_unscoped = _hnsw_scan_query(
                pg_store, q_vec, camera_ids=[cam], limit=300, ef_search=600, iterative_scan="relaxed_order", force_index_only=True
            )
            fh_cat = _hnsw_scan_query(
                pg_store, q_vec, camera_ids=[cam], categories=cat_aliases, limit=120, ef_search=240, iterative_scan="relaxed_order", force_index_only=True
            )
            fh_ms = (time.perf_counter() - t_h0) * 1000.0
            hnsw_forced_latencies_ms.append(fh_ms)
            fh_ids = {h["observation_id"] for h in fh_unscoped} | {h["observation_id"] for h in fh_cat}
            fh_matched = [oid for oid in fh_ids if oid in expected_ids]

            # Arm 3: Exact Production PostgresObservationStore.search_observations_vector_768() + load_observations_by_ids()
            t1 = time.perf_counter()
            unscoped_hits = pg_store.search_observations_vector_768(q_vec, camera_ids=[cam], limit=300)
            hit_ids = [h["observation_id"] for h in unscoped_hits]
            cat_hits = pg_store.search_observations_vector_768(
                q_vec, camera_ids=[cam], categories=cat_aliases, limit=120
            )
            seen = set(hit_ids)
            for h in cat_hits:
                if h["observation_id"] not in seen:
                    hit_ids.append(h["observation_id"])
                    seen.add(h["observation_id"])
            hydrated = pg_store.load_observations_by_ids(hit_ids, camera_ids=[cam])
            prod_ms = (time.perf_counter() - t1) * 1000.0
            prod_latencies_ms.append(prod_ms)

            prod_matched = [o["observation_id"] for o in hydrated if o["observation_id"] in expected_ids]
            wrong_cam_rows = [o["observation_id"] for o in hydrated if o["camera_id"] != cam]

            positive_results.append(
                {
                    "camera_id": cam,
                    "query": q_txt,
                    "target_category": t_cat,
                    "buried_target_count": count,
                    "selectivity_pct": round(100.0 * count / actual_count, 4),
                    "legacy_ef40_hits_returned": len(leg_hits),
                    "legacy_ef40_targets_found": len(leg_matched),
                    "forced_hnsw_iterative_targets_found": len(fh_matched),
                    "prod_store_union_targets_found": len(prod_matched),
                    "prod_store_union_recall": round(len(prod_matched) / count, 4),
                    "wrong_camera_leak_count": len(wrong_cam_rows),
                    "legacy_ef40_ms": round(leg_ms, 2),
                    "forced_hnsw_iterative_ms": round(fh_ms, 2),
                    "prod_store_union_plus_hydrate_ms": round(prod_ms, 2),
                }
            )

        # Camera-scoped authorization (RBAC) verification matrix at 15,000 rows
        rbac_checks: list[dict[str, Any]] = []
        q_wb = _normalize(emb.encode_texts(["Find a water bottle"])[0])
        cross_hits_1 = pg_store.search_observations_vector_768(
            q_wb, camera_ids=["CAM-SCALE-A"], categories=["water bottle", "bottle"], limit=120
        )
        rbac_checks.append(
            {
                "check": "cross_camera_vector_search_camA_for_camB_bottle",
                "returned": len(cross_hits_1),
                "leaked_other_camera": sum(1 for h in cross_hits_1 if h["camera_id"] != "CAM-SCALE-A"),
                "passed": len(cross_hits_1) == 0,
            }
        )
        q_lap = _normalize(emb.encode_texts(["Find a black laptop"])[0])
        cross_hits_2 = pg_store.search_observations_vector_768(
            q_lap, camera_ids=["CAM-SCALE-B"], categories=["laptop"], limit=120
        )
        rbac_checks.append(
            {
                "check": "cross_camera_vector_search_camB_for_camA_laptop",
                "returned": len(cross_hits_2),
                "leaked_other_camera": sum(1 for h in cross_hits_2 if h["camera_id"] != "CAM-SCALE-B"),
                "passed": len(cross_hits_2) == 0,
            }
        )
        unauth_hits = pg_store.search_observations_vector_768(q_probe, camera_ids=["CAM-UNAUTH"], limit=300)
        rbac_checks.append(
            {
                "check": "unauthorized_camera_vector_search",
                "returned": len(unauth_hits),
                "passed": len(unauth_hits) == 0,
            }
        )
        empty_hits = pg_store.search_observations_vector_768(q_probe, camera_ids=[], limit=300)
        rbac_checks.append(
            {
                "check": "empty_camera_list_fail_closed_vector_search",
                "returned": len(empty_hits),
                "passed": len(empty_hits) == 0,
            }
        )
        cam_a_ids = target_ids_by_cam["CAM-SCALE-A"][:10]
        inject_wrong = pg_store.load_observations_by_ids(cam_a_ids, camera_ids=["CAM-SCALE-B"])
        inject_empty = pg_store.load_observations_by_ids(cam_a_ids, camera_ids=[])
        inject_ok = pg_store.load_observations_by_ids(cam_a_ids, camera_ids=["CAM-SCALE-A"])
        rbac_checks.append(
            {
                "check": "direct_id_hydration_rbac_defense_in_depth",
                "requested_camA_ids": len(cam_a_ids),
                "returned_for_camB": len(inject_wrong),
                "returned_for_empty": len(inject_empty),
                "returned_for_camA": len(inject_ok),
                "passed": len(inject_wrong) == 0 and len(inject_empty) == 0 and len(inject_ok) == len(cam_a_ids),
            }
        )

        # End-to-End GateD2SearchService verification on the 15,000-row PG17 DB with CUDA Qwen3-VL
        e2e_checks: list[dict[str, Any]] = []
        qwen_device: str | None = None
        if run_e2e_vlm:
            svc = GateD2SearchService(
                pg_store,
                hub,
                artifacts_root=ABLATION_WORK / "acc_dev_4s_canonical" / "art",
                default_strategy="fixed4_diverse",
            )
            e2e_specs = [
                ("Find a backpack", ["CAM-SCALE-A"], True, "CAM-SCALE-A"),
                ("Find a black laptop", ["CAM-SCALE-A"], True, "CAM-SCALE-A"),
                ("Find a water bottle", ["CAM-SCALE-B"], True, "CAM-SCALE-B"),
                ("Find a red textbook with a white cover illustration", ["CAM-SCALE-B"], True, "CAM-SCALE-B"),
                ("Find a water bottle", ["CAM-SCALE-A"], False, "CAM-SCALE-A"),  # RBAC cross-cam denial!
                ("Find a backpack", ["CAM-SCALE-B"], False, "CAM-SCALE-B"),  # RBAC cross-cam denial!
                ("Find a red umbrella", ["CAM-SCALE-A", "CAM-SCALE-B"], False, None),  # Absent negative!
                ("Find a green bicycle helmet", ["CAM-SCALE-A", "CAM-SCALE-B"], False, None),  # Absent negative!
                ("Find a backpack", [], False, None),  # Fail-closed empty camera list!
            ]
            for q_txt, cams, expect_pos, expected_cam in e2e_specs:
                t_q0 = time.perf_counter()
                resp = svc.search_text(
                    q_txt,
                    camera_ids=cams,
                    limit=5,
                    use_reranker=True,
                    verification_strategy="fixed4_diverse",
                    bypass_cache=True,
                )
                elapsed_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
                conf = resp.get("confirmed_results", [])
                rev = resp.get("review_mode_candidates", [])
                leaked = [r for r in conf if r.get("camera_id") not in cams]
                ok = (len(conf) >= 1 and len(leaked) == 0) if expect_pos else (len(conf) == 0)
                if expected_cam and expect_pos:
                    ok = ok and all(r.get("camera_id") == expected_cam for r in conf)
                e2e_checks.append(
                    {
                        "query": q_txt,
                        "camera_ids": cams,
                        "expect_confirmed": expect_pos,
                        "confirmed_count": len(conf),
                        "review_count": len(rev),
                        "product_outcome": resp.get("product_outcome"),
                        "top_camera_id": conf[0]["camera_id"] if conf else None,
                        "top_category": conf[0]["category"] if conf else None,
                        "rbac_leak_count": len(leaked),
                        "wall_ms": elapsed_ms,
                        "passed": ok,
                    }
                )
            vlm = hub.verifier()
            assert_adapter_on_cuda(vlm, "qwen3_vl_hnsw_scale")
            qwen_device = str(getattr(vlm, "device", "unknown"))

        all_forced_hnsw_recalled = all(r["forced_hnsw_iterative_targets_found"] == r["buried_target_count"] for r in positive_results)
        all_prod_recalled = all(r["prod_store_union_targets_found"] == r["buried_target_count"] for r in positive_results)
        all_pos_zero_leak = all(r["wrong_camera_leak_count"] == 0 for r in positive_results)
        all_rbac_passed = all(c["passed"] for c in rbac_checks)
        all_e2e_passed = all(c["passed"] for c in e2e_checks)
        legacy_total_found = sum(r["legacy_ef40_targets_found"] for r in positive_results)
        forced_hnsw_total_found = sum(r["forced_hnsw_iterative_targets_found"] for r in positive_results)
        prod_total_found = sum(r["prod_store_union_targets_found"] for r in positive_results)
        total_buried = sum(r["buried_target_count"] for r in positive_results)

        return {
            "schema_version": "perf_hnsw_scale_validation_v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pgvector_version": pgv_ver,
            "total_observations": actual_count,
            "meets_14227_minimum": actual_count >= 14227,
            "insert_and_analyze_s": insert_s,
            "hnsw_index_verified": hnsw_index_verified,
            "hnsw_index_definition": idx_defs.get("ix_fg_observations_cosine_768"),
            "explain_hnsw_index": explain_hnsw_index,
            "explain_default_planner": explain_default_planner,
            "category_distribution": cat_dist,
            "summary": {
                "positive_queries_tested": len(positive_results),
                "total_buried_targets": total_buried,
                "legacy_ef40_targets_recalled": legacy_total_found,
                "legacy_ef40_recall": round(legacy_total_found / total_buried, 4),
                "forced_hnsw_iterative_targets_recalled": forced_hnsw_total_found,
                "forced_hnsw_iterative_recall": round(forced_hnsw_total_found / total_buried, 4),
                "prod_store_union_targets_recalled": prod_total_found,
                "prod_store_union_recall": round(prod_total_found / total_buried, 4),
                "legacy_ef40_p50_ms": round(statistics.median(legacy_latencies_ms), 2),
                "forced_hnsw_iterative_p50_ms": round(statistics.median(hnsw_forced_latencies_ms), 2),
                "prod_store_union_plus_hydrate_p50_ms": round(statistics.median(prod_latencies_ms), 2),
                "prod_store_union_plus_hydrate_p95_ms": round(sorted(prod_latencies_ms)[int(0.95 * (len(prod_latencies_ms) - 1))], 2),
                "all_forced_hnsw_100pct_recalled": all_forced_hnsw_recalled,
                "all_prod_store_100pct_recalled": all_prod_recalled,
                "all_positive_zero_camera_leak": all_pos_zero_leak,
                "all_rbac_checks_passed": all_rbac_passed,
                "e2e_vlm_checks_passed": all_e2e_passed,
                "qwen_verified_device": qwen_device,
                "overall_passed": bool(
                    actual_count >= 14227
                    and hnsw_index_verified
                    and all_forced_hnsw_recalled
                    and all_prod_recalled
                    and all_pos_zero_leak
                    and all_rbac_passed
                    and all_e2e_passed
                ),
            },
            "positive_retrieval_results": positive_results,
            "rbac_checks": rbac_checks,
            "e2e_search_checks": e2e_checks,
            "total_wall_s": round(time.perf_counter() - t_start, 2),
        }
    finally:
        with psycopg.connect(**connection_parameters()) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate pgvector HNSW recall and camera-scoped RBAC at >=14,227 rows.")
    ap.add_argument("--rows", type=int, default=15000, help="Total observation rows (must be >= 14227)")
    ap.add_argument("--no-vlm", action="store_true", help="Skip E2E Qwen3-VL verification step")
    ap.add_argument("--out", type=Path, default=PERF_ROOT / "outputs" / "PerfOpt" / "hnsw_scale_validation.json")
    args = ap.parse_args()

    res = run_validation(total_rows=args.rows, run_e2e_vlm=not args.no_vlm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["summary"], indent=2))
    print(f"SAVED={args.out}")
    return 0 if res["summary"]["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
