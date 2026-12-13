"""Unit and PostgreSQL integration tests for Gate D.2 Application Services & Structural Guards."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import unittest
import uuid

import cv2
import numpy as np
import pytest

from src.eval_lab.interfaces import Detection
from src.fine_grained.api_router import _public_result
from src.fine_grained.d2_indexing_service import GateD2IndexingService
from src.fine_grained.d2_models import GATE_D2_STACK_VERSION, GateD2ModelPool, SIGLIP2_384_VERSION
from src.fine_grained.d2_search_service import GateD2RuntimeEngine, GateD2SearchService
from src.fine_grained.evidence_association import (
    evaluate_dual_view_confirmation,
    is_observation_eligible,
)
from src.fine_grained.gpu_manager import GPUResourceManager
from src.fine_grained.observation_store import IndexedObservation, ObservationStore


# ---- 1. General Structural Defect Guard Tests (Section 3) ----

def test_color_visibility_gate_routes_underexposed_color_query_to_review() -> None:
    low_light_qual = {
        "can_resolve_category": True,
        "can_resolve_color": False,
        "can_resolve_small_marking": True,
        "can_resolve_text": True,
        "limiting_factors": ["low_illumination"],
    }
    ok_col, reason_col = is_observation_eligible(
        low_light_qual,
        sam_score=0.95,
        component_fraction=0.90,
        has_attached_component=False,
        requires_fine_detail=True,
        requires_ocr=False,
        primary_colors=["black", "red"],
        markings=["red circular sticker"],
    )
    assert ok_col is False
    assert reason_col == "insufficient_color_visibility"

    # Same low-light crop remains eligible for a non-color category query!
    ok_cat, _ = is_observation_eligible(
        low_light_qual,
        sam_score=0.95,
        component_fraction=0.90,
        has_attached_component=False,
        requires_fine_detail=False,
        requires_ocr=False,
        primary_colors=[],
        markings=[],
    )
    assert ok_cat is True


def test_boundary_halo_contradiction_guard_rejects_ambiguous_cropped_shape() -> None:
    # Borderline interior score contradicted by boundary halo (e.g., clipped backpack handle) -> REJECTED to Review Mode
    ok_amb, reason_amb = evaluate_dual_view_confirmation(
        vlm_comp_mask=0.7058,
        vlm_soft_mask=0.0474,
        vlm_tight=0.5312,
        can_resolve_category=True,
        component_fraction=0.93,
    )
    assert ok_amb is False
    assert "boundary_halo_contradiction" in reason_amb

    # Strong interior agreement on flat object whose halo only contains desk background -> CONFIRMED
    ok_strong, basis_strong = evaluate_dual_view_confirmation(
        vlm_comp_mask=0.9399,
        vlm_soft_mask=0.0,
        vlm_tight=0.7311,
        can_resolve_category=True,
        component_fraction=0.92,
    )
    assert ok_strong is True
    assert basis_strong == "strong_interior_comp_ge_0.85_and_tight_ge_0.70"

    # Both masked views agree -> CONFIRMED (no tight call needed!)
    ok_agree, basis_agree = evaluate_dual_view_confirmation(
        vlm_comp_mask=0.9999,
        vlm_soft_mask=0.9999,
        vlm_tight=None,
        can_resolve_category=True,
        component_fraction=0.88,
    )
    assert ok_agree is True
    assert basis_agree == "comp_mask_and_soft_above_0.5"

    # Soft-halo clipped protrusion recovery -> CONFIRMED
    ok_protrusion, basis_p = evaluate_dual_view_confirmation(
        vlm_comp_mask=0.0001,
        vlm_soft_mask=0.9999,
        vlm_tight=None,
        can_resolve_category=True,
        component_fraction=0.91,
    )
    assert ok_protrusion is True
    assert basis_p == "soft_halo_protrusion_recovery_ge_0.90"


# ---- 2. Reusable Indexing + Search Application Service Round-Trip (Stub Models) ----

class _StubDetector:
    model_id = "stub-det"

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def detect(self, image_rgb: np.ndarray, prompts=(), conf_threshold=0.18):
        return [
            Detection(bbox_xyxy=(40.0, 40.0, 180.0, 170.0), confidence=0.91, label="notebook", source_model=self.model_id),
        ]


class _StubSegmenter:
    model_id = "stub-sam2"

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def segment_box(self, image_rgb: np.ndarray, bbox_xyxy):
        h, w = image_rgb.shape[:2]
        m = np.zeros((h, w), dtype=bool)
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
        m[y1:y2, x1:x2] = True
        return m, 0.96


class _StubEmbedder:
    model_id = SIGLIP2_384_VERSION
    embedding_dim = 768

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def encode_images(self, images, batch_size=16):
        out = np.zeros((len(images), 768), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def encode_texts(self, texts):
        out = np.zeros((len(texts), 768), dtype=np.float32)
        for i, t in enumerate(texts):
            if "umbrella" in t.lower():
                out[i, 1] = 1.0
            else:
                out[i, 0] = 1.0
        return out


class _StubVerifier:
    model_id = "stub-qwen"

    def __init__(self) -> None:
        self.calls = 0

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def score(self, query: str, images):
        self.calls += len(images)
        if "umbrella" in query.lower():
            return [0.001 for _ in images]
        return [0.97 for _ in images]


class _StubOCR:
    model_id = "stub-ppocrv6"

    def __init__(self) -> None:
        self.calls = 0

    def load(self) -> None:
        pass

    def read_text(self, image_rgb: np.ndarray) -> str:
        self.calls += 1
        return "SEN 403"


def _write_synthetic_mp4(path: Path, n_frames: int = 12, fps: float = 4.0) -> str:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    for _ in range(n_frames):
        frame = np.full((240, 320, 3), 180, dtype=np.uint8)
        # Distinct textured blue notebook with white printed label patch at [40:180, 40:170]
        frame[40:170, 40:180] = (180, 70, 30)  # BGR blue
        frame[75:125, 50:170] = (245, 245, 245)  # white label patch
        cv2.putText(frame, "SEN 403", (55, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
        writer.write(frame)
    writer.release()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_d2_service_idempotent_indexing_rep_ocr_and_separated_search(tmp_path: Path) -> None:
    clip = tmp_path / "sample.mp4"
    sha = _write_synthetic_mp4(clip, n_frames=12, fps=4.0)
    store = ObservationStore(tmp_path / "obs.sqlite3")
    ocr = _StubOCR()
    ver = _StubVerifier()
    pool = GateD2ModelPool(
        gpu_manager=GPUResourceManager(vram_budget_mb=4096.0),
        detector_primary=_StubDetector(),
        detector_specialist=_StubDetector(),
        segmenter=_StubSegmenter(),
        embedder=_StubEmbedder(),
        verifier=ver,
        ocr=ocr,
    )
    engine = GateD2RuntimeEngine(
        store,
        models=pool,
        artifacts_root=tmp_path / "art",
        detector_mode="omdet_only",
        enable_representative_ocr=True,
        enable_raft=False,
    )

    rep1 = engine.index_video(clip, video_id="vid_d2_1", camera_id="CAM-1", sample_every_seconds=1.0, expected_sha256=sha)
    assert rep1["status"] == "complete"
    assert rep1["observations_indexed"] == 3
    assert rep1["tracks_indexed"] == 1
    # Representative-observation OCR ran ONCE for the 3-frame stationary track (not 3x!)
    assert rep1["ocr_invocations"] == 1
    assert store.stats()["observations"] == 3

    # Re-indexing same recording is 100% idempotent (zero duplicate observations + OCR cache hit!)
    rep2 = engine.index_video(clip, video_id="vid_d2_1", camera_id="CAM-1", sample_every_seconds=1.0, expected_sha256=sha)
    assert store.stats()["observations"] == 3
    assert rep2["ocr_invocations"] == 0
    assert rep2["ocr_cache_hits"] >= 1

    # Confirmed positive OCR search + caching check
    res_pos = engine.search_text("Find a notebook labeled SEN 403", camera_ids=["CAM-1"])
    assert res_pos["product_outcome"] == "confirmed_match"
    assert res_pos["confirmed_count"] == 1
    assert res_pos["accepted_results"][0]["video_id"] == "vid_d2_1"
    assert res_pos["vlm_calls"] == 2  # comp_mask + soft_mask (tight skipped!)

    # Second call hits VLM cache (0 live VLM calls); bypass_cache forces live calls
    res_cached = engine.search_text("Find a notebook labeled SEN 403", camera_ids=["CAM-1"])
    assert res_cached["vlm_calls"] == 0 and res_cached["vlm_cache_hits"] == 2
    res_uncached = engine.search_text("Find a notebook labeled SEN 403", camera_ids=["CAM-1"], bypass_cache=True)
    assert res_uncached["vlm_calls"] == 2

    # Absent negative query -> strictly separated from confirmed results!
    res_neg = engine.search_text("Find an umbrella", camera_ids=["CAM-1"])
    assert res_neg["confirmed_count"] == 0
    assert res_neg["product_outcome"] in ("possible_match_review_only", "insufficient_evidence")

    # Empty camera scope -> fail-closed C-01 RBAC
    res_denied = engine.search_text("Find a notebook labeled SEN 403", camera_ids=[])
    assert res_denied["confirmed_count"] == 0
    assert res_denied["product_outcome"] == "insufficient_evidence"

    # Public API sanitization strips any *_path fields
    sanitized = _public_result(res_pos)
    assert "crop_path" not in str(sanitized)
    assert "source_video_path" not in str(sanitized)


def test_broken_sam_composite_parent_cannot_swallow_standalone_objects(tmp_path: Path) -> None:
    """A failed-SAM multi-object composite box (sam < 0.50) must NEVER hide valid standalone objects as child components."""
    clip = tmp_path / "composite_desk.mp4"
    sha = _write_synthetic_mp4(clip, n_frames=8, fps=4.0)
    store = ObservationStore(tmp_path / "comp.sqlite3")

    class _CompositeDetector:
        model_id = "stub-det"
        def load(self) -> None: pass
        def unload(self) -> None: pass
        def detect(self, image_rgb, prompts=(), conf_threshold=0.18):
            return [
                # Valid standalone object
                Detection(bbox_xyxy=(40.0, 40.0, 180.0, 170.0), confidence=0.90, label="notebook", source_model=self.model_id),
                # Huge composite wrapper box covering the whole desk area (must fail SAM!)
                Detection(bbox_xyxy=(20.0, 30.0, 300.0, 210.0), confidence=0.80, label="notebook", source_model=self.model_id),
            ]

    class _LowSamOnCompositeSegmenter:
        model_id = "stub-sam2"
        def load(self) -> None: pass
        def unload(self) -> None: pass
        def segment_box(self, image_rgb, bbox_xyxy):
            h, w = image_rgb.shape[:2]
            m = np.zeros((h, w), dtype=bool)
            x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
            m[y1:y2, x1:x2] = True
            # Huge composite box gets broken SAM score 0.11; real standalone box gets 0.96
            score = 0.11 if (x2 - x1) > 200 else 0.96
            return m, score

    pool = GateD2ModelPool(
        gpu_manager=GPUResourceManager(vram_budget_mb=4096.0),
        detector_primary=_CompositeDetector(),
        detector_specialist=_CompositeDetector(),
        segmenter=_LowSamOnCompositeSegmenter(),
        embedder=_StubEmbedder(),
        verifier=_StubVerifier(),
        ocr=_StubOCR(),
    )
    engine = GateD2RuntimeEngine(
        store, models=pool, artifacts_root=tmp_path / "art",
        detector_mode="omdet_only", enable_representative_ocr=True, enable_raft=False,
    )
    engine.index_video(clip, video_id="vid_comp", camera_id="CAM-1", sample_every_seconds=1.0, expected_sha256=sha)
    rows = store.load_observations(camera_ids=["CAM-1"])
    standalone = [r for r in rows if r["bbox_xyxy"][2] - r["bbox_xyxy"][0] < 200]
    assert len(standalone) >= 1
    assert all(not (r.get("evidence") or {}).get("is_child_component") for r in standalone)
    res = engine.search_text("Find a notebook labeled SEN 403", camera_ids=["CAM-1"])
    assert res["confirmed_count"] == 1


def test_qa02_prewarm_and_runtime_embedder_share_single_gpu_slot_no_eviction(tmp_path: Path) -> None:
    """QA-02 regression: prewarm + embedder() + verifier() must keep 1 canonical SigLIP 2 slot (no double-count eviction)."""
    mgr = GPUResourceManager(vram_budget_mb=5800.0)
    emb = _StubEmbedder()
    ver = _StubVerifier()
    pool = GateD2ModelPool(gpu_manager=mgr, embedder=emb, verifier=ver)
    engine = GateD2RuntimeEngine(ObservationStore(tmp_path / "slot.sqlite3"), models=pool, artifacts_root=tmp_path / "art")

    # Simulate vision_worker_app startup prewarm followed by runtime embedder() & verifier()
    engine._acquire_adapter("embedder", engine.embedder, estimated_vram_mb=700.0)
    pool.embedder()
    pool.verifier()

    loaded_keys = list(mgr._loaded.keys())
    siglip_keys = [k for k in loaded_keys if "siglip2" in k or "embedder" in k]
    assert len(siglip_keys) == 1, f"Expected 1 canonical SigLIP slot, got {loaded_keys}"
    assert any("qwen" in k or "verifier" in k or "stub-qwen" in k for k in loaded_keys)
    st = mgr.status()
    assert st["eviction_count"] == 0, f"Unexpected eviction during prewarm+search co-residence: {st}"
    assert sum(m["estimated_vram_mb"] for m in st["loaded_models"]) <= 5800.0


def test_qa01_spatial_search_excludes_duplicate_fragments_at_top_level(tmp_path: Path) -> None:
    """QA-01 regression: duplicate_fragments stored at top level of evidence_json must never pair spatially with each other."""
    store = ObservationStore(tmp_path / "dup.sqlite3")
    vec = np.zeros(768, dtype=np.float32)
    vec[0] = 1.0
    for idx, (oid, lid, dup_id, cat, box) in enumerate([
        ("obs_a", 1, 2, "backpack", [100.0, 100.0, 220.0, 260.0]),
        ("obs_b", 2, 1, "chair", [98.0, 102.0, 222.0, 264.0]),
    ]):
        store.upsert_observation(IndexedObservation(
            observation_id=oid, camera_id="CAM-1", video_id="v1", source_sha256="a" * 64,
            source_video_path="v1.mp4", frame_idx=0, timestamp_s=0.0, duration_s=4.0, track_id=idx + 1,
            category=cat, detector_confidence=0.9, detector_model="stub", bbox_xyxy=box,
            crop_path="", mask_path="", quality={"can_resolve_category": True}, attributes={},
            ocr_spans=[], spatial_relations=[], semantic_embedding=vec.tolist(), semantic_model=SIGLIP2_384_VERSION,
            appearance_embedding=vec.tolist(), appearance_model=SIGLIP2_384_VERSION,
            evidence={
                "local_obs_id": lid, "is_child_component": False, "sam_score": 0.95, "component_fraction": 0.95,
                "frame_shape": [1280, 720], "interior_components": [], "attached_top_components": [],
                "duplicate_fragments": [{"other_id": dup_id, "iou": 0.95}],
            },
        ))
    pool = GateD2ModelPool(gpu_manager=GPUResourceManager(vram_budget_mb=4096.0), embedder=_StubEmbedder(), verifier=_StubVerifier())
    engine = GateD2RuntimeEngine(store, models=pool, artifacts_root=tmp_path / "art")
    res = engine.search_text("Find a backpack on a chair", camera_ids=["CAM-1"], use_reranker=False)
    assert res["confirmed_count"] == 0


def test_qa04_ppocrv6_fails_closed_when_pinned_assets_missing(tmp_path: Path) -> None:
    """QA-04 regression: OfflinePPOCRv6Adapter must fail closed instead of silently drifting to PP-OCRv4."""
    from src.fine_grained.d2_models import OfflinePPOCRv6Adapter

    adapter = OfflinePPOCRv6Adapter(aux_dir=tmp_path / "missing_aux")
    with pytest.raises(FileNotFoundError):
        adapter.load()


@unittest.skipUnless(
    os.getenv("GROUP8_TEST_POSTGRES") == "1",
    "Set GROUP8_TEST_POSTGRES=1 for isolated PostgreSQL 0013 pgvector(768) tests",
)
class PostgresGateD2MigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        import psycopg
        from psycopg import sql
        from src.fine_grained.pg_store import PostgresObservationStore
        from src.pg_config import connection_parameters, migrate, open_database

        self.schema = "d2_test_" + uuid.uuid4().hex
        with psycopg.connect(**connection_parameters()) as conn:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.addCleanup(self._drop_schema)
        with open_database(schema=self.schema) as conn:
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
        migrate(schema=self.schema)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pg_store = PostgresObservationStore(
            connect=lambda **kw: open_database(schema=self.schema, **kw),
            schema=self.schema,
            artifacts_root=Path(self.tmp.name),
        )

    def _drop_schema(self) -> None:
        import psycopg
        from psycopg import sql
        from src.pg_config import connection_parameters

        with psycopg.connect(**connection_parameters()) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))

    def test_pgvector_768_siglip_persistence_evidence_and_scoped_ann(self) -> None:
        vec768 = np.zeros(768, dtype=np.float32)
        vec768[0] = 1.0
        obs = IndexedObservation(
            observation_id="d2_pg_obs_1",
            camera_id="CAM-D2-A",
            video_id="vid_d2_pg",
            source_sha256="c" * 64,
            source_video_path="clip.mp4",
            frame_idx=0,
            timestamp_s=0.0,
            duration_s=12.0,
            track_id=1,
            category="laptop",
            detector_confidence=0.92,
            detector_model="omdet-turbo-swin-tiny",
            bbox_xyxy=[10.0, 20.0, 200.0, 180.0],
            crop_path="obs_0_comp.png",
            mask_path="obs_0_soft.png",
            quality={"can_resolve_category": True, "can_resolve_color": True},
            attributes={"primary_color": "black"},
            ocr_spans=[{"text": "NASA", "confidence": 0.9}],
            spatial_relations=[],
            semantic_embedding=vec768.tolist(),
            semantic_model=SIGLIP2_384_VERSION,
            appearance_embedding=vec768.tolist(),
            appearance_model=f"{SIGLIP2_384_VERSION}:tight",
            evidence={"d2_schema_version": "2.0", "stack_version": GATE_D2_STACK_VERSION, "sam_score": 0.96},
        )
        self.pg_store.upsert_observation(obs)
        self.pg_store.upsert_frame_embedding(
            frame_id="d2_pg_fr_1",
            camera_id="CAM-D2-A",
            video_id="vid_d2_pg",
            source_sha256="c" * 64,
            source_video_path="clip.mp4",
            frame_idx=0,
            timestamp_s=0.0,
            duration_s=12.0,
            frame_path="frame_0.png",
            tile_id="full",
            tile_bbox_xyxy=[0.0, 0.0, 1280.0, 720.0],
            semantic_model=SIGLIP2_384_VERSION,
            semantic_vec=vec768,
        )
        d2s = self.pg_store.d2_stats()
        self.assertEqual(d2s["observations_embedding_768"], 1)
        self.assertEqual(d2s["frames_embedding_768"], 1)
        loaded = self.pg_store.load_observations(camera_ids=["CAM-D2-A"])
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["evidence"]["d2_schema_version"], "2.0")
        self.assertEqual(loaded[0]["semantic_model"], SIGLIP2_384_VERSION)

        # Scoped pgvector HNSW 768-dim search + fail-closed empty scope!
        ann_hits = self.pg_store.search_observations_vector_768(vec768, camera_ids=["CAM-D2-A"], limit=5)
        self.assertEqual(len(ann_hits), 1)
        self.assertAlmostEqual(ann_hits[0]["cosine_similarity"], 1.0, places=4)
        self.assertEqual(self.pg_store.search_observations_vector_768(vec768, camera_ids=[], limit=5), [])
        self.assertEqual(self.pg_store.search_observations_vector_768(vec768, camera_ids=["CAM-OTHER"], limit=5), [])
