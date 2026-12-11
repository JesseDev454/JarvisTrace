"""Comprehensive unit and API integration tests for JARVIS Trace fine-grained retrieval (R8/R11/R13)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from src.eval_lab.adapters.attributes_ocr import OpenCVAttributeAdapter
from src.eval_lab.metrics import bbox_iou, character_error_rate, compute_detection_metrics, compute_retrieval_metrics, RetrievalQueryEval
from src.eval_lab.quality import assess_observation_quality, enhance_for_ocr_forensic
from src.fine_grained.gpu_manager import GPUResourceManager
from src.fine_grained.hybrid_engine import HybridCCTVRetrievalEngine
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.query_parser import parse_query
from src.fine_grained.spatial_temporal import (
    analyze_track_history,
    evaluate_carrying_co_motion,
    evaluate_spatial_relation,
)
from src.fine_grained.vision_worker_app import create_vision_worker_app
from src.stage12 import PlaybackCatalog, create_app
from src.stage12_worker import process_next
from tools.camera_compatibility_probe import redact_rtsp_url


class _StubStore:
    def __init__(self) -> None:
        self.sessions = {
            "admin_hash": {"id": "u-admin", "display_name": "Admin", "role": "administrator", "cameras": ["CAM-1", "CAM-2"]},
            "inv_hash": {"id": "u-inv", "display_name": "Investigator", "role": "investigator", "cameras": ["CAM-1"]},
            "zero_cam_hash": {"id": "u-zero", "display_name": "ZeroCam", "role": "investigator", "cameras": []},
        }

    def user_count(self): return 2
    def session_user(self, token_hash):
        for k, u in self.sessions.items():
            if token_hash == k:
                return dict(u)
        return None
    def allowed_cameras(self, user): return list(user.get("cameras", []))
    def list_recordings(self, _cameras): return []
    def list_cameras(self, _cameras): return []


class _StubEngine:
    def search_text(self, query, *, camera_ids=None, video_ids=None, start_seconds=None, end_seconds=None, limit=10, use_reranker=True, enable_deep_fallback=False):
        parsed = parse_query(query)
        if "umbrella" in query.lower():
            return {
                "query": query,
                "parsed_query": parsed.to_dict(),
                "overall_outcome": "no_reliable_match",
                "accepted_count": 0,
                "accepted_results": [],
                "all_candidates": [],
                "latency_ms": 12.5,
                "disclaimer": "Uncalibrated ranking signal.",
            }
        cam = (camera_ids[0] if camera_ids else "CAM-1")
        item = {
            "video_id": "vid_001",
            "camera_id": cam,
            "source_sha256": "a" * 64,
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "best_timestamp_s": 2.0,
            "composite_score": 0.88,
            "match_outcome": "strong_match",
            "accepted": True,
            "category": parsed.target_category or "laptop",
            "bbox_xyxy": [100.0, 120.0, 320.0, 290.0],
            "evidence_hits": ["primary_color=black", "marking=red circular sticker"],
            "contradictions": [],
            "quality": {"quality_tier": "high"},
        }
        return {
            "query": query,
            "parsed_query": parsed.to_dict(),
            "overall_outcome": "strong_match",
            "accepted_count": 1,
            "accepted_results": [item],
            "all_candidates": [item],
            "latency_ms": 18.2,
            "disclaimer": "Uncalibrated ranking signal.",
        }

    def search_reference_image(self, rgb, *, camera_ids=None, video_ids=None, limit=10):
        cam = (camera_ids[0] if camera_ids else "CAM-1")
        item = {
            "video_id": "vid_001",
            "camera_id": cam,
            "source_sha256": "a" * 64,
            "timestamp_s": 2.0,
            "composite_score": 0.84,
            "match_outcome": "strong_match",
            "accepted": True,
            "category": "laptop",
            "bbox_xyxy": [100.0, 120.0, 320.0, 290.0],
            "quality": {"quality_tier": "high"},
        }
        return {
            "overall_outcome": "strong_match",
            "accepted_count": 1,
            "accepted_results": [item],
            "all_candidates": [item],
            "latency_ms": 24.0,
            "disclaimer": "Visual similarity hypothesis only.",
        }


class FineGrainedCoreTests(unittest.TestCase):
    def test_query_parser_handles_all_capabilities(self) -> None:
        q1 = parse_query("Find a black laptop with a red circular sticker")
        self.assertEqual(q1.target_category, "laptop")
        self.assertIn("black", q1.primary_colors)
        self.assertTrue(any(p["color"] == "red" and p["part"] == "sticker" for p in q1.part_attributes))
        self.assertEqual(q1.complexity, "distinctive_feature")

        q2 = parse_query("Find a notebook labeled SEN 403")
        self.assertEqual(q2.target_category, "notebook")
        self.assertTrue(any("SEN 403" in t for t in q2.ocr_terms))
        self.assertTrue(q2.requires_ocr)

        q3 = parse_query("Find a textbook titled Introduction to Algorithms")
        self.assertEqual(q3.target_category, "textbook")
        self.assertTrue(any("Introduction to Algorithms" in t for t in q3.ocr_terms))

        q4 = parse_query("Find a bottle beside a laptop")
        self.assertIsNotNone(q4.spatial_relation)
        self.assertEqual(q4.spatial_relation["relation"], "beside")
        self.assertEqual(q4.spatial_relation["anchor"], "laptop")

        q5 = parse_query("Find when a backpack was placed on a chair")
        self.assertEqual(q5.temporal_intent, "placed")
        self.assertEqual(q5.spatial_relation["relation"], "on")
        self.assertEqual(q5.spatial_relation["anchor"], "chair")

        q6 = parse_query("A person in an orange shirt carrying a shoulder bag")
        self.assertEqual(q6.target_category, "handbag")
        self.assertEqual(q6.primary_colors, [])
        self.assertEqual(q6.action_intent, "carrying")

    def test_motion_needs_same_two_tracks_and_aligned_samples(self):
        from src.fine_grained.spatial_temporal import paired_motion_samples
        def pair(i, px, video="A"):
            return [dict(video_id=video,frame_idx=i,timestamp_s=i,category=cat,track_id=j,
                         observation_id=str(i)+cat,bbox_xyxy=box)
                    for j,(cat,box) in enumerate([("person",[px,0,px+120,180]),
                                                ("bag",[50+i*30,30,70+i*30,55])])]
        self.assertEqual(paired_motion_samples(pair(0,0)+pair(1,30)), {"0bag","1bag"})
        for rows in (pair(1,0),pair(1,-30),pair(1,30,"B"),pair(4,120),pair(1,30)*2):
            self.assertEqual(paired_motion_samples(pair(0,0)+rows),set())

    def test_carrying_co_motion_contradicts_stationary_and_confirms_moving(self) -> None:
        person_box = [100.0, 100.0, 260.0, 420.0]
        obj_box = [220.0, 310.0, 290.0, 400.0]
        # 1. Stationary object on floor for 28s beside seated person -> contradicted
        stat_hist = {"observation_count": 14, "first_seen_s": 0.0, "last_seen_s": 28.0, "net_displacement_px": 1.0, "status": "stationary"}
        st, sc, hits, contras = evaluate_carrying_co_motion(obj_box, stat_hist, [person_box])
        self.assertEqual(st, "contradicted_stationary")
        self.assertEqual(sc, 0.0)
        self.assertTrue(any("stationary_object_contradicts_carrying" in c for c in contras))

        # 2. Moving object co-located with person -> verified
        mov_hist = {"observation_count": 10, "first_seen_s": 0.0, "last_seen_s": 20.0, "net_displacement_px": 240.0, "status": "moved"}
        self.assertNotEqual(evaluate_carrying_co_motion(obj_box,mov_hist,[person_box])[0], "co_motion_verified")
        st2, sc2, hits2, contras2 = evaluate_carrying_co_motion(obj_box, mov_hist, [person_box],paired_motion=True)
        self.assertEqual(st2, "co_motion_verified")
        self.assertEqual(sc2, 1.0)
        self.assertEqual(contras2, [])
        self.assertTrue(any("co_motion_verified" in h for h in hits2))

        # 3. Single brief observation (walk-through) -> neutral, does not falsely reject
        brief_hist = {"observation_count": 1, "first_seen_s": 10.0, "last_seen_s": 10.0, "net_displacement_px": 0.0, "status": "appeared_mid_clip"}
        st3, sc3, _, contras3 = evaluate_carrying_co_motion(obj_box, brief_hist, [person_box])
        self.assertEqual(st3, "unobservable_brief_track")
        self.assertEqual(contras3, [])

    def test_spatial_geometry_grounding(self) -> None:
        ok_beside, sc_b, _ = evaluate_spatial_relation([395, 345, 463, 520], [110, 340, 380, 525], "beside")
        self.assertTrue(ok_beside)
        self.assertGreater(sc_b, 0.5)

        ok_far, _, _ = evaluate_spatial_relation([1140, 345, 1208, 520], [110, 340, 380, 525], "beside")
        self.assertFalse(ok_far)

        ok_on, sc_on, _ = evaluate_spatial_relation([955, 295, 1130, 500], [920, 260, 1170, 650], "on")
        self.assertTrue(ok_on)
        self.assertGreater(sc_on, 0.7)

    def test_temporal_history_detects_movement_and_flags_gaps(self) -> None:
        obs = [
            {"track_id": 3, "category": "bottle", "timestamp_s": 0.0, "bbox_xyxy": [395, 345, 463, 520], "spatial_relations": []},
            {"track_id": 3, "category": "bottle", "timestamp_s": 4.0, "bbox_xyxy": [400, 345, 468, 520], "spatial_relations": []},
            {"track_id": 3, "category": "bottle", "timestamp_s": 5.5, "bbox_xyxy": [770, 315, 838, 490], "spatial_relations": []},
            {"track_id": 3, "category": "bottle", "timestamp_s": 7.0, "bbox_xyxy": [1140, 345, 1208, 520], "spatial_relations": []},
            {"track_id": 3, "category": "bottle", "timestamp_s": 12.0, "bbox_xyxy": [1140, 345, 1208, 520], "spatial_relations": []},
        ]
        hist = analyze_track_history(obs, video_duration_s=12.0, video_id="v1", camera_id="c1", sample_interval_s=1.0)
        self.assertEqual(hist["status"], "moved")
        self.assertTrue(any(e["event_type"] == "moved" for e in hist["events"]))
        self.assertTrue(len(hist["gap_warnings"]) >= 1)

    def test_quality_gating_and_forensic_enhancement(self) -> None:
        tiny_dark = np.full((18, 18, 3), 12, dtype=np.uint8)
        q_bad = assess_observation_quality(tiny_dark)
        self.assertEqual(q_bad.quality_tier, "insufficient_detail")
        self.assertFalse(q_bad.can_resolve_text)

        crisp = np.zeros((160, 220, 3), dtype=np.uint8)
        crisp[:, ::4] = 220
        q_good = assess_observation_quality(crisp)
        self.assertTrue(q_good.can_resolve_text)
        enh = enhance_for_ocr_forensic(crisp)
        self.assertEqual(enh.shape, crisp.shape)

    def test_reserve_not_bypassed_when_no_victim(self):
        mgr = GPUResourceManager(headroom_mb=768)
        mgr.free_device_mb = lambda: 1024
        mgr.current_allocated_mb = lambda: 0
        self.assertFalse(mgr.ensure_headroom(257))
        self.assertTrue(mgr.ensure_headroom(256))

    def test_interactive_waiter_precedes_next_index(self):
        import threading
        from src.fine_grained import worker_integration as wi
        order = []
        def enter(high):
            with wi.GPUPrioritySlot(high_priority=high):
                order.append(high)
        with wi.GPUPrioritySlot():
            threads = [threading.Thread(target=enter,args=(v,)) for v in (False,True)]
            for t in threads:
                t.start()
            with wi._INTERACTIVE_COND:
                self.assertTrue(wi._INTERACTIVE_COND.wait_for(lambda:wi._INTERACTIVE_WAITERS == 1,2))
            self.assertEqual(order,[])
        for t in threads:
            t.join(2)
        self.assertEqual(order,[True,False])

    def test_gpu_resource_manager_eviction_and_oom_fallback(self) -> None:
        mgr = GPUResourceManager(vram_budget_mb=1000.0, allow_cpu_fallback=True)
        # Simulate board capacity independently of active desktop workloads.
        mgr.free_device_mb = lambda: 2000
        mgr.current_allocated_mb = lambda: 0
        mgr.acquire("m1", lambda d: {"id": 1}, estimated_vram_mb=600.0, prefer_device="cuda:0")
        mgr.acquire("m2", lambda d: {"id": 2}, estimated_vram_mb=600.0, prefer_device="cuda:0")
        self.assertGreaterEqual(mgr.status()["eviction_count"], 1)

        def _oom(dev):
            if dev.startswith("cuda"):
                raise RuntimeError("CUDA out of memory")
            return {"fallback": dev}

        res = mgr.acquire("m3", _oom, estimated_vram_mb=500.0, prefer_device="cuda:0")
        self.assertEqual(res["fallback"], "cpu")

    def test_metrics_and_rtsp_redaction(self) -> None:
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(character_error_rate("SEN 403", "SEN 403"), 0.0)
        self.assertGreater(character_error_rate("CSC 999", "SEN 403"), 0.5)
        m = compute_retrieval_metrics([
            RetrievalQueryEval("q1", "backpack", True, [1], 5, 2, 1, {"cat": "bag"}),
            RetrievalQueryEval("q2", "umbrella", False, [], 5, 0, 0, {"cat": "neg"}),
        ])
        self.assertEqual(m["recall_at_1"], 1.0)
        self.assertEqual(m["negative_query_far"], 0.0)
        red = redact_rtsp_url("rtsp://admin:TopSecret123@10.0.0.12:554/stream1")
        self.assertNotIn("TopSecret123", red)
        self.assertNotIn("admin", red)


class FineGrainedApiSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        from src import stage12
        self._orig_hash = stage12.session_token_hash
        stage12.session_token_hash = lambda raw: raw
        self.app = create_app(
            catalog=PlaybackCatalog([], [self.tmp_path]),
            store=_StubStore(),
            roots=[self.tmp_path],
            storage_root=self.tmp_path,
            fine_grained_engine_factory=lambda: _StubEngine(),
            fine_grained_db_path=self.tmp_path / "fg.sqlite3",
            audit_log_path=self.tmp_path / "audit.jsonl",
        )
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8770", client=("127.0.0.1", 50000))

    def tearDown(self) -> None:
        from src import stage12
        stage12.session_token_hash = self._orig_hash
        self.tmp.cleanup()

    def test_health_endpoint_auth_scoping(self) -> None:
        # Unauthenticated gets minimal liveness only (no hardware/disk/index disclosure)
        r_anon = self.client.get("/api/system/health")
        self.assertEqual(r_anon.status_code, 200)
        anon_body = r_anon.json()
        self.assertEqual(anon_body["status"], "ok")
        self.assertNotIn("gpu_manager", anon_body)
        self.assertNotIn("disk_free_gb", anon_body)

        # Authenticated administrator receives full operational telemetry
        self.client.cookies.set("jarvistrace_session", "admin_hash")
        r_adm = self.client.get("/api/system/health")
        self.assertEqual(r_adm.status_code, 200)
        adm_body = r_adm.json()
        self.assertIn("gpu_manager", adm_body)
        self.assertIn("disk_free_gb", adm_body)

    def test_observation_store_empty_camera_scope_blocks_all_rows(self) -> None:
        from src.fine_grained.observation_store import IndexedObservation
        store = ObservationStore(self.tmp_path / "rbac_test.sqlite3")
        store.upsert_observation(IndexedObservation(
            observation_id="obs_1", camera_id="CAM-1", video_id="vid_1", source_sha256="a" * 64,
            source_video_path="v.mp4", frame_idx=0, timestamp_s=5.0, duration_s=10.0, track_id=1,
            category="laptop", detector_confidence=0.9, detector_model="test", bbox_xyxy=[0, 0, 50, 50],
            crop_path="c.jpg", quality={}, attributes={},
        ))
        store.upsert_frame_embedding(
            frame_id="fr_1", camera_id="CAM-1", video_id="vid_1", source_sha256="a" * 64,
            source_video_path="v.mp4", frame_idx=0, timestamp_s=5.0, duration_s=10.0,
            frame_path="f.jpg", tile_id="full", tile_bbox_xyxy=[0, 0, 100, 100],
            semantic_model="test", semantic_vec=np.ones((4,), dtype=np.float32),
        )
        # Empty list MUST return zero rows (never bypass RBAC!)
        self.assertEqual(store.load_observations(camera_ids=[]), [])
        self.assertEqual(store.load_frames(camera_ids=[]), [])
        self.assertEqual(store.load_observations(video_ids=[]), [])
        # Authorized camera + time window returns expected row; out-of-window returns []
        self.assertEqual(len(store.load_observations(camera_ids=["CAM-1"], start_seconds=2.0, end_seconds=8.0)), 1)
        self.assertEqual(store.load_observations(camera_ids=["CAM-1"], start_seconds=6.0, end_seconds=9.0), [])

    def test_zero_camera_investigator_denied_and_reference_denial_audited(self) -> None:
        # Investigator with zero assigned cameras MUST be blocked (C-01 regression)
        self.client.cookies.set("jarvistrace_session", "zero_cam_hash")
        r_zero = self.client.post("/api/search/fine-grained", json={"query": "Find a laptop"})
        self.assertEqual(r_zero.status_code, 403)

        # Reference-image unauthorized camera request MUST be denied AND audit-logged (M-03 regression)
        self.client.cookies.set("jarvistrace_session", "inv_hash")
        buf = BytesIO()
        Image.new("RGB", (64, 64), (20, 20, 20)).save(buf, format="PNG")
        r_ref_deny = self.client.post(
            "/api/search/reference-image",
            files={"image": ("ref.png", buf.getvalue(), "image/png")},
            data={"camera_id": "CAM-2"},
        )
        self.assertEqual(r_ref_deny.status_code, 403)
        self.client.cookies.set("jarvistrace_session", "admin_hash")
        entries = self.client.get("/api/fine-grained/audit-logs").json()["entries"]
        self.assertTrue(any(e["action"] == "reference_image_search" and e["outcome"] == "denied_camera_scope" and e["camera_scope"] == [] for e in entries))

    def test_fine_grained_search_rbac_and_audit(self) -> None:
        # Unauthenticated blocked
        r_unauth = self.client.post("/api/search/fine-grained", json={"query": "black laptop"})
        self.assertEqual(r_unauth.status_code, 401)

        # Investigator authorized on CAM-1 succeeds
        self.client.cookies.set("jarvistrace_session", "inv_hash")
        r_ok = self.client.post("/api/search/fine-grained", json={"query": "black laptop with red circular sticker", "camera_id": "CAM-1"})
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["overall_outcome"], "strong_match")

        # Negative query abstains cleanly
        r_neg = self.client.post("/api/search/fine-grained", json={"query": "Find an umbrella", "camera_id": "CAM-1"})
        self.assertEqual(r_neg.status_code, 200)
        self.assertEqual(r_neg.json()["overall_outcome"], "no_reliable_match")
        self.assertEqual(r_neg.json()["accepted_count"], 0)

        # Investigator requesting unauthorized CAM-2 is denied (403)
        r_forbid = self.client.post("/api/search/fine-grained", json={"query": "laptop", "camera_id": "CAM-2"})
        self.assertEqual(r_forbid.status_code, 403)

        # Investigator cannot read audit logs (403)
        r_audit_inv = self.client.get("/api/fine-grained/audit-logs")
        self.assertEqual(r_audit_inv.status_code, 403)

        # Administrator can read audit logs and sees recorded search + denied attempt
        self.client.cookies.set("jarvistrace_session", "admin_hash")
        r_audit_adm = self.client.get("/api/fine-grained/audit-logs")
        self.assertEqual(r_audit_adm.status_code, 200)
        actions = [e["outcome"] for e in r_audit_adm.json()["entries"]]
        self.assertIn("denied_camera_scope", actions)
        self.assertIn("strong_match", actions)

    def test_reference_image_upload_validation_and_search(self) -> None:
        self.client.cookies.set("jarvistrace_session", "inv_hash")
        # Invalid non-image bytes rejected 422
        r_bad = self.client.post("/api/search/reference-image", files={"image": ("bad.png", b"not-an-image", "image/png")})
        self.assertEqual(r_bad.status_code, 422)

        # Valid PNG image succeeds
        buf = BytesIO()
        Image.new("RGB", (128, 128), (30, 32, 36)).save(buf, format="PNG")
        r_ok = self.client.post(
            "/api/search/reference-image",
            files={"image": ("ref.png", buf.getvalue(), "image/png")},
            data={"camera_id": "CAM-1"},
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["overall_outcome"], "strong_match")

    def test_vision_worker_internal_rpc_auth_and_endpoints(self) -> None:
        fg_store = ObservationStore(self.tmp_path / "vw.sqlite3")
        vw_app = create_vision_worker_app(store=fg_store, engine=_StubEngine(), internal_token="tok-secret-123")
        vw_client = TestClient(vw_app, base_url="http://127.0.0.1:8780", client=("127.0.0.1", 50001))

        # Missing or wrong bearer token rejected 401
        self.assertEqual(vw_client.get("/internal/health").status_code, 401)
        self.assertEqual(vw_client.get("/internal/health", headers={"Authorization": "Bearer wrong"}).status_code, 401)

        hdrs = {"Authorization": "Bearer tok-secret-123"}
        self.assertEqual(vw_client.post("/internal/index/recording", headers=hdrs, json={}).status_code, 404)
        closed = create_vision_worker_app(store=fg_store, engine=_StubEngine(), internal_token="")
        self.assertEqual(TestClient(closed).get("/internal/health").status_code, 503)
        r_h = vw_client.get("/internal/health", headers=hdrs)
        self.assertEqual(r_h.status_code, 200)
        self.assertEqual(r_h.json()["service"], "vision-worker")

        for body in ({"query":"bag"}, {"query":"bag","camera_ids":[]}, {"query":"bag","camera_ids":None}):
            self.assertEqual(vw_client.post("/internal/search/fine-grained", headers=hdrs,json=body).status_code,422)
        r_s = vw_client.post(
            "/internal/search/fine-grained",
            headers=hdrs,
            json={"query": "black laptop", "camera_ids": ["CAM-1"], "limit": 5},
        )
        self.assertEqual(r_s.status_code, 200)
        self.assertEqual(r_s.json()["overall_outcome"], "strong_match")

    def test_stage12_worker_fine_grained_hook_and_recording_isolation(self) -> None:
        class _FakeJobStore:
            def __init__(self) -> None:
                self.finished = []
                self.claimed = False

            def claim_job(self, worker_id, finalized_only=False):
                if self.claimed:
                    return None
                self.claimed = True
                return {"job_id": "j1", "video_id": "vid_rec_1", "source_sha256": "a" * 64}

            def heartbeat_job(self, job_id, worker_id):
                return True

            def finish_job(self, job_id, status, **kwargs):
                self.finished.append((job_id, status, kwargs))
                return True

        # 1. Fine-grained hook executes automatically on new recording
        called = []
        s1 = _FakeJobStore()
        res1 = process_next(
            s1,
            indexer=lambda vid, **kw: {"status": "complete", "sampling_complete": True, "video": {"frame_count": 24, "fps": 24}},
            fine_grained=True,
            fg_indexer=lambda vid, **kw: called.append(vid) or {"observations_indexed": 5},
        )
        self.assertEqual(res1["status"], "ready")
        self.assertEqual(res1["fine_grained_status"], "ready")
        self.assertEqual(called, ["vid_rec_1"])

        # 2. Fine-grained AI failure MUST NOT fail recording publication
        s2 = _FakeJobStore()
        res2 = process_next(
            s2,
            indexer=lambda vid, **kw: {"status": "complete", "sampling_complete": True, "video": {"frame_count": 24, "fps": 24}},
            fine_grained=True,
            fg_indexer=lambda vid, **kw: (_ for _ in ()).throw(RuntimeError("Simulated CUDA OOM")),
        )
        self.assertEqual(res2["status"], "ready")
        self.assertEqual(res2["fine_grained_status"], "degraded_error")


@unittest.skipUnless(
    __import__("os").getenv("GROUP8_TEST_POSTGRES") == "1",
    "Set GROUP8_TEST_POSTGRES=1 for isolated PostgreSQL 0011 runtime tests",
)
class PostgresFineGrainedPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        import uuid
        import psycopg
        from psycopg import sql
        from src.pg_config import connection_parameters, migrate, open_database
        from src.fine_grained.pg_store import PostgresObservationStore

        self.schema = "fg_test_" + uuid.uuid4().hex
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

    def test_postgres_observations_rbac_audit_and_durable_jobs(self) -> None:
        from src.fine_grained.observation_store import IndexedObservation

        vec = np.linspace(0.01, 0.512, 512, dtype=np.float32)
        obs = IndexedObservation(
            observation_id="pg_obs_1", camera_id="CAM-PG-1", video_id="vid_pg_1", source_sha256="b" * 64,
            source_video_path="clip.mp4", frame_idx=12, timestamp_s=2.0, duration_s=12.0, track_id=3,
            category="backpack", detector_confidence=0.87, detector_model="yolo11s-960",
            bbox_xyxy=[10.0, 20.0, 120.0, 180.0], crop_path="crop.jpg",
            quality={"quality_tier": "high"}, attributes={"primary_color": "black"},
            ocr_spans=[{"text": "SEN 403", "confidence": 0.96}],
            spatial_relations=[{"relation": "on", "anchor_category": "chair", "score": 0.85}],
            semantic_embedding=vec.tolist(), semantic_model="openclip-b32",
        )
        # Idempotent upsert twice -> still 1 observation
        self.pg_store.upsert_observation(obs)
        self.pg_store.upsert_observation(obs)
        self.pg_store.upsert_frame_embedding(
            frame_id="pg_fr_1", camera_id="CAM-PG-1", video_id="vid_pg_1", source_sha256="b" * 64,
            source_video_path="clip.mp4", frame_idx=12, timestamp_s=2.0, duration_s=12.0,
            frame_path="frame.jpg", tile_id="full", tile_bbox_xyxy=[0, 0, 1280, 720],
            semantic_model="openclip-b32", semantic_vec=vec,
        )
        self.pg_store.upsert_track_history({
            "video_id": "vid_pg_1", "camera_id": "CAM-PG-1", "track_id": 3, "category": "backpack",
            "observation_count": 5, "first_seen_s": 0.0, "last_seen_s": 10.0,
            "net_displacement_px": 120.0, "status": "moved",
            "events": [{"event_type": "moved", "start_seconds": 2.0, "end_seconds": 6.0, "displacement_px": 120.0, "confidence": 0.9, "uncertainty_note": "observed"}],
            "gap_warnings": [],
        })
        self.assertEqual(self.pg_store.stats(), {"observations": 1, "frame_tiles": 1, "tracks": 1, "videos": 1})

        # Fail-closed C-01 RBAC check in PostgreSQL!
        self.assertEqual(self.pg_store.load_observations(camera_ids=[]), [])
        self.assertEqual(self.pg_store.load_frames(camera_ids=[]), [])
        loaded = self.pg_store.load_observations(camera_ids=["CAM-PG-1"], start_seconds=1.0, end_seconds=5.0)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["ocr_flat_text"], "SEN 403")
        self.assertTrue(np.allclose(loaded[0]["semantic_vec"], vec, atol=1e-5))

        # Audit log persistence in fg_security_audit_logs
        self.pg_store.record_audit_log(
            actor_user_id="u-inv", actor_role="investigator", action="fine_grained_search",
            outcome="denied_camera_scope", camera_scope=[], detail={"requested_camera": "CAM-PG-2"},
        )
        logs = self.pg_store.tail_audit_logs(limit=5)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["camera_scope"], [])
        self.assertEqual(logs[0]["outcome"], "denied_camera_scope")

        # Durable retry-safe job queue in fg_inference_jobs
        j = self.pg_store.enqueue_fg_job(
            job_type="index_recording", video_id="vid_pg_1", camera_id="CAM-PG-1",
            source_sha256="b" * 64, payload={"source_video_path": "clip.mp4"}, max_attempts=2,
        )
        c1 = self.pg_store.claim_fg_job("w1")
        self.assertEqual(c1["job_id"], j["job_id"])
        self.assertEqual(c1["attempt_count"], 1)
        # Transient failure schedules automatic retry
        self.assertTrue(self.pg_store.finish_fg_job(j["job_id"], "w1", status="failed", error_message="transient"))
        c2 = self.pg_store.claim_fg_job("w2")
        self.assertEqual(c2["attempt_count"], 2)
        self.assertTrue(self.pg_store.finish_fg_job(j["job_id"], "w2", status="ready", result={"observations": 1}))
        self.assertIsNone(self.pg_store.claim_fg_job("w3"))


    def test_expired_claim_duplicate_and_restart(self):
        store = self.pg_store
        args = dict(job_type="index_recording", video_id="clip", camera_id="cam",
                    source_sha256="f"*64, max_attempts=2)
        first = store.enqueue_fg_job(**args)
        self.assertEqual(first, store.enqueue_fg_job(**args))
        for owner in ("first", "restart"):
            claim = store.claim_fg_job(owner)
            self.assertEqual(claim["job_id"], first["job_id"])
            self.assertIsNone(store.claim_fg_job("concurrent"))
            with store._connect() as db:
                db.execute("UPDATE fg_inference_jobs SET lease_expires_at=now()-interval '1 second'")
            self.assertFalse(store.finish_fg_job(first["job_id"],owner,status="ready"))
        self.assertIsNone(store.claim_fg_job("final"))
        self.assertEqual(store.enqueue_fg_job(**args)["status"], "failed")

    def test_publication_rolls_back_on_lease_loss(self):
        from src.fine_grained.worker_integration import publish_claim
        from unittest.mock import patch
        import os
        store = self.pg_store
        path = Path(self.tmp.name)/"clip.mp4"
        path.write_bytes(b"test")
        with store._connect() as db:
            db.execute("INSERT INTO video_recordings(video_id,local_video_path,camera_id,fps,duration_seconds) VALUES ('clip',%s,'cam',24,1)", (str(path),))
            db.execute("INSERT INTO app_recordings(video_id,filename,source_type,source_sha256,status,coverage_end_seconds) VALUES ('clip','clip.mp4','upload',%s,'queued',0)", ("e"*64,))
        store.enqueue_fg_job(job_type="index_recording", video_id="clip", camera_id="cam",source_sha256="e"*64)
        job=store.claim_fg_job("owner")
        class Fault:
            def index_video(self, *args, **kwargs):
                self.store.upsert_frame_embedding(frame_id="frame", camera_id="cam",video_id="clip",
                    source_sha256="e"*64, source_video_path=str(path),frame_idx=0,timestamp_s=0,duration_s=1,
                    frame_path="frame.jpg",tile_id="full",tile_bbox_xyxy=[0,0,10,10],
                    semantic_model="test",semantic_vec=np.ones(512))
                return {"frames_sampled":1}
        with patch.dict(os.environ,JARVISTRACE_STORAGE_ROOT=self.tmp.name):
            with self.assertRaisesRegex(RuntimeError,"expired lease"):
                publish_claim(store,Fault(),job,"wrong")
            self.assertEqual(store.stats()["frame_tiles"],0)
            publish_claim(store,Fault(),job,"owner")
            self.assertEqual(store.stats()["frame_tiles"],1)


if __name__ == "__main__":
    unittest.main()
