"""Stage 10 validation plus opt-in PostgreSQL tests in disposable schemas."""
from contextlib import closing
import os
import unittest
import uuid

import numpy as np
import psycopg
from psycopg import sql

from src.pg_config import connection_parameters, open_database, migrate
from src.visual_index import VisualIndex, normalize_visual_vector, encoder_identity


class VectorValidationTests(unittest.TestCase):
    def test_compatible_dimension_and_finite_normalization(self):
        vector = np.zeros(512); vector[0] = 3
        self.assertEqual(normalize_visual_vector(vector)[0], 1)
        for bad in [np.zeros(512), np.ones(384), np.full(512, np.nan), np.full(512, np.inf)]:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                normalize_visual_vector(bad)

    def test_encoder_identity_includes_preprocessing_and_model(self):
        a = encoder_identity('clip-A', 'resize224', '3.3', 512)
        self.assertEqual(a, encoder_identity('clip-A', 'resize224', '3.3', 512))
        self.assertNotEqual(a, encoder_identity('clip-B', 'resize224', '3.3', 512))
        self.assertNotEqual(a, encoder_identity('clip-A', 'resize336', '3.3', 512))


@unittest.skipUnless(os.getenv('GROUP8_TEST_POSTGRES') == '1', 'Set GROUP8_TEST_POSTGRES=1 for isolated-schema integration tests')
class PostgresVisualIndexTests(unittest.TestCase):
    def setUp(self):
        self.schema = 'stage10_test_' + uuid.uuid4().hex
        with psycopg.connect(**connection_parameters()) as c:
            c.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(self.schema)))
        self.addCleanup(self.drop_schema)
        with open_database(schema=self.schema) as c:
            c.execute('''CREATE TABLE video_recordings (
                video_id TEXT PRIMARY KEY,local_video_path TEXT NOT NULL,camera_id TEXT NOT NULL,
                fps DOUBLE PRECISION NOT NULL,duration_seconds DOUBLE PRECISION NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now())''')
            c.execute('''CREATE TABLE scenes (id BIGSERIAL PRIMARY KEY,video_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,start_seconds NUMERIC NOT NULL,end_seconds NUMERIC NOT NULL,
                description TEXT NOT NULL,embedding_model TEXT NOT NULL,embedding vector(384) NOT NULL)''')
            c.execute('''CREATE TABLE frame_candidates(id BIGSERIAL PRIMARY KEY,
                video_id TEXT REFERENCES video_recordings(video_id),timestamp_seconds NUMERIC,frame_path TEXT)''')
            c.execute('''CREATE TABLE temporal_window_index(video_id TEXT REFERENCES video_recordings(video_id),
                scene_id BIGINT REFERENCES scenes(id))''')
            c.execute("INSERT INTO video_recordings(video_id,local_video_path,camera_id,fps,duration_seconds) VALUES ('a','a.mp4','CAM-A',10,10),('b','b.mp4','CAM-B',10,10)")
            c.execute("INSERT INTO scenes(video_id,camera_id,start_seconds,end_seconds,description,embedding_model,embedding) VALUES ('a','CAM-A',0,1,'preserved manual scene','minilm',%s)", (np.ones(384),))
            self.original = c.execute('SELECT md5(row_to_json(s)::text) AS digest FROM scenes s').fetchone()['digest']
        migrate(schema=self.schema)
        self.index = VisualIndex(schema=self.schema)
        self.key = encoder_identity('model-A', 'resize224', '3.3', 512)

    def drop_schema(self):
        assert self.schema.startswith('stage10_test_') and len(self.schema) == 45
        with psycopg.connect(**connection_parameters()) as c:
            c.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(self.schema)))

    def sample(self, video='a', frame=0, vector=None, **changes):
        v = np.zeros(512); v[0] = 1
        return dict(video_id=video, source_sha256='a'*64, frame_index=frame,
                    source_camera_id='CAM-A' if video=='a' else 'CAM-B',
                    source_video_path=video+'.mp4',source_fps=10,source_duration_seconds=10,
                    timestamp_seconds=frame/10, variant='frame', bbox_xyxy=None,
                    image_path='C:/evidence/frame.png', image_sha256='b'*64,
                    embedding=vector if vector is not None else v,
                    crop_provenance=None) | changes

    def store(self, rows):
        return self.index.store_samples(rows, encoder_key=self.key,
                                        embedding_model='model-A', preprocess_version='resize224')

    def test_additive_migration_preserves_existing_records_and_repeats_safely(self):
        migrate(schema=self.schema)
        with open_database(schema=self.schema, readonly=True) as c:
            self.assertEqual(c.execute('SELECT md5(row_to_json(s)::text) AS digest FROM scenes s').fetchone()['digest'], self.original)
            self.assertEqual(c.execute('SELECT version_num FROM alembic_version').fetchone()['version_num'], '0013_d2_siglip768_assoc')
            self.assertEqual(c.execute("SELECT format_type(atttypid,atttypmod) AS t FROM pg_attribute WHERE attrelid='fg_observations'::regclass AND attname='embedding_768'").fetchone()['t'], 'vector(768)')
            self.assertEqual(c.execute("SELECT format_type(atttypid,atttypmod) AS t FROM pg_attribute WHERE attrelid='visual_embeddings'::regclass AND attname='embedding'").fetchone()['t'], 'vector(512)')

    def test_finalized_job_rolls_back_index_until_atomic_publication(self):
        from src.stage12_workspace import PostgresWorkspaceStore
        store = PostgresWorkspaceStore(lambda **kw: open_database(schema=self.schema, **kw))
        store.create_camera('CAM-B', 'Recorder', 'mediamtx', 'camera-b')
        fields = dict(camera_id='CAM-B', filename='new.mp4', fps=10, duration=10, source_sha256='a'*64)
        upload = store.enqueue_recording(video_id='upload', path='upload.mp4', source_type='upload', **fields)
        queued = store.enqueue_recording(video_id='closed', path='closed.mp4', source_type='mediamtx',
                                         segment_event=('e'*64,), **fields)
        job = store.claim_job('worker-one',finalized_only=True)
        self.assertEqual(job['job_id'],queued['job_id'])
        self.assertNotEqual(job['job_id'],upload)
        self.assertIsNone(store.claim_job('second-worker',finalized_only=True))
        self.assertTrue(store.enqueue_recording(video_id='closed', path='closed.mp4', source_type='mediamtx',
                                                segment_event=('e'*64,), **fields)['duplicate'])
        samples = [self.sample(video='closed',frame=2,source_camera_id='CAM-B',source_video_path='closed.mp4')]
        settings = dict(encoder_key=self.key,embedding_model='model-A',preprocess_version='resize224')
        history = dict(algorithm='movement-v1',camera_id='CAM-B',recording_id='closed',source_sha256='a'*64)
        with self.assertRaisesRegex(RuntimeError,'interrupt'):
            with store.connect() as conn:
                staging = VisualIndex(schema=self.schema,write_connection=conn)
                self.assertEqual(staging.store_samples(samples,**settings),1)
                self.assertEqual(self.index.stats()['total_embeddings'],0)
                raise RuntimeError('interrupt after first batch')
        self.assertEqual(self.index.stats()['total_embeddings'],0)
        self.assertIsNone(store.observation_report('closed','CAM-B','a'*64))
        self.assertTrue(store.finish_job(job['job_id'],'failed',worker_id='worker-one',failure_reason='Interrupted'))
        self.assertTrue(store.retry_job(job['job_id']))
        self.assertFalse(store.retry_job(job['job_id']))
        recovered = store.claim_job('worker-two',finalized_only=True)
        with store.connect() as conn:
            staging = VisualIndex(schema=self.schema,write_connection=conn)
            self.assertEqual(staging.store_samples(samples,**settings),1)
            self.assertEqual(staging.store_samples(samples,**settings),0)
            self.assertFalse(store.finish_job(job['job_id'],'ready',worker_id='worker-one',
                                              coverage_end_seconds=10,connection=conn))
            self.assertTrue(store.finish_job(recovered['job_id'],'ready',worker_id='worker-two',
                                             coverage_end_seconds=10,observation_report=history,connection=conn))
            self.assertIsNone(store.observation_report('closed','CAM-B','a'*64))
        self.assertEqual(self.index.stats()['total_embeddings'],1)
        self.assertEqual(store.observation_report('closed','CAM-B','a'*64),history)
        self.assertIsNone(store.observation_report('closed','CAM-A','a'*64))

    def test_open_publication_transaction_cannot_finish_after_wall_clock_expiry(self):
        from src.stage12_workspace import PostgresWorkspaceStore
        store = PostgresWorkspaceStore(lambda **kw: open_database(schema=self.schema, **kw))
        store.create_camera('CAM-A','Recorder','mediamtx','camera-a')
        job = store.enqueue_recording(video_id='closed',path='closed.mp4',filename='closed.mp4',
            camera_id='CAM-A',fps=10,duration=10,source_type='mediamtx',source_sha256='a'*64,segment_event=('d'*64,))
        store.claim_job('worker',finalized_only=True)
        with store.connect() as conn:
            conn.execute("UPDATE indexing_jobs SET lease_until=clock_timestamp()+interval '300 milliseconds' WHERE job_id=%s",(job['job_id'],))
            conn.execute('SELECT pg_sleep(.4)')
            self.assertFalse(store.finish_job(job['job_id'],'ready',worker_id='worker',coverage_end_seconds=10,connection=conn))
        self.assertEqual(store.claim_job('replacement',finalized_only=True)['job_id'],job['job_id'])

    def test_successful_finish_is_rolled_back_if_lease_expires_before_commit(self):
        import hashlib
        from src.protected_derivatives import replace
        from src.stage12_workspace import PostgresWorkspaceStore
        store = PostgresWorkspaceStore(lambda **kw: open_database(schema=self.schema, **kw))
        store.create_camera('CAM-A','Recorder','mediamtx','camera-a')
        job = store.enqueue_recording(video_id='closed',path='closed.mp4',filename='closed.mp4',
            camera_id='CAM-A',fps=10,duration=10,source_type='mediamtx',source_sha256='a'*64,segment_event=('f'*64,))
        store.claim_job('worker',finalized_only=True)
        with store.connect() as conn:
            conn.execute("UPDATE indexing_jobs SET lease_until=clock_timestamp()+interval '1 second' WHERE job_id=%s",(job['job_id'],))
        identity = ('closed', 'CAM-A', 'a'*64)
        data = [dict(kind='timeline', slot='0', presentation_seconds=0, observation=None,
                     body=b'test bytes', body_sha256=hashlib.sha256(b'test bytes').hexdigest())]
        with self.assertRaises(psycopg.errors.SerializationFailure):
            with store.connect() as conn:
                replace(conn, identity, data)
                self.assertTrue(store.finish_job(job['job_id'],'ready',worker_id='worker',coverage_end_seconds=10,connection=conn))
                conn.execute('SELECT pg_sleep(1.1)')
        self.assertEqual(store.list_jobs()[0]['status'],'processing')

        self.assertIsNone(store.protected_derivative(identity, 'timeline', '0', None))
        store.claim_job('replacement', finalized_only=True)
        with store.connect() as conn:
            replace(conn, identity, data)
            replace(conn, identity, data)
            self.assertTrue(store.finish_job(job['job_id'],'ready',worker_id='replacement',
                                             coverage_end_seconds=10,connection=conn))
        self.assertEqual(store.protected_derivative(identity, 'timeline', '0', None)['body'], b'test bytes')
        with store.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) AS n FROM protected_derivatives').fetchone()['n'], 1)
            conn.execute("DELETE FROM video_recordings WHERE video_id='closed'")
        self.assertIsNone(store.protected_derivative(identity, 'timeline', '0', None))

    def test_finalized_job_stops_after_three_expired_leases(self):
        from src.stage12_workspace import PostgresWorkspaceStore
        store = PostgresWorkspaceStore(lambda **kw: open_database(schema=self.schema, **kw))
        store.create_camera('CAM-A','Recorder','mediamtx','camera-a')
        job = store.enqueue_recording(video_id='closed',path='closed.mp4',filename='closed.mp4',
            camera_id='CAM-A',fps=10,duration=10,source_type='mediamtx',source_sha256='a'*64,segment_event=('c'*64,))
        for owner in ('first','second','third'):
            self.assertEqual(store.claim_job(owner,finalized_only=True)['job_id'],job['job_id'])
            with store.connect() as conn:
                conn.execute("UPDATE indexing_jobs SET lease_until=now()-interval '1 second' WHERE job_id=%s",(job['job_id'],))
            self.assertFalse(store.heartbeat_job(job['job_id'],owner))
        self.assertIsNone(store.claim_job('fourth',finalized_only=True))
        status, = store.list_jobs()
        self.assertEqual((status['status'],status['attempt_count']),('failed',3))
        self.assertIn('Worker stopped',status['failure_reason'])

    def test_camera_configuration_and_disabled_scope(self):
        from src.stage12_workspace import PostgresWorkspaceStore
        store = PostgresWorkspaceStore(lambda **kw: open_database(schema=self.schema, **kw))
        camera = store.create_camera('RTSP-A', 'Loading dock', 'rtsp', 'dock/a',
                                    location='North', camera_group='Outside')
        self.assertEqual(camera['location'], 'North')
        self.assertEqual(store.camera_for_mtx_path('dock/a')['source_type'], 'rtsp')
        self.assertFalse(store.update_camera('RTSP-A', {'enabled': False})['enabled'])
        self.assertIsNone(store.camera_for_mtx_path('dock/a'))
        self.assertTrue(store.update_camera('RTSP-A', {'enabled': True})['enabled'])

    def test_upload_is_playable_before_indexing(self):
        from pathlib import Path
        import shutil
        import subprocess
        import tempfile
        from unittest.mock import patch

        from fastapi.testclient import TestClient
        from src.stage12 import create_app
        from src.stage12_workspace import PostgresWorkspaceStore

        if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
            self.skipTest('FFmpeg and FFprobe are required for real media verification')
        connect = lambda **kw: open_database(schema=self.schema, **kw)
        store = PostgresWorkspaceStore(connect)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / 'fixture.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=96x64:r=12',
                            '-t', '2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(sample)], check=True)
            with patch('src.stage12.open_database', connect):
                app = create_app(store=store, storage_root=root / 'managed')
                with TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 12345)) as client:
                    setup = client.post('/api/setup/admin', json={'display_name':'Phase Two',
                        'email':'phase2@example.test', 'password':'isolated-fixture-secret'})
                    self.assertLess(setup.status_code, 300, setup.text)
                    camera = client.post('/api/cameras', json={'camera_id':'UP', 'name':'Upload',
                                                            'source_type':'upload', 'location':'Lab'})
                    self.assertEqual(camera.status_code, 201, camera.text)
                    with sample.open('rb') as clip:
                        upload = client.post('/api/recordings/upload', files={'file':('fixture.mp4', clip, 'video/mp4')},
                            data={'camera_id':'UP', 'capture_start_local':'2026-12-01T09:00',
                                  'capture_timezone':'UTC'})
                    self.assertLess(upload.status_code, 300, upload.text)
                    app.state.catalog.refresh_if_due(force=True)
                    rows = client.get('/api/recordings').json()['recordings']
                    recording, = [row for row in rows if row['camera_id'] == 'UP']
                    self.assertEqual(recording['playback_status'], 'available')
                    self.assertEqual(recording['status'], 'queued')
                    self.assertIsNone(recording['coverage'])
                    self.assertEqual(recording['capture_end'], '2026-12-01T09:00:02+00:00')
                    playback = client.get(recording['playback_url'], headers={'Range':'bytes=0-31'})
                    self.assertEqual(playback.status_code, 206)
                    self.assertEqual(len(playback.content), 32)
                    scoped_media = app.state.catalog.items[recording['media_id']]
                    self.store([self.sample(
                        video=recording['video_id'], source_sha256=scoped_media['source_sha256'],
                        source_camera_id='UP', source_video_path=str(scoped_media['path']),
                        source_fps=12, source_duration_seconds=2.00001,
                    )])
                    app.state.catalog.refresh_if_due(force=True)
                    refreshed, = [row for row in client.get('/api/recordings').json()['recordings']
                                  if row['camera_id'] == 'UP']
                    self.assertEqual(refreshed['playback_url'], recording['playback_url'])
                    self.assertEqual(client.get(refreshed['playback_url'],
                                                headers={'Range': 'bytes=0-31'}).status_code, 206)

    def test_real_mediamtx_segment_enters_recording_catalog(self):
        import socket
        import subprocess
        import tempfile
        import time
        from pathlib import Path
        from unittest.mock import patch

        from fastapi.testclient import TestClient
        from src.stage12 import create_app
        from src.stage12_workspace import PostgresWorkspaceStore

        binary = os.getenv('GROUP8_TEST_MEDIAMTX')
        if not binary:
            self.skipTest('Set GROUP8_TEST_MEDIAMTX to the installed MediaMTX executable')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        connect = lambda **kw: open_database(schema=self.schema, **kw)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'mediamtx.yml'
            config.write_text(f"""rtspAddress: 127.0.0.1:{port}
rtspTransports: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
moq: no
pathDefaults:
  record: yes
  recordPath: {root.as_posix()}/staging/%path/%s-%f
  recordSegmentDuration: 60s
paths:
  fixture: {{}}
""", encoding='utf-8')
            server = subprocess.Popen([binary, str(config)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(50):
                    try:
                        with socket.create_connection(('127.0.0.1', port), timeout=.1):
                            break
                    except OSError:
                        time.sleep(.1)
                subprocess.run(['ffmpeg', '-v', 'error', '-re', '-f', 'lavfi', '-i', 'color=s=96x64:r=30',
                                '-t', '6', '-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'zerolatency',
                                '-g', '30', '-f', 'rtsp', '-rtsp_transport', 'tcp',
                                f'rtsp://127.0.0.1:{port}/fixture'], timeout=20, check=True)
                time.sleep(1)
                segment, = (root / 'staging' / 'fixture').glob('*.mp4')
            finally:
                server.terminate()
                server.wait(timeout=10)
            with patch('src.stage12.open_database', connect), patch.dict(os.environ, {
                'JARVISTRACE_MEDIAMTX_TOKEN': 'isolated-segment-fixture-token',
                'JARVISTRACE_MEDIAMTX_RECORDINGS_ROOT': str(root / 'staging'),
                'JARVISTRACE_FG_ARTIFACTS': str(root / 'evidence'),
            }):
                app = create_app(store=PostgresWorkspaceStore(connect), storage_root=root / 'managed')
                with TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 12345)) as client:
                    self.assertEqual(client.post('/api/setup/admin', json={'display_name':'Phase Two',
                        'email':'phase2@example.test', 'password':'isolated-fixture-secret'}).status_code, 201)
                    self.assertEqual(client.post('/api/cameras',json={'camera_id':'LIVE','name':'Fixture',
                                      'mtx_path':'fixture'}).status_code, 201)
                    body = {'path': 'fixture', 'segment_path': str(segment)}
                    headers = {'Authorization': 'Bearer isolated-segment-fixture-token'}
                    event = client.post('/api/mediamtx/segment', json=body, headers=headers)
                    self.assertEqual(event.status_code, 202, event.text)
                    duplicate = client.post('/api/mediamtx/segment', json=body, headers=headers).json()
                    self.assertTrue(duplicate['duplicate'])
                    self.assertEqual(duplicate['job_id'], event.json()['job_id'])
                    app.state.catalog.refresh_if_due(force=True)
                    recording, = client.get('/api/recordings').json()['recordings']
                    self.assertEqual(recording['playback_status'], 'available')
                    self.assertEqual(recording['status'], 'queued')
                    self.assertIsNotNone(recording['capture_end'])
                    from src.recording_retention import expire_with_index, retention_candidates
                    self.assertEqual(retention_candidates('LIVE', 1, connect=connect), [])
                    with connect() as conn:
                        conn.execute("""UPDATE app_recordings SET status='ready', capture_start_utc=now()-interval '2 days',
                            coverage_end_seconds=1 WHERE video_id=%s""", (recording['video_id'],))
                        conn.execute("UPDATE indexing_jobs SET status='ready' WHERE video_id=%s", (recording['video_id'],))
                    candidates = retention_candidates('LIVE', 1, connect=connect)
                    self.assertEqual([row['video_id'] for row in candidates], [recording['video_id']])
                    self.assertEqual(retention_candidates('OTHER', 1, connect=connect), [])
                    candidate=candidates[0]
                    from src.fine_grained.pg_store import PostgresObservationStore
                    import numpy as np
                    fg = PostgresObservationStore(connect=connect, artifacts_root=root/'evidence')
                    artifact = root/'evidence'/'crops_and_frames'/recording['video_id']/'frame.jpg'
                    artifact.parent.mkdir(parents=True)
                    artifact.write_bytes(b'disposable sample')
                    fg.upsert_frame_embedding(frame_id='temporary', camera_id='LIVE', video_id=recording['video_id'],
                        source_sha256=candidate['source_sha256'],source_video_path=candidate['local_video_path'],
                        frame_idx=0,timestamp_s=0,duration_s=6,frame_path=str(artifact),tile_id='full',
                        tile_bbox_xyxy=[0,0,96,64],semantic_model='fixture',semantic_vec=np.ones(512))
                    from hashlib import sha256
                    from src.protected_derivatives import replace
                    payload = b'disposable derivative'
                    with connect() as conn:
                        replace(conn, (recording['video_id'], 'LIVE', candidate['source_sha256']), [
                            dict(kind='poster', slot='default', presentation_seconds=0, observation=None,
                                 body=payload, body_sha256=sha256(payload).hexdigest())
                        ])
                    with connect(readonly=True) as conn:
                        registry=conn.execute('SELECT fps,duration_seconds FROM video_recordings WHERE video_id=%s',
                                              (recording['video_id'],)).fetchone()
                    from src.phase4_semantic import SOURCES, profile_key
                    for kind in SOURCES:
                        self.index.store_samples([self.sample(video=recording['video_id'],
                            source_sha256=candidate['source_sha256'], source_camera_id='LIVE',
                            source_video_path=candidate['local_video_path'], source_fps=registry['fps'],
                            source_duration_seconds=registry['duration_seconds'],
                            variant='frame' if kind=='frame' else 'crop',
                            bbox_xyxy=None if kind=='frame' else [1,1,10,10],
                            crop_provenance={'semantic_source':kind})],
                            encoder_key=profile_key(self.key,kind), embedding_model='model-A',
                            preprocess_version='resize224')
                    self.assertEqual(expire_with_index(candidate, root / 'managed',
                        held={recording['video_id']}, apply=True, connect=connect), ('held',0))
                    self.assertEqual(self.index.stats()['total_embeddings'],4)
                    self.assertTrue(artifact.exists())
                    self.assertEqual(len(fg.load_frames(camera_ids=['LIVE'])),1)
                    with connect(readonly=True) as conn:
                        self.assertEqual(conn.execute('SELECT count(*) AS n FROM protected_derivatives').fetchone()['n'], 1)
                    self.assertEqual(expire_with_index(candidate, root / 'managed',
                        apply=True, connect=connect), ('expired',4))
                    self.assertFalse(artifact.exists())
                    self.assertEqual(fg.load_frames(camera_ids=['LIVE']),[])
                    with connect(readonly=True) as conn:
                        self.assertEqual(conn.execute('SELECT count(*) AS n FROM protected_derivatives').fetchone()['n'], 0)
                    self.assertEqual(self.index.stats()['total_embeddings'],0)
                    self.assertEqual(expire_with_index(candidate, root / 'managed',
                        apply=True, connect=connect), ('missing',0))
                    app.state.catalog.refresh_if_due(force=True)
                    expired, = client.get('/api/recordings').json()['recordings']
                    self.assertEqual(expired['playback_status'], 'unavailable')
                    self.assertEqual(expired['status'], 'ready')

    def test_idempotent_insert_and_source_replacement_rejection(self):
        self.assertEqual(self.store([self.sample()]), 1)
        self.assertEqual(self.store([self.sample()]), 0)
        with self.assertRaises(ValueError):
            self.store([self.sample(source_sha256='c'*64)])
        self.assertEqual(self.index.stats()['total_embeddings'], 1)

    def test_filters_and_one_result_per_source_frame(self):
        low = np.zeros(512); low[1] = 1
        self.store([self.sample(), self.sample(variant='crop', bbox_xyxy=[1, 2, 10, 20],
                         crop_provenance={'class_id':24,'review_status':'unreviewed_detector_output'}),
                    self.sample(frame=20, vector=low), self.sample(video='b')])
        q = self.sample()['embedding']
        rows = self.index.search(q, self.key, limit=10)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(self.index.search(q, self.key, camera_id='CAM-A')), 2)
        self.assertEqual(len(self.index.search(q, self.key, video_id='b')), 1)
        filtered = self.index.search(q, self.key, camera_id='CAM-A', start_seconds=1, end_seconds=3)
        self.assertEqual([r['frame_index'] for r in filtered], [20])
        self.assertEqual(self.index.search(q, 'x'*64), [])

    def test_versioned_crop_retries_are_idempotent_and_baseline_excludes_them(self):
        from src.workspace_crops import REVISION
        crop = self.sample(frame=20, variant='crop', bbox_xyxy=[1,2,10,20],
                           crop_provenance={'revision':REVISION})
        legacy = self.sample(frame=30, variant='crop', bbox_xyxy=[1,2,10,20])
        self.assertEqual(self.store([crop, legacy, self.sample()]), 3)
        self.assertEqual(self.store([crop]), 0)
        q = self.sample()['embedding']
        ranked = self.index.search(q,self.key,variant='crop',crop_revision=REVISION)
        self.assertEqual([(row['frame_index'],row['timestamp_seconds']) for row in ranked], [(20,2.0)])
        baseline = self.index.search(q,self.key,exclude_versioned_crops=True)
        self.assertEqual({row['frame_index'] for row in baseline}, {0,30})

    def test_crop_class_filter_runs_before_candidate_limit(self):
        from src.workspace_crops import REVISION
        query = self.sample()['embedding']
        weaker = np.zeros(512); weaker[1] = 1
        phone = self.sample(frame=10,variant='crop',bbox_xyxy=[1,2,10,20],
                            crop_provenance={'revision':REVISION,'class_id':67})
        laptop = self.sample(frame=20,vector=weaker,variant='crop',bbox_xyxy=[1,2,10,20],
                             crop_provenance={'revision':REVISION,'class_id':63})
        self.store([phone,laptop])
        def retrieve(class_id):
            return self.index.search(query,self.key,limit=1,variant='crop',
                                     crop_revision=REVISION,crop_class_ids=(class_id,))
        self.assertEqual(retrieve(28), [])
        self.assertEqual([row['frame_index'] for row in retrieve(63)], [20])

    def test_invalid_rows_roll_back_whole_batch(self):
        for bad in [self.sample(frame=100), self.sample(timestamp_seconds=5),
                    self.sample(variant='crop', bbox_xyxy=[0,0,0,1]),
                    self.sample(embedding=np.ones(384)), self.sample(video='missing')]:
            with self.subTest(bad=bad['video_id']), self.assertRaises(ValueError):
                self.store([self.sample(),bad])
            self.assertEqual(self.index.stats()['total_embeddings'], 0)

    def test_invalid_search_settings(self):
        for settings in [dict(limit=0), dict(start_seconds=-1), dict(start_seconds=3,end_seconds=2), dict(end_seconds=float('nan'))]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.index.search(np.ones(512), self.key, **settings)

    def test_search_provenance_survives_legacy_recording_metadata_overwrite(self):
        self.store([self.sample()])
        with open_database(schema=self.schema) as c:
            c.execute("UPDATE video_recordings SET camera_id='OTHER',local_video_path='replacement.mp4' WHERE video_id='a'")
        rows = self.index.search(np.ones(512),self.key,camera_id='CAM-A')
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['camera_id'],'CAM-A')
        self.assertEqual(rows[0]['source_video_path'],'a.mp4')
        self.assertEqual(self.index.search(np.ones(512),self.key,camera_id='OTHER'),[])
        with self.assertRaises(ValueError):
            self.store([self.sample(frame=1)])

    def test_rounded_registry_fps_preserves_actual_source_timing(self):
        fps=30000/1001
        with open_database(schema=self.schema) as c:
            c.execute("UPDATE video_recordings SET fps=29.97,duration_seconds=100 WHERE video_id='a'")
        sample=self.sample(frame=1000,timestamp_seconds=1000/fps,source_fps=fps,source_duration_seconds=100)
        self.assertEqual(self.store([sample]),1)
        row=self.index.search(np.ones(512),self.key)[0]
        self.assertAlmostEqual(row['timestamp_seconds'],33.36666666666667,places=6)
