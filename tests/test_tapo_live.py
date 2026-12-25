import os
from unittest.mock import Mock, patch
import pytest
from src import tapo_live as live


def sample():
    return dict(alias='test1', camera='C1', host='192.168.0.7', mac='aa-bb-cc-dd-ee-ff',
                fps='25', url='rtsp://u:fake%40example@192.168.0.7:554/stream1')


def test_only_video_and_no_secret_in_argv():
    args, data = live.command(sample())
    assert 'fake' not in ' '.join(args)
    assert args[args.index('-map')+1] == '0:v:0' and '-an' in args
    assert args[-1] == 'rtsp://127.0.0.1:8554/test1'
    assert b'fake%40example' in data and b'rtsp_transport tcp' in data


@pytest.mark.parametrize('change', [dict(alias='../cam'), dict(host='192.168.0.8'),
    dict(url=sample()['url']+'\nfile another'),dict(fps='1'),dict(url='file:///example')])
def test_invalid_config(change):
    with pytest.raises(ValueError):
        live.command({**sample(), **change})


@pytest.mark.skipif(os.name != 'nt', reason='Windows user encryption')
def test_profile(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    assert live.load() == []
    live.profile().parent.mkdir()
    live.profile().write_bytes(live.protect(live.json.dumps([sample()]).encode()))
    assert b'fake' not in live.profile().read_bytes()
    assert live.load() == [sample()]


def test_camera_disabled_stops_publisher():
    cam = live.Camera(sample())
    proc = cam.proc = Mock()
    proc.poll.return_value = None
    store = Mock()
    store.camera_for_mtx_path.return_value = None
    cam.tick(store)
    proc.kill.assert_called_once()
    assert cam.proc is None


def test_device_mismatch_blocks_credentials_and_retries():
    cam = live.Camera(sample())
    store = Mock()
    store.camera_for_mtx_path.return_value = dict(camera_id='C1',source_type='rtsp')
    with patch.object(live,'check_device',return_value=False) as check, patch.object(live.subprocess,'Popen') as spawn:
        cam.tick(store)
        cam.tick(store)
        assert cam.delay == 2
        check.assert_called_once()
        spawn.assert_not_called()


def test_low_space_pauses_capture_without_deleting_files():
    cam = live.Camera(sample())
    proc = cam.proc = Mock()
    proc.poll.return_value = None
    with patch.object(live, 'storage_available', return_value=False):
        cam.tick(Mock())
    proc.kill.assert_called_once()
    assert cam.proc is None


@pytest.mark.skipif(os.getenv('GROUP8_TEST_POSTGRES') != '1', reason='Requires PostgreSQL')
def test_camera_crop_scope_requires_actual_bound_evidence():
    from contextlib import nullcontext
    from src.pg_config import open_database
    from src.stage12_workspace import PostgresWorkspaceStore
    with open_database() as conn:
        # Session-local tables shadow the catalogue. No live rows are written.
        conn.execute("CREATE TEMP TABLE video_recordings(video_id text, camera_id text)")
        conn.execute("CREATE TEMP TABLE app_recordings(video_id text, status text, crop_revision text, source_sha256 text, source_type text)")
        conn.execute("CREATE TEMP TABLE visual_embeddings(video_id text, source_camera_id text, encoder_key text, crop_provenance jsonb, variant text, source_sha256 text)")
        conn.execute("INSERT INTO video_recordings VALUES ('a','one'),('b','two')")
        conn.execute("INSERT INTO app_recordings SELECT video_id,'ready','v1','hash','rtsp' FROM video_recordings")
        conn.execute("INSERT INTO visual_embeddings SELECT video_id,camera_id,'key',NULL,'frame','hash' FROM video_recordings")
        store = PostgresWorkspaceStore(lambda **kw: nullcontext(conn))
        def covered(**filters):
            return store.has_crop_scope('v1', 'key', **filters)
        assert not covered(camera_id='one')
        conn.execute("""INSERT INTO visual_embeddings VALUES ('a','one','key','{"revision":"v1"}','crop','other')""")
        assert not covered(camera_id='one')
        conn.execute("UPDATE visual_embeddings SET source_sha256='hash' WHERE variant='crop'")
        assert covered(camera_ids=['one'])
        assert not covered(camera_ids=['two'])
        assert not covered()

def test_preview_keeps_full_encoder_pixels_and_batch_order(tmp_path):
    import cv2
    import numpy as np
    from tests.test_stage10 import TinyEncoder, TemporaryIndex, index_recording
    from PIL import Image
    path = tmp_path/'sample.avi'
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10,(800,600))
    for i in range(10):
        writer.write(np.full((600,800,3), (i*15, 80, 120), np.uint8))
    writer.release()
    def capture(compact):
        idx, enc = TemporaryIndex(path), TinyEncoder()
        seen = []
        def encode(images):
            assert len(images) <= 2
            seen.extend(im.tobytes() for im in images)
            return TinyEncoder().encode_images(images)
        enc.encode_images = encode
        index_recording('clip',index=idx,encoder=enc,batch_size=2,every_seconds=.2,
                        preview_cameras=('CAM',) if compact else (),output_root=tmp_path)
        assert len(idx.rows) == len(seen) == 5
        with Image.open(idx.rows[0]['image_path']) as image:
            assert image.width == (512 if compact else 800)
        return seen
    assert capture(True) == capture(False)
