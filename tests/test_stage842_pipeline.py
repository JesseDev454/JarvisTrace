from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from ultralytics.engine.results import Boxes

from src.phase3_tracking import CLASSES, run
from src.phase5_movement import analyze


class Detector:
    names = CLASSES

    def predict(self, frame, **kwargs):
        dimensions = frame.shape[:2]
        boxes = Boxes(np.array([[2, 2, 12, 12, .9, 24]], dtype=np.float32), dimensions)
        return [SimpleNamespace(boxes=boxes)]


def test_research_comparison_leaves_byte_track_history_unchanged(tmp_path):
    source = tmp_path/'source.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (32,32))
    assert writer.isOpened()
    for i in range(10):
        writer.write(np.full((32,32,3), i, dtype=np.uint8))
    writer.release()
    weights = tmp_path/'weights'
    weights.write_bytes(b'fixture')
    trials = [
        run(source, weights, tmp_path/str(compare), 'camera', 'recording', 5, 1, 'cpu',
            write_crops=False, detector=Detector(), compare_trackers=compare)
        for compare in (False, True)
    ]
    assert set(trials[0]['tracker_seconds']) == {'bytetrack'}
    assert set(trials[1]['tracker_seconds']) == {'bytetrack', 'botsort'}
    assert analyze(trials[0], duration=1) == analyze(trials[1], duration=1)


def test_streaming_index_keeps_lossless_pixels_and_requires_complete_coverage(tmp_path):
    from src.segment_visual import SegmentFrames

    class Encoder:
        def encode_images(self, images):
            self.images = [np.asarray(image) for image in images]
            return np.ones((len(images),512), dtype=np.float32)

    encoder = Encoder()
    recording = dict(video_id='fixture', camera_id='CAM', local_video_path='fixture.mp4',
                     duration_seconds=2.1, fps=10)
    frames = SegmentFrames(recording, 'a'*64, tmp_path, encoder)
    frame = np.zeros((5,7,3), dtype=np.uint8)
    frame[1:3,:,0] = 193
    assert frames.wants(10, 10)
    assert not frames.wants(9, 10)
    frames.add(0, frame, 10, 21)
    frames.add(10, frame, 10, 21)
    with pytest.raises(ValueError, match='coverage'):
        frames.finish()
    frames.add(20, frame, 10, 21)
    rows = frames.finish()
    assert [row['frame_index'] for row in rows] == [0,10,20]
    assert [row['timestamp_seconds'] for row in rows] == [0,1,2]
    assert all(np.array_equal(image, frame[:,:,::-1]) for image in encoder.images)
    with Image.open(rows[0]['image_path']) as persistent:
        assert np.array_equal(np.asarray(persistent), encoder.images[0])


def test_shared_presentation_validation_rejects_missing_or_ambiguous_ordinals():
    from src.playback_timing import PresentationTimingError, verify_decoded_observations

    assert verify_decoded_observations([(0,0),(1,.04),(2,.08)], {1:.0404}) == {1:.04}
    with pytest.raises(PresentationTimingError):
        verify_decoded_observations([(0,0),(2,.08)], {2:.08})
    with pytest.raises(PresentationTimingError):
        verify_decoded_observations([(0,0),(1,.04),(2,.04)], {1:.04})
    with pytest.raises(PresentationTimingError):
        verify_decoded_observations([(0,0),(1,.04)], {2:.08})


def test_completed_independent_decode_cannot_fall_back_after_a_contradiction(monkeypatch):
    from src import protected_derivatives
    from src.playback_timing import PresentationTimingError

    def decode(source, video_filter, count, output, log, sink):
        log.write(b'[showinfo@input] config in time_base: 1/25\n')
        log.write(b'[showinfo@input] n: 0 pts: 0 pts_time:0\n')

    monkeypatch.setattr(protected_derivatives, '_decode', decode)
    with pytest.raises(protected_derivatives.DecodedEvidenceMismatch, match='recording length') as error:
        protected_derivatives.generate('fixture.mp4', 1, {}, expected={}, frame_count=2)
    assert not isinstance(error.value, PresentationTimingError)


def test_preview_shutdown_releases_only_its_owned_snapshots(tmp_path, monkeypatch):
    from hashlib import sha256
    from tempfile import TemporaryDirectory
    from src import timeline_preview

    cache = timeline_preview.TimelinePreviewCache()
    other_cache = timeline_preview.TimelinePreviewCache()
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'accepted test media')
    signature = timeline_preview._signature(source)
    digest = sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(timeline_preview, 'TemporaryDirectory',
                        lambda **kwargs: TemporaryDirectory(dir=tmp_path, **kwargs))
    owned = cache._snapshot('recording', source, signature, digest)
    other = other_cache._snapshot('recording', source, signature, digest)
    cache.close()
    cache.close()
    assert not owned.exists()
    assert other.read_bytes() == source.read_bytes()
    other_cache.close()
