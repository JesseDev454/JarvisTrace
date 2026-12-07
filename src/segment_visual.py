"""Prepare finalized-segment full-frame vectors without a second video decode."""
from math import isfinite
from time import perf_counter

from PIL import Image

from src.stage10 import _save_image


class SegmentFrames:
    """Hold a single batch of pixel buffers and small, pending database rows."""

    def __init__(self, recording, digest, root, encoder):
        self.recording = recording
        self.digest = digest
        self.root = root / 'images' / digest
        self.encoder = encoder
        self._rows = []
        self._pending = []
        self._expected_count = None
        self.embedding_seconds = 0.
        self.artifact_seconds = 0.
        self.peak_pending_frames = 0

    @staticmethod
    def wants(ordinal, fps):
        return ordinal % max(1, round(fps)) == 0

    def add(self, ordinal, pixels, fps, frame_count):
        if (not isfinite(fps) or fps <= 0 or frame_count <= ordinal
                or abs(fps - self.recording['fps']) > 1e-4
                or abs(frame_count / fps - self.recording['duration_seconds']) > max(.01, 1/fps)):
            raise ValueError('Decoded frame metadata differs from the registered segment')
        stride = max(1, round(fps))
        expected_count = len(range(0, frame_count, stride))
        self._expected_count = self._expected_count or expected_count
        if (self._expected_count != expected_count or
                ordinal != (len(self._rows) + len(self._pending)) * stride):
            raise ValueError('Unexpected full-frame sample ordinal or coverage')
        if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype.name != 'uint8':
            raise ValueError('Unsupported OpenCV segment frame layout')
        started = perf_counter()
        path, image_digest = _save_image(pixels, self.root)
        rgb = Image.fromarray(pixels[:,:,::-1])
        self.artifact_seconds += perf_counter() - started
        row = dict(video_id=self.recording['video_id'], source_sha256=self.digest,
                   frame_index=ordinal, timestamp_seconds=ordinal/fps, variant='frame',
                   bbox_xyxy=None, image_path=path, image_sha256=image_digest, crop_provenance=None,
                   source_camera_id=self.recording['camera_id'],
                   source_video_path=self.recording['local_video_path'],
                   source_fps=fps, source_duration_seconds=frame_count/fps)
        self._pending.append((row, rgb))
        self.peak_pending_frames = max(self.peak_pending_frames, len(self._pending))
        if len(self._pending) == 8:
            self._flush()

    def _flush(self):
        started = perf_counter()
        vectors = self.encoder.encode_images([pixels for _, pixels in self._pending])
        self.embedding_seconds += perf_counter() - started
        if len(vectors) != len(self._pending):
            raise ValueError('Encoder returned an incorrect batch length')
        self._rows.extend(dict(row, embedding=vector) for (row, _), vector in zip(self._pending, vectors))
        self._pending.clear()

    def finish(self):
        total = len(self._rows) + len(self._pending)
        if not total or total != self._expected_count:
            raise ValueError('Required visual sampling coverage did not complete')
        if self._pending:
            self._flush()
        return self._rows
