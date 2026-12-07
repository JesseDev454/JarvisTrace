"""Bounded, digest-bound preview sources and presentation-time JPEGs."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Lock

from src.owned_scratch import process_area
from src.playback_timing import PresentationTimingError, decoded_pts, media_executable


MAX_SOURCE_BYTES = 1024 ** 3
MAX_FRAME_CACHE = 96
PREVIEW_STEP_MS = 500


class PreviewBusy(RuntimeError):
    pass


@dataclass(frozen=True)
class Preview:
    presentation_seconds: float
    jpeg: bytes
    cached: bool


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _render(path, seconds):
    # Input-side seek bounds normal demux work to the neighboring keyframe.
    # Keep the normalized source clock instead of measuring from the seek.
    command = [
        media_executable('ffmpeg'), '-hide_banner', '-nostdin', '-nostats', '-xerror',
        '-threads', '2', '-ss', f'{seconds:.3f}', '-copyts', '-start_at_zero', '-i', str(path),
        '-map', '0:v:0', '-an', '-vf', "scale='min(320,iw)':-2,showinfo=checksum=0",
        '-frames:v', '1', '-fps_mode', 'passthrough', '-c:v', 'mjpeg',
        '-threads', '1', '-q:v', '4', '-f', 'image2pipe', '-',
    ]
    with TemporaryFile() as log:
        try:
            result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=log, timeout=5)
        except (OSError, subprocess.SubprocessError) as error:
            raise PresentationTimingError('Preview frame could not be decoded') from error
        log.seek(0)
        first = next(decoded_pts(log), None)
    if (not result.stdout.startswith(b'\xff\xd8') or first is None or first[0] != 0
            or not max(0, seconds - .001) <= first[1] <= seconds + .5):
        raise PresentationTimingError('Preview timing could not be verified')
    return first[1], result.stdout


class TimelinePreviewCache:
    """Private process-local LRU. Authentication belongs to every API request."""

    def __init__(self):
        self._lock = Lock()
        self._sources = OrderedDict()
        self._frames = OrderedDict()

    def close(self):
        with self._lock:
            for directory, _ in self._sources.values():
                directory.cleanup()
            self._sources.clear()
            self._frames.clear()

    def _snapshot(self, key, path, signature, digest):
        if key in self._sources:
            self._sources.move_to_end(key)
            return Path(self._sources[key][0].name) / 'source.mp4'
        size = signature[2]
        if not 0 < size <= MAX_SOURCE_BYTES:
            raise PresentationTimingError('Recording exceeds the preview size limit')
        while self._sources and (
            len(self._sources) >= 2 or size + sum(source[1] for source in self._sources.values()) > MAX_SOURCE_BYTES
        ):
            expired, (directory, _) = self._sources.popitem(last=False)
            directory.cleanup()
            self._frames = OrderedDict((k, v) for k, v in self._frames.items() if k[0] != expired)
        directory = TemporaryDirectory(prefix='snapshot-', dir=process_area('timeline'))
        target = Path(directory.name) / 'source.mp4'
        calculated = hashlib.sha256()
        written = 0
        try:
            with path.open('rb') as source, target.open('xb') as output:
                while block := source.read(1024 * 1024):
                    written += len(block)
                    if written > size:
                        raise PresentationTimingError('Recording changed during preview preparation')
                    calculated.update(block)
                    output.write(block)
            if calculated.hexdigest() != digest or _signature(path) != signature:
                raise PresentationTimingError('Recording changed during preview preparation')
        except BaseException:
            directory.cleanup()
            raise
        self._sources[key] = (directory, size)
        return target

    def preview(self, item, roots, at_ms):
        path = item['path'].resolve(strict=True)
        if not any(path.is_relative_to(root) for root in roots):
            raise PresentationTimingError('Preview source is outside recording storage')
        signature = _signature(path)
        if signature[2:4] != item['file_signature']:
            raise PresentationTimingError('Recording changed')
        source_key = path, signature, item['source_sha256']
        key = source_key, at_ms
        if not self._lock.acquire(timeout=.4):
            raise PreviewBusy('Preview generation is busy')
        try:
            if key in self._frames:
                self._frames.move_to_end(key)
                timestamp, jpeg = self._frames[key]
                return Preview(timestamp, jpeg, True)
            source = self._snapshot(source_key, path, signature, item['source_sha256'])
            timestamp, jpeg = _render(source, at_ms / 1000)
            if _signature(path) != signature or timestamp >= item['duration_seconds']:
                raise PresentationTimingError('Preview is outside the verified recording')
            self._frames[key] = (timestamp, jpeg)
            if len(self._frames) > MAX_FRAME_CACHE:
                self._frames.popitem(last=False)
            return Preview(timestamp, jpeg, False)
        finally:
            self._lock.release()
