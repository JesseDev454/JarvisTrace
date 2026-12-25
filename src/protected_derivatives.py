"""Private WebP derivatives, published with the finalized segment's index."""
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import math
from tempfile import TemporaryFile
from concurrent.futures import Future, wait
from threading import BoundedSemaphore, Lock

from PIL import Image

from src.owned_scratch import process_area
from src.playback_timing import (
    PTS_TOLERANCE_SECONDS, PresentationTimingError, _decode, _observation_time, decoded_pts,
)

REVISION = 'webp-v1'
FRAME_INTERVAL = 2
MAX_PREVIEWS = 60
MAX_CROPS = 32
MAX_IMAGE_BYTES = 256 * 1024
MAX_RECORDING_BYTES = 4 * 1024 ** 2


class DecodedEvidenceMismatch(ValueError):
    """A completed independent decode contradicts the worker's evidence."""


def encode_image(image, kind, box=None):
    if box is not None:
        if (not isinstance(box, list) or len(box) != 4
                or any(type(edge) not in (float, int) or not math.isfinite(edge) for edge in box)):
            raise ValueError('Invalid representative box')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError('Representative box exceeds media bounds')
        image = image.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)))
    limit, quality = {'timeline': (320, 82), 'poster': (480, 84),
                      'crop': (640, 88), 'evidence': (640, 88)}[kind]
    image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.convert('RGB').save(output, 'WEBP', quality=quality, method=3)
    return output.getvalue()


def validated_bytes(row, observation=None):
    if not row or row['observation'] != observation:
        return None
    if observation is not None and abs(row['presentation_seconds'] - observation['seconds']) > PTS_TOLERANCE_SECONDS:
        return None
    body = bytes(row['body'])
    return body if sha256(body).hexdigest() == row['body_sha256'] else None


def representative_observation(observation):
    frame, seconds = _observation_time(observation)
    return dict(frame=frame, seconds=seconds, box=observation.get('box'))


def _read_png(stream):
    # image2pipe writes consecutive PNGs. Keep only one decoded image in RAM.
    magic = stream.read(8)
    if magic != b'\x89PNG\r\n\x1a\n':
        raise PresentationTimingError('Selected frame image is missing')
    data = bytearray(magic)
    while True:
        header = stream.read(8)
        length = int.from_bytes(header[:4], 'big')
        if len(header) != 8 or len(data) + length > 10 * 1024 ** 2:
            raise PresentationTimingError('Selected frame exceeds image bounds')
        chunk = stream.read(length + 4)
        if len(chunk) != length + 4:
            raise PresentationTimingError('Selected frame image is incomplete')
        data.extend(header)
        data.extend(chunk)
        if header[4:] == b'IEND':
            return BytesIO(data)


def generate(source, duration, histories, *, expected=None, frame_count=None):
    """Decode once, selecting an actual frame at each interval and exact crop ordinals."""
    if not 0 < duration <= 120:
        raise PresentationTimingError('Derivative generation requires a bounded segment')
    crops_by_frame = {}
    for track_id, history in sorted(histories.items())[:MAX_CROPS]:
        observation = representative_observation(history.get('representative'))
        crops_by_frame.setdefault(observation['frame'], []).append((track_id, observation))
    # The state register is advanced only by the cadence expression.
    # Showinfo before and after selection shares the original decoded clock.
    cadence = r'if(gte(t\,ld(0)*2)\,st(0\,floor(t/2)+1)*0+1\,0)'
    exact = ''.join(rf'+eq(n\,{frame})' for frame in crops_by_frame)
    rows = []
    total_bytes = 0

    def add(image, kind, slot, seconds, observation=None):
        nonlocal total_bytes
        try:
            body = encode_image(image.copy(), kind, observation['box'] if observation else None)
        except ValueError:
            return
        if len(body) <= MAX_IMAGE_BYTES and total_bytes + len(body) <= MAX_RECORDING_BYTES:
            rows.append(dict(kind=kind, slot=slot, presentation_seconds=seconds,
                             observation=observation, body=body, body_sha256=sha256(body).hexdigest()))
            total_bytes += len(body)

    # Keep the pixel representation lossless, but avoid expensive compression
    # on the private intermediate. The final protected WebP settings are unchanged.
    # OS-owned temporary streams close when the process and its child exit.
    # PostgreSQL publication starts after both streams have been released.
    scratch = process_area('worker' if frame_count is not None else 'ffmpeg')
    with TemporaryFile(dir=scratch) as output, TemporaryFile(dir=scratch) as log:
        _decode(source, 'showinfo@input=checksum=0,select=' + cadence + exact + ',showinfo@output=checksum=0',
                MAX_PREVIEWS + MAX_CROPS + 1, ['-c:v', 'png', '-compression_level', '0', '-pred', 'none',
                 '-threads', '1', '-f', 'image2pipe', '-'],
                log, sink=output)
        output.seek(0)
        log.seek(0)
        lines = log.readlines()
        from src.playback_timing import verify_decoded_observations

        try:
            input_pts = list(decoded_pts(line for line in lines if b'showinfo@input' in line))
            if frame_count is not None and len(input_pts) != frame_count:
                raise PresentationTimingError('Derivative decode disagrees with the verified recording length')
            verify_decoded_observations(input_pts, expected or {})
        except PresentationTimingError as error:
            # A fallback may replace a failed derivative encoder. It cannot
            # override a contradiction observed in a completed decode.
            if frame_count is not None:
                raise DecodedEvidenceMismatch(str(error)) from error
            raise
        frames = {seconds: frame for frame, seconds in input_pts}
        seen = set()
        for ordinal, seconds in decoded_pts(line for line in lines if b'showinfo@output' in line):
            encoded = _read_png(output)
            if seconds not in frames or not 0 <= seconds < duration:
                continue
            with Image.open(encoded) as image:
                if not ordinal:
                    add(image, 'poster', 'default', seconds)
                interval = int(seconds // FRAME_INTERVAL)
                if interval not in seen and len(seen) < MAX_PREVIEWS:
                    seen.add(interval)
                    add(image, 'timeline', str(interval), seconds)
                for track_id, observation in crops_by_frame.get(frames[seconds], []):
                    if abs(observation['seconds'] - seconds) <= PTS_TOLERANCE_SECONDS:
                        add(image, 'crop', track_id, seconds, observation)
    return rows


def replace(connection, identity, rows):
    from psycopg.types.json import Jsonb
    connection.execute('DELETE FROM protected_derivatives WHERE video_id=%s', (identity[0],))
    if rows:
        with connection.cursor() as cursor:
            cursor.executemany("""INSERT INTO protected_derivatives
                (video_id,camera_id,source_sha256,kind,slot,revision,presentation_seconds,
                 observation,body_sha256,body) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""", [
                (*identity, row['kind'], row['slot'], REVISION, row['presentation_seconds'],
                 Jsonb(row['observation']) if row['observation'] is not None else None,
                 row['body_sha256'], row['body']) for row in rows
            ])


def find(connection, identity, kind, slot, target=None):
    common = """SELECT presentation_seconds,observation,body_sha256,body FROM protected_derivatives
                WHERE video_id=%s AND camera_id=%s AND source_sha256=%s AND kind=%s AND revision=%s"""
    if target is not None:
        return connection.execute(common + """ AND presentation_seconds BETWEEN %s AND %s
            ORDER BY abs(presentation_seconds - %s),presentation_seconds LIMIT 1""",
            (*identity, kind, REVISION, target - .5, target + .5, target)).fetchone()
    return connection.execute(common + ' AND slot=%s', (*identity, kind, REVISION, slot)).fetchone()


class ImageCache:
    """Byte-bounded, single-flight cache for verified legacy image transforms."""

    def __init__(self, *, workers=2, wait_seconds=2.0):
        self._items = OrderedDict()
        self._lock = Lock()
        self._bytes = 0
        self._pending = {}
        self._slots = BoundedSemaphore(workers)
        self._wait = wait_seconds

    def get(self, key, render):
        from src.timeline_preview import PreviewBusy

        # Hold only the metadata lock for lookups. Each caller keeps its own
        # source validation and authorization, including after a shared render.
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            pending = self._pending.get(key)
            if pending is None:
                if len(self._pending) >= 16:
                    raise PreviewBusy('Image queue is full')
                self._pending[key] = flight = Future()

        if pending is not None:
            if not wait([pending], timeout=self._wait).done:
                raise PreviewBusy('Image generation is busy')
            return pending.result()

        try:
            if not self._slots.acquire(timeout=self._wait):
                raise PreviewBusy('Image generation is busy')
            try:
                body = render()
            finally:
                self._slots.release()
            if len(body) <= MAX_IMAGE_BYTES:
                with self._lock:
                    while self._items and (len(self._items) >= 96 or
                                           self._bytes + len(body) > 8 * 1024 ** 2):
                        self._bytes -= len(self._items.popitem(last=False)[1])
                    self._items[key] = body
                    self._bytes += len(body)
            flight.set_result(body)
            return body
        except BaseException as exc:
            flight.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._pending[key]
