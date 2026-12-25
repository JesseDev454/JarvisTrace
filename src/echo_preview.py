"""Opt-in ECHO preview detections. No search, tracking or database writes."""
from collections import OrderedDict
import math
from pathlib import Path
import re
from tempfile import TemporaryFile
from threading import Lock

from src.playback_timing import _decode, decoded_pts, materialized_source


class Busy(Exception):
    pass


def corroborate(frames):
    """Require a unique strong detection and adjacent support on that same class."""
    def supported(box, other):
        x, y, r, b = box
        u, v, s, t = other
        inter = max(0, min(r, s)-max(x, u))*max(0, min(b, t)-max(y, v))
        return inter > .4*((r-x)*(b-y)+(s-u)*(t-v)-inter)

    result = []
    for i, (seconds, groups) in enumerate(frames):
        for category, hits in groups.items():
            if len(hits) != 1 or hits[0][0] < .50:
                continue
            box = hits[0][1]
            for j in (i-1, i+1):
                if not 0 <= j < len(frames):
                    continue
                when, near = frames[j]
                others = near.get(category, [])
                if (0 < abs(when-seconds) <= .12 and len(others) == 1 and
                        others[0][0] >= .50 and supported(box, others[0][1])):
                    result.append(dict(seconds=seconds, category=category, box=box))
                    break
    return result


class PreviewDetector:
    def __init__(self, weights, device='cpu'):
        self.device = device
        self.weights = Path(weights)
        self.model = None
        self.lock = Lock()
        self.cache = OrderedDict()

    def window(self, key, snapshot, start, end):
        if not self.lock.acquire(timeout=.25):
            raise Busy()
        try:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            with snapshot() as stream, materialized_source(stream) as path:
                result = self.detect(path, start, end)
            self.cache[key] = result
            if len(self.cache) > 32:
                self.cache.popitem(last=False)
            return result
        finally:
            self.lock.release()

    def detect(self, path, start, end):
        import numpy as np
        if self.model is None:
            if not self.weights.is_file():
                raise ValueError('Missing local detector')
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights.resolve()), task='detect')
        # Trim on the original presentation clock. No frame-rate conversion.
        # Bound output to 128 frames and keep raw pixels off the Python heap.
        with TemporaryFile() as log, TemporaryFile() as raw:
            _decode(path, f'trim=start={start}:end={end},showinfo=checksum=0,'
                    'scale=960:544:force_original_aspect_ratio=decrease:flags=bicubic,'
                    'pad=960:544:(ow-iw)/2:(oh-ih)/2:color=0x727272', 128, ['-threads','1','-pix_fmt','bgr24','-f','rawvideo','pipe:1'],
                    log, sink=raw)
            log.seek(0)
            lines = log.readlines()
            sizes = {m.groups() for line in lines if b'showinfo' in line
                     and (m := re.search(rb'\bs:(\d+)x(\d+)\b', line))}
            if len(sizes) != 1:
                raise ValueError('Missing or changing dimensions')
            width, height = map(int, sizes.pop())
            scale = min(960 / width, 544 / height)
            sx, sy = round(width*scale)/width, round(height*scale)/height
            dx, dy = (960-round(width*sx))//2, (544-round(height*sy))//2
            raw.seek(0)
            rows = []
            for index, seconds in decoded_pts(lines):
                pixels = raw.read(544*960*3)
                if not pixels:
                    break
                if index != len(rows) or not start <= seconds < end or (rows and seconds <= rows[-1][0]):
                    raise ValueError('Invalid frame timing')
                image = np.frombuffer(pixels, dtype=np.uint8).reshape(544,960,3)
                # Run only on the explicitly configured review device.
                prediction = self.model.predict(image, device=self.device, imgsz=960, conf=.30,
                                                verbose=False, max_det=40)[0]
                groups = {}
                for x,y,r,b,score,cls in prediction.boxes.data.tolist():
                    x, y, r, b = max(0,x-dx), max(0,y-dy), min(width*sx,r-dx), min(height*sy,b-dy)
                    if not all(map(math.isfinite, (x,y,r,b,score))) or not (
                            0 <= x < r <= width*sx+1 and 0 <= y < b <= height*sy+1):
                        continue
                    box = [x/sx, y/sy, min(width,r/sx), min(height,b/sy)]
                    groups.setdefault(prediction.names[int(cls)], []).append((score, box))
                rows.append((seconds, groups))
            if raw.read(1) or not rows:
                raise ValueError('Frame count mismatch')
            return dict(width=width, height=height, observations=corroborate(rows))
