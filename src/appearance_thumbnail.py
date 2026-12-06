"""Derive an image from the exact stored representative frame of a verified source."""
import math

from src.playback_timing import representative_frame


def representative_jpeg(snapshot, observation):
    import cv2

    if not isinstance(observation, dict):
        raise ValueError('Missing representative observation')
    box = observation.get('box')
    if (not isinstance(box, list) or len(box) != 4 or
            any(type(edge) not in (float, int) or not math.isfinite(edge) for edge in box)):
        raise ValueError('Invalid representative box')
    import numpy as np

    raw = representative_frame(snapshot, observation)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Cannot decode representative image')
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('Representative box exceeds the media bounds')
    crop = image[math.floor(y1):math.ceil(y2), math.floor(x1):math.ceil(x2)]
    scale = min(1., 320 / max(crop.shape[:2]))
    if scale < 1:
        crop = cv2.resize(crop, (max(1,round(crop.shape[1]*scale)), max(1,round(crop.shape[0]*scale))),
                          interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise ValueError('Cannot encode representative image')
    return encoded.tobytes()
