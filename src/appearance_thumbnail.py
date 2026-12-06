"""Derive an image from the exact stored representative frame of a verified source."""
import math
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory


def representative_jpeg(snapshot, observation):
    import cv2

    if not isinstance(observation, dict):
        raise ValueError('Missing representative observation')
    frame = observation.get('frame')
    seconds = observation.get('seconds')
    box = observation.get('box')
    if type(frame) is not int or frame < 0 or type(seconds) not in (float, int) or not math.isfinite(seconds):
        raise ValueError('Invalid representative time')
    if (not isinstance(box, list) or len(box) != 4 or
            any(type(edge) not in (float, int) or not math.isfinite(edge) for edge in box)):
        raise ValueError('Invalid representative box')
    with TemporaryDirectory(prefix='jt-appearance-') as directory:
        source = Path(directory) / 'recording.mp4'
        with source.open('wb') as file:
            copyfileobj(snapshot, file)
        video = cv2.VideoCapture(str(source))
        try:
            fps = video.get(cv2.CAP_PROP_FPS)
            count = video.get(cv2.CAP_PROP_FRAME_COUNT)
            if (not video.isOpened() or not math.isfinite(fps) or fps <= 0 or
                    frame >= count or abs(seconds - frame / fps) > .001):
                raise ValueError('Representative time does not match the verified media')
            if not video.set(cv2.CAP_PROP_POS_FRAMES, frame) or video.get(cv2.CAP_PROP_POS_FRAMES) != frame:
                raise ValueError('Cannot seek the exact representative frame')
            ok, image = video.read()
            if not ok or video.get(cv2.CAP_PROP_POS_FRAMES) != frame + 1:
                raise ValueError('Cannot decode the exact representative frame')
        except cv2.error as exc:
            raise ValueError('Cannot decode representative image') from exc
        finally:
            video.release()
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
