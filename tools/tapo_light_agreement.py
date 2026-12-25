"""Offline research only. One finalized CFR recording per index. No persistent media cache."""
from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import math

import cv2
import numpy as np


def overlap(a, b):
    x, y, u, v = a
    X, Y, U, V = b
    inter = max(0, min(u, U)-max(x, X))*max(0, min(v, V)-max(y, Y))
    return inter / max(1, (u-x)*(v-y)+(U-X)*(V-Y)-inter)


@dataclass
class Candidate:
    confidence: float
    frame: int
    seconds: float
    box: tuple
    agreement: float = 0.
    crop: np.ndarray | None = field(default=None, repr=False)


@dataclass
class Clip:
    camera: str
    video: str
    digest: str
    prompts: tuple
    best: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)


def checked_frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps, total = cap.get(5), int(cap.get(7))
        if not cap.isOpened() or not 1 <= fps <= 120 or total <= 0:
            raise ValueError("Missing timing metadata")
        for i in range(total):
            if not cap.grab():
                raise ValueError("Incomplete video")
            if i % round(fps):
                continue
            ok, bgr = cap.retrieve()
            t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not ok or not math.isfinite(t) or abs(t-i/fps) >= .05:
                raise ValueError("Unverified presentation time")
            yield i, round(t, 3), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if cap.grab():
            raise ValueError("Unexpected extra frames")
    finally:
        cap.release()


def detect(model, rgb, prompts):
    h, w = rgb.shape[:2]
    for item in model.detect(rgb, list(prompts), .18):
        label = item.label.lower().strip()
        if label not in prompts or not math.isfinite(item.confidence):
            continue
        x,y,u,v = (max(0, min(round(p), lim)) for p,lim in zip(item.bbox_xyxy,(w,h,w,h)))
        if x < u and y < v:
            yield label, round(item.confidence, 6), (x,y,u,v)


def build(clip, frames, primary, secondary, *, dense=False, max_bytes=128 << 20):
    """Dense control runs both detectors everywhere. Selective only revisits winning frames."""
    if clip.best or clip.stats or not 1 <= len(clip.prompts) <= 32:
        raise ValueError("Require a fresh bounded clip")
    winners, retained, predictions = {}, {}, {}
    n = calls = peak = 0
    for i,t,rgb in frames:
        n += 1
        for label, score, box in detect(primary, rgb, clip.prompts):
            if label not in winners or score > winners[label].confidence:
                winners[label] = Candidate(score, i, t, box)
        needed = {a.frame for a in winners.values()}
        retained = {k:v for k,v in retained.items() if k in needed}
        if dense:
            predictions = {k:v for k,v in predictions.items() if k in needed}
            boxes = list(detect(secondary, rgb, clip.prompts))
            calls += 1
            if i in needed:
                predictions[i] = boxes
        if i in needed:
            retained[i] = rgb
        peak = max(peak, sum(x.nbytes for x in retained.values()))
        if peak > max_bytes:
            raise MemoryError("Frame budget exceeded")
    if not n:
        raise ValueError("Empty recording")
    for i, rgb in retained.items():
        if not dense:
            predictions[i] = list(detect(secondary, rgb, clip.prompts))
            calls += 1
    used = 0
    for label, a in winners.items():
        a.agreement = max((overlap(a.box,b) for cat,_,b in predictions[a.frame] if cat==label),default=0.)
        if dense or a.agreement >= .50:
            x,y,u,v = a.box
            used += (u-x)*(v-y)*3
            if used > max_bytes:
                raise MemoryError("Crop budget exceeded")
            a.crop = retained[a.frame][y:v,x:u].copy()
            a.crop.flags.writeable = False
    clip.best = winners
    clip.stats = dict(frames=n,secondary=calls,peak_frame_bytes=peak,crop_bytes=used)
    return clip


def index(path, camera, video, digest, prompts, *models, **kw):
    path = Path(path)
    before = path.stat()
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576), b''):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError("Source hash mismatch")
    clip = build(Clip(camera,video,digest,tuple(prompts)),checked_frames(path),*models,**kw)
    if before.st_mtime_ns != path.stat().st_mtime_ns or before.st_size != path.stat().st_size:
        raise ValueError("Recording changed")
    return clip


class Verifier:
    """Single-user in-memory LRU. Camera/video permission checked before any reuse."""
    def __init__(self, model, capacity=256):
        if capacity < 1:
            raise ValueError("Invalid cache capacity")
        self.model, self.capacity, self.cache = model, capacity, OrderedDict()

    def check(self, clip, category, query, *, allowed, dense=False, reuse=True):
        if (clip.camera, clip.video) not in allowed:
            raise PermissionError("Outside scope")
        if category not in clip.prompts or not query.strip():
            raise ValueError("Unsupported or missing prompt")
        t0 = perf_counter()
        a = clip.best.get(category)
        hit, score = False, None
        if a and (dense or a.agreement >= .5):
            if a.crop is None:
                raise ValueError("Missing crop")
            key = (self.model.model_id,clip.camera,clip.video,clip.digest,clip.prompts,
                   category,query,a.frame,a.box,sha256(a.crop).digest())
            hit = reuse and key in self.cache
            if hit:
                score = self.cache[key]
                self.cache.move_to_end(key)
            else:
                score = float(self.model.score(query,[a.crop])[0])
                if not math.isfinite(score):
                    raise ValueError("Nonfinite verification score")
                if reuse:
                    self.cache[key] = score
                    if len(self.cache)>self.capacity:
                        self.cache.popitem(last=False)
        return dict(t=a.seconds if a else None,box=a.box if a else None,
                    overlap=a.agreement if a else None,score=score,
                    accept=bool(a and a.agreement>=.5 and score is not None and score>.5),
                    cached=hit,called=score is not None and not hit,seconds=perf_counter()-t0)
