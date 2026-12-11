"""Frozen production crop evidence, using the Stage 13 detector settings."""
from functools import lru_cache, partial
from pathlib import Path
import re

from src.pg_config import ROOT

REVISION = 'g507-yolo11n-openclip-v1'
CUTOFF = 0.23201112556391246
ENCODER_KEY = '370d48862a574ed7ea4a35f8e4c6987dcd718afb14d9e7301beeb9feaea8a042'
WEIGHTS_SHA256 = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'


def crop_query_classes(query):
    """Route explicit, single-category object queries to matching crop labels."""
    families = (
        (28, r'\b(?:suitcases?|luggage)\b'),
        (63, r'\b(?:laptops?|notebook computers?)\b'),
        (67, r'\b(?:cell ?phones?|smartphones?|mobile phones?|phones?)\b'),
    )
    matches = tuple(class_id for class_id, pattern in families if re.search(pattern, query, re.I))
    ambiguous = re.search(r'\b(?:or|and|without|no|not)\b|\blaptop\s+(?:bag|case|sleeve)\b', query, re.I)
    return matches if len(matches) == 1 and matches[0] in (28,63) and not ambiguous else None


def search_options(store, args, query=''):
    """Use one ranking mode across the complete authorized search scope."""
    if not args['visual_weight'] or not hasattr(store, 'crop_search_setting'):
        return {}
    scope = {key: args[key] for key in ('camera_ids','camera_id','video_id') if key in args}
    if store.crop_search_setting() and store.has_crop_scope(REVISION, ENCODER_KEY, **scope):
        options = dict(variant='crop', crop_revision=REVISION, text_weight=0,
                       min_visual_similarity=CUTOFF, min_text_similarity=None)
        if classes := crop_query_classes(query):
            options['crop_class_ids'] = classes
        return options
    return dict(exclude_versioned_crops=True)


@lru_cache(maxsize=1)
def detector():
    from importlib.metadata import version
    from ultralytics import YOLO
    from src.stage10 import _file_hash
    weights = ROOT / 'scene-search-prototype/yolo11n.pt'
    if not weights.exists():
        weights = ROOT / 'models/yolo11n.pt'  # Same SHA-256 check below
    if version('ultralytics') != '8.4.202' or _file_hash(weights) != WEIGHTS_SHA256:
        raise ValueError('Detector package or weights differ from the verified crop configuration')
    return YOLO(str(weights))


def proposals(pixels, *, device=None):
    import torch
    from src.stage13_crops import SETTINGS, select_crops
    model = detector()
    result = model.predict(pixels, imgsz=SETTINGS['imgsz'], conf=SETTINGS['conf'],
                           iou=SETTINGS['iou'], classes=SETTINGS['classes'],
                           device=device if device is not None else (0 if torch.cuda.is_available() else 'cpu'), verbose=False)[0]
    raw = [dict(class_id=int(cls), class_name=model.names[int(cls)],
                confidence=float(conf), bbox=box.tolist())
           for box, conf, cls in zip(result.boxes.xyxy.cpu(), result.boxes.conf.cpu(),
                                     result.boxes.cls.cpu())]
    height, width = pixels.shape[:2]
    return select_crops(raw, width, height)


def index_crops(video_id, source_hash, max_frames, *, index=None, output_root=Path('outputs/stage10'),
                encoder=None, device=None):
    from src.stage10 import _encoder, _identity, index_recording
    encoder = encoder or _encoder()
    if _identity(encoder) != ENCODER_KEY:
        raise ValueError('Visual encoder differs from the verified crop configuration')
    return index_recording(video_id, every_seconds=2, max_frames=max_frames, batch_size=2,
                           output_root=output_root, encoder=encoder, index=index,
                           expected_source_sha256=source_hash, crop_detector=partial(proposals, device=device),
                           crop_revision=REVISION)
