"""Opt-in semantic profiles for bounded offline indexing and scoped search."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from src.hybrid_search import fuse_windows
from src.stage10 import _encoder, _file_hash, _identity, _save_image
from src.visual_index import VisualIndex

SOURCES = ('frame', 'object', 'context', 'track')
CLASSES = {'person': 0, 'backpack': 24, 'handbag': 26, 'suitcase': 28,
           'bottle': 39, 'laptop': 63, 'cell phone': 67}


def profile_key(encoder_key, channel):
    return hashlib.sha256(f'phase4-v1:{channel}:{encoder_key}'.encode()).hexdigest()


def clipped_box(box, width, height, padding=0):
    left, top, right, bottom = box
    if not all(math.isfinite(x) for x in box) or left >= right or top >= bottom:
        raise ValueError('Invalid detection box')
    extra = padding * max(right-left, bottom-top)
    return (max(0, math.floor(left-extra)), max(0, math.floor(top-extra)),
            min(width, math.ceil(right+extra)), min(height, math.ceil(bottom+extra)))


def evidence_rows(report):
    """Choose one observed image per ByteTrack ID. Keep every detection independent."""
    frames = {}
    representatives = {}
    for entry in report.get('frames', []):
        frame = entry['frame']
        if type(frame) is not int or frame < 0 or frame in frames:
            raise ValueError('Invalid or duplicate evidence frame')
        frames[frame] = entry
        for row in entry['detections']:
            identity = row['tracks'].get('bytetrack')
            if identity and (identity not in representatives or
                             row['confidence'] > representatives[identity][1]['confidence']):
                representatives[identity] = (frame, row)
    return frames, representatives


def index_recording(video_id, *, analysis=None, every=2., limit=120, batch_size=8,
                    index=None, encoder=None, root=Path('outputs/stage10/images'),
                    expected_source_sha256=None):
    import cv2
    from PIL import Image

    if not 1 <= limit <= 300 or not 1 <= batch_size <= 16 or not math.isfinite(every) or every <= 0:
        raise ValueError('Invalid bounded sampling or batch size')
    index = index or VisualIndex()
    recording = index.recording(video_id)
    source = Path(recording['local_video_path'])
    digest = _file_hash(source)
    if expected_source_sha256 is not None and digest != expected_source_sha256:
        raise ValueError('Source checksum differs from the queued recording')
    report = {}
    report_hash = None
    if analysis:
        raw = Path(analysis).read_bytes()
        report_hash = hashlib.sha256(raw).hexdigest()
        report = json.loads(raw)
        if (report['source_sha256'], report['recording_id'], report['camera_id']) != (
                digest, video_id, recording['camera_id']):
            raise ValueError('Analysis does not belong to the registered recording')
    frames, representatives = evidence_rows(report)
    encoder = encoder or _encoder()
    identity = _identity(encoder)
    start = time.perf_counter()
    inserted = dict.fromkeys(SOURCES, 0)
    buffers = {channel: [] for channel in SOURCES}

    def flush(channel):
        batch = buffers[channel]
        if not batch:
            return
        with_images = [Image.open(row['image_path']) for row in batch]
        try:
            vectors = encoder.encode_images([image.convert('RGB') for image in with_images])
        finally:
            for image in with_images:
                image.close()
        if len(vectors) != len(batch):
            raise ValueError('Incorrect embedding batch size')
        inserted[channel] += index.store_samples(
            [dict(row, embedding=vector) for row, vector in zip(batch, vectors)],
            encoder_key=profile_key(identity, channel), embedding_model=encoder.model_id,
            preprocess_version=encoder.preprocess_description)
        batch.clear()

    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = count / fps if fps > 0 else 0
        if (not cap.isOpened() or fps <= 0 or count <= 0
                or abs(fps - recording['fps']) > 1e-4
                or abs(duration - recording['duration_seconds']) > max(.01, 1/fps)):
            raise ValueError('Registered CFR metadata does not match the source')
        stride = max(1, round(every * fps))
        full = set(range(0, count, stride)[:limit])
        for position, row in frames.items():
            if position >= count or not math.isclose(row['seconds'], position/fps, abs_tol=1e-5):
                raise ValueError('Analysis timestamp is outside the registered source')
        wanted = full | set(sorted(frames)[:limit])
        position_read = -1
        for position in sorted(wanted):
            while position_read < position:
                if not cap.grab():
                    raise ValueError(f'Source ended before frame {position}')
                position_read += 1
            ok, pixels = cap.retrieve()
            if not ok:
                raise ValueError(f'Cannot decode frame {position}')
            height, width = pixels.shape[:2]
            variants = [('frame', None, {})] if position in full else []
            rows = sorted(frames.get(position, {}).get('detections', []),
                          key=lambda row: -row['confidence'])[:12]
            for row in rows:
                if row['category'] not in CLASSES:
                    continue
                local = row['tracks'].get('bytetrack')
                provenance = dict(class_id=CLASSES[row['category']], category=row['category'],
                                  detector_confidence=row['confidence'], analysis_sha256=report_hash,
                                  weights_sha256=report.get('weights_sha256'))
                variants.extend((kind, clipped_box(row['box'], width, height, padding), provenance)
                                for kind, padding in [('object', 0), ('context', .2)])
                if local in representatives and representatives[local][1] is row:
                    variants.append(('track', clipped_box(row['box'], width, height),
                                     dict(provenance, local_track_id=local)))
            seen = set()
            for kind, box, provenance in variants:
                if (kind, box) in seen:
                    continue
                seen.add((kind, box))
                picture = pixels
                if box:
                    x, y, r, b = box
                    if x >= r or y >= b:
                        continue
                    picture = pixels[y:b, x:r]
                path, image_hash = _save_image(picture, Path(root)/digest)
                buffers[kind].append(dict(video_id=video_id, source_sha256=digest,
                    source_camera_id=recording['camera_id'], source_video_path=recording['local_video_path'],
                    source_duration_seconds=duration, source_fps=fps, frame_index=position,
                    timestamp_seconds=position/fps, variant='crop' if box else 'frame',
                    bbox_xyxy=box, image_sha256=image_hash, image_path=path,
                    crop_provenance=dict(provenance, semantic_source=kind)))
                if len(buffers[kind]) >= batch_size:
                    if _file_hash(source) != digest:
                        raise ValueError('Source changed during indexing')
                    flush(kind)
        if _file_hash(source) != digest:
            raise ValueError('Source changed during indexing')
        for channel in SOURCES:
            flush(channel)
    finally:
        cap.release()
    return dict(inserted=inserted, elapsed_seconds=time.perf_counter()-start,
                full_frames=len(full), full_sampling_complete=len(full)==len(range(0,count,stride)),
                recording_id=video_id, source_sha256=digest)


def search(query, *, sources, index=None, encoder=None, category=None, minimum=None,
           channel_minimums=None, offset=0, limit=10, **scope):
    if not sources or set(sources)-set(SOURCES) or len(sources)!=len(set(sources)):
        raise ValueError('Invalid semantic channels')
    encoder = encoder or _encoder()
    index = index or VisualIndex()
    vector = encoder.encode_text(query)
    identity = _identity(encoder)
    windows = {}
    raw = set()
    for channel in sources:
        floor = (channel_minimums or {}).get(channel)
        if minimum is not None:
            floor = minimum if floor is None else max(minimum, floor)
        filters = dict(scope)
        if category and channel != 'frame':
            filters['crop_class_ids'] = [CLASSES[category]]
        rows = index.search(vector, profile_key(identity, channel), limit=100,
                            variant='frame' if channel=='frame' else 'crop', **filters)
        groups = fuse_windows(rows, [], limit=100, start_seconds=scope.get('start_seconds'),
                              end_seconds=scope.get('end_seconds'))
        rank = 0
        for row in groups:
            key = tuple(row[k] for k in ('video_id','camera_id','source_sha256','start_seconds'))
            raw.add(key)
            explanation = row['channels']['visual']
            if floor is not None and explanation['best_similarity'] < floor:
                continue
            rank += 1
            hit = windows.setdefault(key, dict(row, channels={}, rrf_score=0.))
            contribution = 1/(60+rank)
            hit['rrf_score'] += contribution
            hit['channels'][channel] = dict(explanation, rank=rank, rrf_contribution=contribution)
    ranked = sorted(windows.values(), key=lambda r: (-r['rrf_score'],r['camera_id'],
                    r['video_id'],r['source_sha256'],r['start_seconds']))
    return dict(results=ranked[offset:offset+limit], total=len(ranked), raw_total=len(raw))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video_id')
    parser.add_argument('--analysis', type=Path)
    parser.add_argument('--every', type=float, default=2.)
    parser.add_argument('--max-frames', type=int, default=120)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--schema', default='public')
    args = parser.parse_args()
    print(json.dumps(index_recording(args.video_id, analysis=args.analysis, every=args.every,
                     limit=args.max_frames, batch_size=args.batch_size, index=VisualIndex(schema=args.schema)),indent=2))
