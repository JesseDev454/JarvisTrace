"""Read-only audit of a Phase 3 report and its local evidence files."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def audit(source, report_path):
    report = json.loads(report_path.read_text(encoding='utf-8'))
    with source.open('rb') as data:
        if hashlib.file_digest(data, 'sha256').hexdigest() != report['source_sha256']:
            raise ValueError('Source checksum mismatch')
    frames = report['frames']
    prior = -1
    for frame in frames:
        index = frame['frame']
        if index <= prior or not math.isclose(frame['seconds'], index / report['source_fps']):
            raise ValueError('Invalid recording-relative frame timestamp')
        prior = index
        for row in frame['detections']:
            x1, y1, x2, y2 = row['box']
            if not all(map(math.isfinite, (x1, y1, x2, y2))) or x1 >= x2 or y1 >= y2:
                raise ValueError('Invalid box')
            for tracker, identity in row['tracks'].items():
                if identity not in report['tracks'][tracker]:
                    raise ValueError('Unresolved local track')
    crop_hashes = {}
    for tracker, entries in report['tracks'].items():
        for identity, track in entries.items():
            points = track['trajectory']
            if points[0][1] != track['start'] or points[-1][1] != track['end']:
                raise ValueError('Track interval differs from observations')
            for index, seconds, x, y in points:
                if frames[index]['seconds'] != seconds or not all(map(math.isfinite, (x, y))):
                    raise ValueError('Invalid trajectory point')
                if not any(row['tracks'].get(tracker) == identity for row in frames[index]['detections']):
                    raise ValueError('Trajectory point lacks a matching local observation')
            if name := track.get('crop'):
                if Path(name).name != name:
                    raise ValueError('Crop outside analysis directory')
                file = report_path.parent / name
                if file.is_symlink() or file.stat().st_size == 0:
                    raise ValueError('Unusable crop')
                with file.open('rb') as data:
                    crop_hashes[name] = hashlib.file_digest(data, 'sha256').hexdigest()
    return {'frames': len(frames), 'frames_without_detections': sum(not x['detections'] for x in frames),
            'detections_without_tracks': sum(not row['tracks'] for x in frames for row in x['detections']),
            'tracks': {name: len(items) for name, items in report['tracks'].items()}, 'crops': crop_hashes}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.report), indent=2))
