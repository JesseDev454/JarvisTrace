"""Score the manually reviewed frames in an offline Phase 3 report."""
import argparse
import hashlib
import json
from pathlib import Path


def iou(a, b):
    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - overlap
    return overlap / union if union else 0


def evaluate(labels, report, confidence):
    frames = {round(frame['seconds'], 6): frame for frame in report['frames']}
    pairs = [(frame, frames[round(frame['seconds'], 6)]) for frame in labels['frames']]
    result = {}
    for category in labels['classes']:
        truth = {(idx, obj[0]): obj[2] for idx, (frame, _) in enumerate(pairs)
                 for obj in frame['objects'] if obj[1] == category}
        detections = [(row['confidence'], idx, row) for idx, (_, frame) in enumerate(pairs)
                      for row in frame['detections'] if row['category'] == category]
        detections.sort(key=lambda item: -item[0])
        matched = set()
        selected = []
        precision_points = []
        for rank, (score, idx, row) in enumerate(detections, 1):
            overlap, key = max(((iou(row['box'], box), key) for key, box in truth.items()
                                if key[0] == idx and key not in matched), default=(0, None))
            hit = overlap >= .5
            if hit:
                matched.add(key)
                precision_points.append((len(matched) / len(truth), len(matched) / rank))
            if score >= confidence:
                selected.append((row, key if hit else None))
        tp = sum(key is not None for _, key in selected)
        precision = tp / len(selected) if selected else 0
        recall = tp / len(truth) if truth else 0
        tracker_metrics = {}
        for name in report['tracks']:
            matches = sorted((key, row['tracks'].get(name)) for row, key in selected if key is not None)
            previous = {}
            switches = 0
            for (_, identity), track in matches:
                if track and identity in previous and track != previous[identity]:
                    switches += 1
                if track:
                    previous[identity] = track
            tracker_metrics[name] = dict(assigned=sum(bool(track) for _, track in matches),
                                         sampled_id_changes=switches)
        result[category] = dict(precision=precision, recall=recall, tp=tp,
                                fp=len(selected)-tp, fn=len(truth)-tp,
                                f1=2*precision*recall/(precision+recall) if precision+recall else 0,
                                ap50=sum(max((p for r, p in precision_points if r >= i/100), default=0)
                                         for i in range(101))/101 if truth else None,
                                trackers=tracker_metrics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--confidence', type=float, default=.25)
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text(encoding='utf-8-sig'))
    report = json.loads(args.report.read_text(encoding='utf-8'))
    with Path(labels['source']).open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != report['source_sha256']:
            parser.error('Source checksum differs from the tracked recording')
    print(json.dumps(evaluate(labels, report, args.confidence), indent=2))


if __name__ == '__main__':
    main()
