"""Isolated, bounded portable-object detection and tracker comparison."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

CLASSES = {0: 'person', 24: 'backpack', 26: 'handbag', 28: 'suitcase',
           39: 'bottle', 63: 'laptop', 67: 'cell phone'}


def take_sample(index, source_fps, sample_fps):
    return index == 0 or int(index * sample_fps / source_fps) > int((index - 1) * sample_fps / source_fps)


def run(video, weights, output, camera, recording, rate, seconds, device, imgsz=640, *, require_complete=False, max_pixels=None, write_crops=True, detector=None, compare_trackers=True, shared_frames=None, batch_size=1, diagnostic=False):
    import cv2
    import numpy as np
    import psutil
    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker

    if not 0 < seconds <= 300 or rate not in (5, 10):
        raise ValueError('Use 5 or 10 FPS and a duration of up to 300 seconds')
    if batch_size not in (1, 4, 8, 16):
        raise ValueError('Unsupported detector batch size')
    if not weights.is_file():
        raise ValueError('Provide existing local weights')
    model = detector if detector is not None else YOLO(str(weights))
    if any(model.names.get(i) != label for i, label in CLASSES.items()):
        raise ValueError('Weights do not expose the expected portable object classes')
    root = Path(ultralytics.__file__).parent / 'cfg' / 'trackers'
    tracker_types = {'bytetrack': BYTETracker}
    if compare_trackers:
        tracker_types['botsort'] = BOTSORT
    settings = {name: yaml.safe_load((root / (name + '.yaml')).read_text())
                for name in tracker_types}
    tracker_started = time.perf_counter()
    trackers = {name: cls(SimpleNamespace(**settings[name]))
                for name, cls in tracker_types.items()}
    tracker_setup_seconds = time.perf_counter() - tracker_started
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    elif write_crops:
        raise ValueError('Crop artifacts require an output directory')
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError('Cannot read video or frame rate')
    source_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (max_pixels is not None and (min(width, height) <= 0 or width * height > max_pixels)
            or require_complete and (source_count <= 0 or abs(source_count / fps - seconds) > max(.01, 1 / fps))):
        capture.release()
        raise ValueError('Recording dimensions or frame count exceed the verified segment bounds')
    sums = dict.fromkeys(trackers, 0.)
    tracks = {name: {} for name in trackers}
    frames = []
    process = psutil.Process()
    started = time.perf_counter()
    cpu = sum(process.cpu_times()[:2])
    peak_ram = 0
    inference = decode_seconds = 0.
    samples = dict(sample_count=0, paired_predict_wall_seconds=0., cuda_forward_event_seconds=0.,
                   caller_cpu_seconds=0.)
    if device != 'cpu':
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(int(device))
    def process_batch(batch):
        nonlocal inference, peak_ram
        images = [frame for _, frame in batch]
        handles = []
        backend = getattr(getattr(model, 'predictor', None), 'model', None) if diagnostic else None
        if backend is not None and device != 'cpu' and len(frames) % 10 == 0:
            with torch.cuda.device(int(device)):
                events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            handles = [backend.register_forward_pre_hook(lambda *_: events[0].record()),
                       backend.register_forward_hook(lambda *_: events[1].record())]
            cpu_before = time.thread_time()
        before = time.perf_counter()
        try:
            results = model.predict(images[0] if batch_size == 1 else images,
                                    classes=list(CLASSES), imgsz=imgsz, conf=.1,
                                    device=device, verbose=False, max_det=100)
            detections = [result.boxes.cpu().numpy() for result in results]
        finally:
            for handle in handles:
                handle.remove()
        elapsed_predict = time.perf_counter() - before
        inference += elapsed_predict
        if handles and events[0].cuda_event and events[1].cuda_event and events[1].query():
            samples['sample_count'] += 1
            samples['paired_predict_wall_seconds'] += elapsed_predict
            samples['cuda_forward_event_seconds'] += events[0].elapsed_time(events[1])/1000
            samples['caller_cpu_seconds'] += time.thread_time() - cpu_before
        if len(detections) != len(batch):
            raise ValueError('Detector returned an incorrect batch length')
        for (index, frame), boxes in zip(batch, detections):
            observe(index, frame, boxes)

    def observe(index, frame, boxes):
        nonlocal peak_ram
        timestamp = index / fps
        rows = []
        for box, score, category in zip(boxes.xyxy, boxes.conf, boxes.cls):
            rows.append(dict(box=box.tolist(), confidence=float(score), category=CLASSES[int(category)],
                             tracks={}))
        for name, tracker in trackers.items():
            before = time.perf_counter()
            matched = tracker.update(boxes, frame)
            sums[name] += time.perf_counter() - before
            for x1, y1, x2, y2, track, score, category, detection in matched:
                track_id = f'{name}-{int(track)}-{int(category)}'
                row = rows[int(detection)]
                row['tracks'][name] = track_id
                meta = tracks[name].setdefault(track_id, dict(category=row['category'],
                    start=timestamp, end=timestamp, trajectory=[], gaps=0, confidence=-1))
                if meta['trajectory'] and meta['trajectory'][-1][0] != len(frames)-1:
                    meta['gaps'] += 1
                meta['trajectory'].append([len(frames), timestamp, float(x1+x2)/2, float(y1+y2)/2])
                meta['end'] = timestamp
                if write_crops and row['confidence'] > meta['confidence']:
                    left, top, right, bottom = map(int, row['box'])
                    crop = frame[max(0,top):bottom, max(0,left):right]
                    if crop.size and cv2.imwrite(str(output / (track_id + '.jpg')), crop):
                        meta.update(confidence=row['confidence'], crop=track_id+'.jpg')
        peak_ram = max(peak_ram, process.memory_info().rss)
        frames.append(dict(frame=index, seconds=timestamp, detections=rows))

    pending = []
    try:
        for index in range(source_count if require_complete else int(seconds * fps)):
            decode_started = time.perf_counter()
            grabbed = capture.grab()
            decode_seconds += time.perf_counter() - decode_started
            if not grabbed:
                if require_complete:
                    raise ValueError('Recording ended before its declared final frame')
                break
            tracked = take_sample(index, fps, rate)
            shared = shared_frames is not None and shared_frames.wants(index, fps)
            if not (tracked or shared):
                continue
            decode_started = time.perf_counter()
            ok, frame = capture.retrieve()
            decode_seconds += time.perf_counter() - decode_started
            if not ok:
                raise ValueError(f'Could not decode frame {index}')
            if shared:
                shared_frames.add(index, frame, fps, source_count)
            if tracked:
                pending.append((index, frame))
                if len(pending) == batch_size:
                    process_batch(pending)
                    pending.clear()
        if pending:
            process_batch(pending)
    finally:
        capture.release()
    elapsed = time.perf_counter() - started
    for collection in tracks.values():
        for meta in collection.values():
            meta['state'] = 'interrupted_observations' if meta['gaps'] else 'observed'
            meta['ending'] = 'sample_boundary' if meta['trajectory'][-1][0] == len(frames)-1 else 'uncertain'
    with weights.open('rb') as stream:
        weights_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    with video.open('rb') as stream:
        video_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    report = dict(camera_id=camera, recording_id=recording, source_sha256=video_hash,
                  weights_sha256=weights_hash, version=ultralytics.__version__, settings=settings,
                  sample_fps=rate, source_fps=fps, timing='frame_index_over_fps_CFR_only',
                  detector=dict(imgsz=imgsz, confidence=.1, max_det=100, device=device),
                  frames=frames, tracks=tracks, source_frame_count=source_count, tracker_seconds=sums, elapsed=elapsed,
                  inference_seconds=inference, cpu_seconds=sum(process.cpu_times()[:2])-cpu,
                  peak_sampled_rss=peak_ram, decode_seconds=decode_seconds,tracker_setup_seconds=tracker_setup_seconds,
                  gpu_allocated_peak=torch.cuda.max_memory_allocated(int(device))
                  if device != 'cpu' else None)
    if diagnostic:
        report['detector_diagnostics'] = samples
    if output is not None:
        temporary = output / 'analysis.tmp'
        temporary.write_text(json.dumps(report), encoding='utf-8')
        temporary.replace(output / 'analysis.json')
    print(json.dumps(dict(frames=len(frames), tracks={k:len(v) for k,v in tracks.items()},
                          tracker_seconds=sums, elapsed=elapsed, ram=peak_ram,
                          gpu=report['gpu_allocated_peak'])))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, default=Path('scene-search-prototype/yolo11n.pt'))
    parser.add_argument('--camera', required=True)
    parser.add_argument('--recording', required=True)
    parser.add_argument('--rate', type=int, choices=(5, 10), default=5)
    parser.add_argument('--seconds', type=float, default=40)
    parser.add_argument('--device', choices=('cpu', '0'), default='cpu')
    parser.add_argument('--imgsz', type=int, choices=(640, 960), default=640)
    parser.add_argument('--compare-trackers', action='store_true', help='Include the offline BoT-SORT comparison')
    args = parser.parse_args()
    run(args.video, args.weights, args.output, args.camera, args.recording,
        args.rate, args.seconds, args.device, args.imgsz, compare_trackers=args.compare_trackers)


if __name__ == '__main__':
    main()
