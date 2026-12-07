"""Instrument two preserved finalized segments in the disposable Stage 8.4 DB."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from unittest.mock import patch

import cv2
import psutil
import torch

from src import continuous_segments, phase3_tracking, playback_timing, protected_derivatives, stage10, stage12_ingest
from src.clip_encoder import OpenCLIPEmbedder
from src.phase5_movement import analyze
from src.stage12_worker import process_next
from src.stage12_workspace import PostgresWorkspaceStore
from src.visual_index import VisualIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--trial', choices=('diagnostic', 'diagnostic-repeat'), default='diagnostic')
    parser.add_argument('--camera', choices=('stage84-a', 'stage84-b'))
    args = parser.parse_args()
    if os.environ.get('DB_NAME') != 'stage84low' or os.environ.get('DB_PORT') != '16484':
        parser.error('Use the disposable Stage 8.4 profiling database')
    lab = args.lab.resolve(strict=True)
    run = lab / args.trial
    run.mkdir()
    output = lab.parent / 'review' / (args.trial + '.json')
    manifest = json.loads((lab.parent/'review/ambient/segment-manifest.json').read_text())
    sources = [next(row for row in manifest if row['camera'] == camera
                    and row['job'] and not row['job']['seed'] and row['stream']['nb_read_packets'] == '1440')
               for camera in ('stage84-a', 'stage84-b') if not args.camera or camera == args.camera]
    store = PostgresWorkspaceStore()
    processor = continuous_segments.SegmentProcessor(args.weights, run/'index', '0')
    samples = []
    stages = defaultdict(list)
    parents = []
    media_invocations = []
    process = psutil.Process()
    hardware = []

    def sample_system(label):
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                       '--format=csv,noheader,nounits'], text=True).strip()
        hardware.append(dict(label=label, gpu_used_mib=gpu.split(',')[0].strip(),
                             gpu_utilization_percent=gpu.split(',')[1].strip(),
                             system_cpu_percent=psutil.cpu_percent(interval=.25),
                             system_available_ram=psutil.virtual_memory().available,
                             profile_rss=process.memory_info().rss,
                             other_project_processes=sorted({p.info['name'] for p in psutil.process_iter(['name'])
                                if p.info['name'] and any(x in p.info['name'].lower()
                                    for x in ('blender','studiomcp','ffmpeg','codex'))})))

    @contextmanager
    def measure(name):
        stack_key = '/'.join((*parents, name))
        parents.append(name)
        start = time.perf_counter()
        try:
            yield
        finally:
            stages[stack_key].append(time.perf_counter() - start)
            parents.pop()

    def wrap(stack, owner, attr, name, *, sync=False):
        original = getattr(owner, attr)
        def timed(*args, **kwargs):
            if sync:
                torch.cuda.synchronize()
            with measure(name):
                result = original(*args, **kwargs)
                if sync:
                    torch.cuda.synchronize()
                return result
        stack.enter_context(patch.object(owner, attr, timed))

    class Capture:
        def __init__(self, *args, **kwargs):
            with measure('VideoCapture open'):
                self.capture = original_capture(*args, **kwargs)
        def __getattr__(self, name):
            return getattr(self.capture, name)
        def grab(self):
            with measure('grab decode'):
                return self.capture.grab()
        def retrieve(self):
            with measure('sampled pixel retrieval'):
                return self.capture.retrieve()

    original_capture = cv2.VideoCapture
    original_run = subprocess.run
    original_digest = hashlib.file_digest
    original_dir = tempfile.TemporaryDirectory

    def timed_run(command, *args, **kwargs):
        program = Path(command[0]).stem.lower() if isinstance(command, list) else ''
        if program not in {'ffmpeg','ffprobe'}:
            return original_run(command, *args, **kwargs)
        filter_name = command[command.index('-vf')+1].split('=')[0] if '-vf' in command else 'metadata'
        begin = time.perf_counter()
        try:
            return original_run(command, *args, **kwargs)
        finally:
            media_invocations.append(dict(stage='/'.join(parents), program=program, operation=filter_name,
                                           seconds=time.perf_counter()-begin))

    def file_digest(stream, *args, **kwargs):
        suffix = Path(str(getattr(stream,'name',''))).suffix.lower()
        with measure('SHA256 recording read' if suffix == '.mp4' else 'SHA256 other file read'):
            return original_digest(stream,*args,**kwargs)

    @contextmanager
    def temp_directory(*args, **kwargs):
        with measure('create scratch directory'):
            directory = original_dir(*args, **kwargs)
        try:
            yield directory.name
        finally:
            with measure('remove scratch directory'):
                directory.cleanup()

    def summary():
        return {key: dict(count=len(values), seconds=sum(values), first_seconds=values[0],
                          max_seconds=max(values)) for key,values in sorted(stages.items())}

    def report():
        output.write_text(json.dumps(dict(samples=samples, resources=hardware), indent=2, default=str),encoding='utf8')

    sample_system('before JarvisTrace profiling')
    with continuous_segments.workstation_slot(), ExitStack() as stack:
        for owner, attr, name in (
            (phase3_tracking, 'run', 'tracking workflow'),
            (stage10, 'index_recording', 'index workflow'),
            (stage10, '_save_image', 'encode and save indexed PNG'),
            (stage12_ingest, 'inspect_mp4', 'ingest stream and CFR verification'),
            (stage12_ingest, 'store_upload', 'copy hash verify publish media'),
            (playback_timing, 'verify_observation_times', 'observation PTS verification'),
            (playback_timing, 'copyfileobj', 'materialize verification copy'),
            (protected_derivatives, 'generate', 'derivative workflow'),
            (protected_derivatives, 'encode_image', 'derivative WebP encode'),
            (protected_derivatives, 'replace', 'derivative DB replace'),
            (VisualIndex, 'store_samples', 'embedding DB batch'),
            (PostgresWorkspaceStore, 'finish_job', 'fenced status and observations'),
            (PostgresWorkspaceStore, 'enqueue_recording', 'receipt and durable queue write'),
            (PostgresWorkspaceStore, 'claim_job', 'claim query'),
            (phase3_tracking, 'take_sample', 'evaluate sample cadence'),
        ):
            wrap(stack, owner, attr, name)
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker
        wrap(stack, YOLO, '__init__', 'YOLO constructor')
        wrap(stack, YOLO, 'predict', 'YOLO predict and synchronize', sync=True)
        # BOTSORT inherits BYTETracker.update. Capture the actual receiver name.
        update = BYTETracker.update
        def tracked(tracker, *args, **kwargs):
            with measure(type(tracker).__name__ + ' update'):
                return update(tracker,*args,**kwargs)
        stack.enter_context(patch.object(BYTETracker,'update',tracked))
        stack.enter_context(patch.object(cv2,'VideoCapture',Capture))
        stack.enter_context(patch.object(subprocess,'run',timed_run))
        stack.enter_context(patch.object(hashlib,'file_digest',file_digest))
        stack.enter_context(patch.object(continuous_segments,'TemporaryDirectory',temp_directory))
        stack.enter_context(patch.object(playback_timing,'TemporaryDirectory',temp_directory))
        with measure('prewarm models'):
            processor.prepare()
            with measure('OpenCLIP load and synchronized warmup'):
                encoder = OpenCLIPEmbedder.get_instance(device='cuda:0')
                torch.cuda.synchronize()
        original_transform = encoder._preprocess
        implementation = type(original_transform)
        original_call = implementation.__call__
        def transform(instance, *args, **kwargs):
            if instance is original_transform:
                with measure('OpenCLIP CPU preprocessing'):
                    return original_call(instance, *args, **kwargs)
            return original_call(instance, *args, **kwargs)
        stack.enter_context(patch.object(implementation, '__call__', transform))
        wrap(stack, encoder, 'encode_images', 'OpenCLIP batch end to end', sync=True)
        wrap(stack, encoder._model, 'encode_image', 'OpenCLIP GPU forward synchronized', sync=True)
        samples.append(dict(kind='prewarm', timings=summary()))
        report()
        for segment in sources:
            stages.clear()
            media_invocations.clear()
            source = lab/'ambient/recordings'/segment['camera']/segment['closed_file']
            camera = segment['camera']+'-'+args.trial
            store.create_camera(camera, camera, 'mediamtx', camera)
            with measure('discovery and receipt'):
                if not source.is_file():
                    raise RuntimeError('Missing preserved source')
                with measure('source hash before copy'):
                    digest = stage12_ingest.sha256_file(source)
                if digest != segment['raw_digest']:
                    raise ValueError('Preserved source digest changed')
                receipt, video_id = stage12_ingest.segment_ids(camera, source.name, digest)
                with source.open('rb') as stream:
                    saved = stage12_ingest.store_upload(stream, filename=source.name, storage_root=run/'media',
                                                       expected_sha256=digest, video_id=video_id)
                store.enqueue_recording(video_id=video_id, path=saved['path'], camera_id=camera,
                        filename=source.name, fps=saved['fps'], duration=saved['duration_seconds'],
                        source_sha256=digest, source_type='mediamtx',
                        segment_event=(receipt, datetime.now(timezone.utc)))
            with measure('claim and worker'):
                result = process_next(store, segment_processor=processor)
            sample_system(camera)
            samples.append(dict(kind='recording', camera=camera, source_sha256=digest,
                                duration=saved['duration_seconds'], width=saved['width'], height=saved['height'],
                                bytes=saved['size_bytes'], worker=result, timings=summary(),
                                subprocesses=list(media_invocations)))
            report()
            if result['status'] != 'ready':
                raise RuntimeError('Profiled recording did not become ready')


if __name__ == '__main__':
    main()
