"""Opt-in single worker for finalized MediaMTX recordings."""
from contextlib import contextmanager
from datetime import datetime, timezone
from heapq import nsmallest
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import gettempdir
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from src.visual_index import VisualIndex

MAX_SEGMENT_SECONDS = 120
MAX_PIXELS = 1920 * 1080
MIN_DISK_BYTES = 10 * 1024 ** 3
GPU_BUDGET_BYTES = int(6.5 * 1024 ** 3)


class LeaseLost(RuntimeError):
    """The processing result must be rolled back."""


def emit(event, **fields):
    print(json.dumps(dict(event=event, at=datetime.now(timezone.utc).isoformat(), **fields)), flush=True)


@contextmanager
def workstation_slot():
    """Hold the local GPU slot across temporary database disconnects."""
    with (Path(gettempdir()) / 'jarvistrace-worker.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def _pending_files(spool):
    for entry in Path(spool).glob('*.pending.json'):
        try:
            yield entry.stat().st_mtime_ns, entry
        except FileNotFoundError:
            continue


def replay_finalizations(spool, token, port):
    """Retry only durable notifications produced by the recorder completion hook."""
    if not spool or not token:
        return
    opener = build_opener(ProxyHandler({}), LocalOnly())
    for _, entry in nsmallest(4, _pending_files(spool)):
        try:
            if entry.stat().st_size > 8192:
                raise ValueError('Notification exceeds size bound')
            payload = json.loads(entry.read_text(encoding='utf-8-sig'))
            if not isinstance(payload, dict) or not {'path','segment_path'} <= set(payload) <= {'path','segment_path','notified_at'}:
                raise ValueError('Invalid segment notification')
            request = Request(f'http://127.0.0.1:{port}/api/mediamtx/segment',
                              data=json.dumps(payload).encode(),
                              headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
            with opener.open(request, timeout=10) as response:
                accepted = response.status == 202
            if accepted:
                entry.unlink(missing_ok=True)
                emit('finalization_replayed')
        except HTTPError as error:
            if error.code in {400, 413, 422}:
                try:
                    entry.rename(entry.with_suffix('.rejected'))
                except FileNotFoundError:
                    continue
                emit('finalization_rejected', status=error.code)
            elif error.code == 404:
                try:
                    os.utime(entry, None)
                except FileNotFoundError:
                    continue
            else:
                emit('finalization_deferred',status=error.code)
                break
        except (URLError, TimeoutError):
            # The notification and source file remain available for another cycle.
            break
        except ValueError:
            try:
                entry.rename(entry.with_suffix('.rejected'))
            except FileNotFoundError:
                continue
            emit('finalization_rejected', status='invalid_notification')
        except FileNotFoundError:
            # The original hook may have acknowledged and removed this entry.
            continue


class SegmentProcessor:
    def __init__(self, weights, output_root, device):
        self.weights = weights.resolve(strict=True)
        self.output_root = output_root.resolve()
        self.device = device
        self.output_root.mkdir(parents=True, exist_ok=True)

        self.detector = None
        self.detector_digest = None

    def prepare(self):
        from ultralytics import YOLO
        from src.stage10 import _file_hash

        if self.detector is None:
            started = perf_counter()
            self.detector_digest = _file_hash(self.weights)
            self.detector = YOLO(str(self.weights))
            emit('model_initialized', model='YOLO', seconds=perf_counter()-started)

    def has_headroom(self):
        from src.stage12 import app_setting
        storage = Path(app_setting('JARVISTRACE_STORAGE_ROOT', 'scene-search-prototype/videos/managed'))
        storage = storage.resolve()
        storage.mkdir(parents=True, exist_ok=True)
        import psutil
        if not all(shutil.disk_usage(root).free >= MIN_DISK_BYTES for root in (self.output_root, storage)):
            return False
        if psutil.virtual_memory().available < 2 * 1024 ** 3:
            return False
        if self.device != 'cpu':
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA was requested but unavailable')
            free, total = torch.cuda.mem_get_info(int(self.device))
            return min(free, GPU_BUDGET_BYTES - (total - free)) >= 1024 ** 3
        return True

    def process(self, store, job, worker_id):
        from src.clip_encoder import OpenCLIPEmbedder
        from src.phase3_tracking import run
        from src.phase5_movement import analyze
        from src.playback_timing import (PresentationTimingError, expected_observation_times,
                                         verify_observation_path)
        from src.stage10 import _file_hash, _identity
        from src.workspace_crops import REVISION, index_crops

        started = perf_counter()
        video_id = job['video_id']
        recording = VisualIndex().recording(video_id)
        source = Path(recording['local_video_path']).resolve(strict=True)
        duration = float(recording['duration_seconds'])
        if not math.isfinite(duration) or not 0 < duration <= MAX_SEGMENT_SECONDS:
            raise ValueError('Controlled segments must be at most 120 seconds')
        if _file_hash(source) != job['source_sha256']:
            raise ValueError('Finalized source differs from its registered digest')
        if self.device != 'cpu':
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA was requested but unavailable')
            free, total = torch.cuda.mem_get_info(int(self.device))
            if free < 1024 ** 3:
                raise RuntimeError('Less than one GiB of free device memory')
            torch.cuda.set_per_process_memory_fraction(min(GPU_BUDGET_BYTES / total, .95), int(self.device))

        reused_detector = self.detector is not None
        self.prepare()
        from src.segment_visual import SegmentFrames

        encoder_started = perf_counter()
        encoder = OpenCLIPEmbedder.get_instance(device='cpu' if self.device == 'cpu' else 'cuda:' + self.device)
        encoder_ready_seconds = perf_counter() - encoder_started
        frames = SegmentFrames(recording, job['source_sha256'], self.output_root, encoder)
        emit('tracking_started',video_id=video_id,detector_reused=reused_detector)
        emit('embedding_started',video_id=video_id)
        tracked = run(source, self.weights, None, recording['camera_id'], video_id,
                      5, duration, self.device, require_complete=True, max_pixels=MAX_PIXELS,
                      write_crops=False, detector=self.detector, compare_trackers=False,
                      shared_frames=frames,
                      diagnostic=os.getenv('JARVISTRACE_WORKLOAD_DIAGNOSTICS') == '1')
        rows = frames.finish()
        emit('segment_samples_prepared',video_id=video_id,full_frame_samples=len(rows))
        if tracked['weights_sha256'] != self.detector_digest:
            raise ValueError('The loaded detector weights changed on disk; restart the worker')
        if tracked['source_sha256'] != job['source_sha256']:
            raise ValueError('Source changed during tracking')
        history = analyze(tracked, duration=duration)
        expected = expected_observation_times(history['histories'])
        history['pipeline'] = dict(revision='stage81-v1', weights_sha256=tracked['weights_sha256'],
                                   detector=tracked['detector'], ultralytics=tracked['version'])

        if len(json.dumps(history, allow_nan=False).encode()) > 16 * 1024 ** 2:
            raise ValueError('Recording observation report exceeds the serving limit')
        crop_setting = store.crop_search_setting()
        from src.protected_derivatives import generate, replace

        verification_seconds = 0.
        fallback_pass = False
        derivative_started = perf_counter()
        try:
            derivatives = generate(source, duration, history['histories'], expected=expected,
                                   frame_count=tracked['source_frame_count'])
        except (OSError, PresentationTimingError) as error:
            # Preserve the original fail-closed check when derivative rendering is unavailable.
            if expected:
                verify_started = perf_counter()
                verify_observation_path(source, expected)
                verification_seconds = perf_counter() - verify_started
                fallback_pass = True
            emit('derivative_generation_unavailable', video_id=video_id, error_type=type(error).__name__)
            derivatives = []
        derivative_seconds = perf_counter() - derivative_started - verification_seconds
        if _file_hash(source) != job['source_sha256']:
            raise ValueError('Source changed before publication')
        transaction_started = perf_counter()
        with store.connect() as connection:
            visual = VisualIndex(write_connection=connection)
            write_started = perf_counter()
            inserted = visual.store_samples(rows, encoder_key=_identity(encoder),
                                            embedding_model=encoder.model_id,
                                            preprocess_version=encoder.preprocess_description)
            index_write_seconds = perf_counter() - write_started
            crop_revision = None
            if crop_setting:
                crops = index_crops(video_id, job['source_sha256'], MAX_SEGMENT_SECONDS + 1,
                                    index=visual, output_root=self.output_root, encoder=encoder,
                                    device=self.device)
                if crops['status'] == 'complete' and crops['sampling_complete']:
                    crop_revision = REVISION
            replace(connection, (video_id, recording['camera_id'], job['source_sha256']), derivatives)
            if not store.finish_job(job['job_id'], 'ready', worker_id=worker_id,
                                    coverage_end_seconds=duration, crop_revision=crop_revision,
                                    observation_report=history, connection=connection):
                raise LeaseLost('Processing lease expired before publication')
        committed_at = datetime.now(timezone.utc).isoformat()
        fg_status = None
        if os.environ.get('JARVISTRACE_ENABLE_FINE_GRAINED_INDEXING') == '1':
            try:
                from src.fine_grained.worker_integration import index_recording_fine_grained
                fg_rep = index_recording_fine_grained(
                    video_id,
                    source_video_path=source,
                    camera_id=recording['camera_id'],
                    expected_source_sha256=job['source_sha256'],
                    sample_every_seconds=float(os.environ.get('JARVISTRACE_FG_SAMPLE_SECONDS', '2.0')),
                )
                fg_status = f"ready:{fg_rep.get('observations_indexed', 0)}obs"
                emit('fine_grained_segment_indexed', video_id=video_id, observations=fg_rep.get('observations_indexed', 0))
            except Exception as exc:
                fg_status = f"degraded:{type(exc).__name__}"
                emit('fine_grained_segment_error', video_id=video_id, error_type=type(exc).__name__)
        gpu = {}
        if self.device != 'cpu':
            gpu = dict(cuda_allocated_bytes=torch.cuda.memory_allocated(int(self.device)),
                       cuda_reserved_bytes=torch.cuda.memory_reserved(int(self.device)))
        return dict(status='ready',committed_at=committed_at,
                    **({'fine_grained_status': fg_status} if fg_status is not None else {}),
                    transaction_seconds=perf_counter()-transaction_started,detector_reused=reused_detector,
                    decode_seconds=tracked['decode_seconds'], worker_decode_paths_attempted=2+int(crop_setting),
                    fallback_verification_pass=fallback_pass, peak_pending_frames=frames.peak_pending_frames,
                    tracker_setup_seconds=tracked['tracker_setup_seconds'],**gpu, coverage_end_seconds=duration, detection_seconds=tracked['inference_seconds'],
                    tracking_seconds=tracked['tracker_seconds'], verification_seconds=verification_seconds,
                    encoder_ready_seconds=encoder_ready_seconds,embedding_seconds=frames.embedding_seconds,
                    derivative_seconds=derivative_seconds, derivative_count=len(derivatives),
                    derivative_bytes=sum(len(row['body']) for row in derivatives),
                    index_write_seconds=index_write_seconds,
                    embedding_and_storage_seconds=frames.embedding_seconds+frames.artifact_seconds+index_write_seconds,
                    index_artifact_seconds=frames.artifact_seconds,
                    embedding_model=encoder.model_id, embedding_device=encoder.device_str,
                    inserted_embeddings=inserted, observation_samples=len(expected),
                    peak_tracking_rss=tracked['peak_sampled_rss'], gpu_allocated_peak=tracked['gpu_allocated_peak'],
                    source_fps=tracked['source_fps'], elapsed_seconds=perf_counter() - started,
                    **({'detector_diagnostics':tracked['detector_diagnostics']}
                       if 'detector_diagnostics' in tracked else {}))


def run_segments(store, processor, *, poll_seconds, max_jobs=None, prewarm=False):
    from psycopg import OperationalError
    from src.stage12_worker import process_next

    spool = os.environ.get('JARVISTRACE_SEGMENT_SPOOL')
    token = os.environ.get('JARVISTRACE_MEDIAMTX_TOKEN')
    port = int(os.environ.get('JARVISTRACE_MEDIAMTX_HOOK_PORT', '8770'))
    if not 1024 <= port <= 65535:
        raise ValueError('Invalid loopback notification port')
    completed = 0
    last_heartbeat = -60.
    with workstation_slot():
        while max_jobs is None or completed < max_jobs:
            try:
                replay_finalizations(spool, token, port)
                has_space = processor.has_headroom()
                if perf_counter() - last_heartbeat >= 15:
                    emit('worker_status', queue=store.segment_queue_counts(), resource_headroom=has_space)
                    last_heartbeat = perf_counter()
                if prewarm and has_space:
                    from src.clip_encoder import OpenCLIPEmbedder
                    started = perf_counter()
                    processor.prepare()
                    OpenCLIPEmbedder.get_instance(device='cpu' if processor.device == 'cpu' else 'cuda:' + processor.device)
                    emit('worker_models_ready',seconds=perf_counter()-started)
                    prewarm = False
                result = process_next(store, segment_processor=processor) if has_space else None
                if result is not None:
                    completed += 1
                    emit('segment_processing_finished', **result)
                    continue
            except OperationalError:
                emit('worker_database_unavailable')
            sleep(poll_seconds)
    return completed
