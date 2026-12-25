"""Durable single-GPU indexing worker. Run with ``python -m src.stage12_worker``."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import socket
import threading
import time
import traceback

from src.stage12_workspace import PostgresWorkspaceStore


def _default_indexer(video_id, *, max_frames=300, expected_source_sha256=None):
    from src.stage10 import index_recording
    return index_recording(video_id,every_seconds=1.0,max_frames=max_frames,batch_size=8,
                           preview_cameras=os.environ.get('JARVISTRACE_PREVIEW_CAMERAS','').split(','),
                           output_root=Path('outputs/stage10'),expected_source_sha256=expected_source_sha256)


from src.fine_grained.admission import before_claim


@before_claim
def process_next(
    store=None,
    *,
    indexer=None,
    worker_id=None,
    semantic_frames=False,
    segment_processor=None,
    fine_grained=None,
    fg_indexer=None,
):
    """Claim and process one durable job; dependency injection keeps queue logic testable."""
    store=store or PostgresWorkspaceStore()
    indexer=indexer or _default_indexer
    worker_id=worker_id or f"{socket.gethostname()}-{os.getpid()}-{time.monotonic_ns()}"
    enable_fg = (
        bool(fine_grained)
        if fine_grained is not None
        else os.environ.get("JARVISTRACE_ENABLE_FINE_GRAINED_INDEXING") == "1"
    )
    job=(store.claim_job(worker_id,finalized_only=True) if segment_processor is not None
         else store.claim_job(worker_id))
    if not job:
        return None
    stop=threading.Event()

    def keep_lease():
        while not stop.wait(60):
            try:
                if not store.heartbeat_job(job['job_id'],worker_id):
                    stop.set()
            except Exception:
                # The existing 15-minute lease allows recovery after a short DB outage.
                pass

    heartbeat=threading.Thread(target=keep_lease,name='indexing-job-heartbeat',daemon=True)
    heartbeat.start()
    try:
        if segment_processor is not None:
            from src.continuous_segments import LeaseLost, emit
            identity=dict(job_id=job['job_id'],video_id=job['video_id'])
            emit('segment_processing_started',queue_wait_seconds=job.get('queue_wait_seconds'),
                 claimed_at=job['claimed_at'].isoformat(),**identity)
            try:
                return dict(identity,**segment_processor.process(store,job,worker_id))
            except LeaseLost:
                return dict(identity,status='lease_lost')
        report=indexer(job['video_id'],max_frames=300,expected_source_sha256=job['source_sha256'])
        if report.get('status')!='complete':
            raise RuntimeError('Indexer did not complete')
        if semantic_frames:
            from src.phase4_semantic import index_recording
            index_recording(job['video_id'], expected_source_sha256=job['source_sha256'])
        if report.get('sampling_complete'):
            coverage_end=report.get('video',{}).get('frame_count')
            fps=report.get('video',{}).get('fps')
            coverage_end=float(coverage_end)/float(fps) if coverage_end and fps else None
        else:
            coverage_end=float(report.get('last_sample_seconds',0))+float(report.get('actual_interval_seconds',1))
        crop_metadata = {}
        if indexer is _default_indexer:
            from src.workspace_crops import REVISION, index_crops
            try:
                crops = index_crops(job['video_id'],job['source_sha256'],300)
                if crops['status']=='complete' and crops['sampling_complete'] and report.get('sampling_complete'):
                    crop_metadata['crop_revision']=REVISION
            except Exception:
                logging.exception('Crop evidence unavailable for job %s',job['job_id'])
        fg_status = None
        if enable_fg:
            # Fine-grained indexing is strictly isolated so AI failures never block recording or playback
            try:
                if fg_indexer is not None:
                    fg_result = fg_indexer(job['video_id'], expected_source_sha256=job['source_sha256'])
                else:
                    from src.fine_grained.worker_integration import index_recording_fine_grained
                    fg_result = index_recording_fine_grained(job['video_id'], expected_source_sha256=job['source_sha256'])
                fg_status = (fg_result or {}).get('status', 'ready')
            except Exception:
                logging.exception('Fine-grained indexing degraded for job %s; recording remains ready', job['job_id'])
                fg_status = 'degraded_error'
        result_status='ready' if report.get('sampling_complete') else 'partial'
        if not store.finish_job(job['job_id'],result_status,worker_id=worker_id,coverage_end_seconds=coverage_end,**crop_metadata):
            return dict(job_id=job['job_id'],video_id=job['video_id'],status='lease_lost')
        out = dict(job_id=job['job_id'],video_id=job['video_id'],status=result_status,coverage_end_seconds=coverage_end)
        if fg_status is not None:
            out['fine_grained_status'] = fg_status
        return out
    except Exception as exc:
        if segment_processor is not None:
            from src.continuous_segments import emit
            trace=traceback.extract_tb(exc.__traceback__,limit=-4)
            emit('segment_processing_error',job_id=job['job_id'],error_type=type(exc).__name__,
                 locations=[f'{Path(frame.filename).name}:{frame.lineno}' for frame in trace])
        reason=f"Processing failed ({type(exc).__name__}). Review the worker log and retry after correcting the issue."
        if not store.finish_job(job['job_id'],'failed',worker_id=worker_id,failure_reason=reason):
            return dict(job_id=job['job_id'],video_id=job['video_id'],status='lease_lost')
        return dict(job_id=job['job_id'],video_id=job['video_id'],status='failed',failure_reason=reason)
    finally:
        stop.set()
        heartbeat.join(timeout=1)


def run_worker(*,poll_seconds=2.0,max_jobs=None):
    if not 0.2<=poll_seconds<=60:
        raise ValueError('Poll interval must be 0.2 to 60 seconds')
    store=PostgresWorkspaceStore()
    completed=0
    while max_jobs is None or completed<max_jobs:
        result=process_next(store)
        if result is None:
            time.sleep(poll_seconds)
            continue
        completed+=1
        print(f"{result['status']}: {result['job_id']} ({result['video_id']})")
    return completed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once',action='store_true',help='Process at most one job and exit')
    parser.add_argument('--poll-seconds',type=float,default=2)
    parser.add_argument('--max-jobs',type=int)
    parser.add_argument('--semantic-frames',action='store_true',
                        help='Also build the offline full-frame profile for a single queued job')
    parser.add_argument('--fine-grained',action='store_true',
                        help='Also index newly recorded CCTV segments into the fine-grained observation store')
    parser.add_argument('--continuous-segments',action='store_true',
                        help='Opt in to finalized-segment tracking and atomic index publication')
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--prewarm-models',action='store_true',help='Load models in the opted-in worker before claiming jobs')
    parser.add_argument('--output-root',type=Path,default=Path('outputs/stage10'))
    parser.add_argument('--device',choices=('0','cpu'),default='0')
    args=parser.parse_args()
    if args.continuous_segments and (args.once or args.semantic_frames or args.weights is None):
        parser.error('--continuous-segments requires --weights and runs as a separate worker loop')
    if not .2 <= args.poll_seconds <= 60 or args.max_jobs is not None and args.max_jobs < 1:
        parser.error('Poll interval must be 0.2 to 60 seconds and job limit must be positive')
    if args.prewarm_models and not args.continuous_segments:
        parser.error('--prewarm-models requires --continuous-segments')
    if args.semantic_frames and not args.once:
        parser.error('--semantic-frames requires --once')
    from src.continuous_segments import workstation_slot
    try:
        if args.continuous_segments:
            from src.continuous_segments import SegmentProcessor, run_segments
            from src.owned_scratch import reconcile
            from src.continuous_segments import emit

            emit('scratch_reconciliation', **reconcile())
            run_segments(PostgresWorkspaceStore(),SegmentProcessor(args.weights,args.output_root,args.device),
                         poll_seconds=args.poll_seconds,max_jobs=args.max_jobs,prewarm=args.prewarm_models)
        elif args.once:
            with workstation_slot():
                result=process_next(semantic_frames=args.semantic_frames, fine_grained=args.fine_grained or None)
            print('idle' if result is None else f"{result['status']}: {result['job_id']} ({result['video_id']})")
        else:
            if args.fine_grained:
                os.environ['JARVISTRACE_ENABLE_FINE_GRAINED_INDEXING'] = '1'
            with workstation_slot():
                run_worker(poll_seconds=args.poll_seconds,max_jobs=args.max_jobs)
    except Exception as exc:
        parser.exit(1,f"ERROR: {type(exc).__name__}; check the local database and worker configuration.\n")


if __name__=='__main__':
    main()
