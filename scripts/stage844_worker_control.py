"""Profile one worker against a fixed, isolated queue of finalized segments."""
from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread

from scripts.stage84_sustained import (CAMERAS, account_setup, database_loop, digest, docker_loop, job_data,
                                       json_line, launch, manifest, shutil_sizes, stop_owned)
from scripts.stage844_telemetry import collect, launch_counters
from src.stage12_ingest import segment_ids
from src.stage12_workspace import PostgresWorkspaceStore


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument('--lab', type=Path, required=True)
    args.add_argument('--reference-run', type=Path, required=True)
    args.add_argument('--weights', type=Path, required=True)
    options = args.parse_args()
    if os.getenv('DB_NAME')!='stage844a' or os.getenv('DB_PORT')!='16484':
        args.error('The worker control requires the dedicated stage844a database')
    lab=options.lab.resolve(strict=True)
    reference=options.reference_run.resolve(strict=True)
    run=lab/'stage844-worker'
    run.mkdir()
    for folder in ('storage','recordings','index','spool','tmp'):
        (run/folder).mkdir()
    account_setup(lab)
    store=PostgresWorkspaceStore()
    metadata=json.loads((reference/'manifest.json').read_text(encoding='utf8'))
    copies={}
    for camera in CAMERAS:
        rows=[row for row in metadata['jobs'] if row['camera_id']==camera and row['duration_seconds']>=59]
        path=(reference/'storage'/f"{rows[0]['video_id']}.mp4").resolve(strict=True)
        if not path.is_relative_to(reference) or digest(path)!=rows[0]['source_sha256']:
            raise ValueError('Prior verified managed source differs')
        copies[camera]=(path,rows[0]['source_sha256'],rows[0]['duration_seconds'],rows[0]['fps'])
    configuration=dict(variant='stage844-worker',active_cameras=list(CAMERAS), investigation=False,
                       source_hashes={camera:v[1] for camera,v in copies.items()},
                       model_digest=digest(options.weights),planned_full_segments=16,
                       scoring='worker service clock after prewarm, queue intentionally seeded')
    (run/'configuration.json').write_text(json.dumps(configuration,indent=2),encoding='utf8')
    seeds={}
    stamp=datetime.now(timezone.utc)-timedelta(hours=2)
    for n in range(9):
        for camera,(path,sha,duration,fps) in copies.items():
            capture=stamp+timedelta(minutes=n)
            if n==0:
                # Consume the same short shared-model primer pattern used by the RTSP runs.
                original=path
                path=run/'tmp'/(camera+'-primer.mp4')
                subprocess.run(['ffmpeg','-v','error','-i',str(original),'-t','12','-c','copy',str(path)],
                               check=True,timeout=30)
                sha,duration=digest(path),12
            filename=f'{int(capture.timestamp())}-123456.mp4'
            receipt,video_id=segment_ids(camera,camera+'/'+filename,sha)
            immutable=run/'storage'/(video_id+'.mp4')
            os.link(path,immutable)
            if n==0:
                path.unlink()
            store.enqueue_recording(video_id=video_id,camera_id=camera,path=immutable,filename=filename,
                                    fps=fps,duration=duration,source_sha256=sha,source_type='mediamtx',
                                    capture_start=capture,capture_timezone='UTC',segment_event=(receipt,))
            if n==0:
                seeds[camera]={'video_id':video_id}
    env=dict(os.environ,TMP=str(run/'tmp'),TEMP=str(run/'tmp'),
             JARVISTRACE_STORAGE_ROOT=str(run/'storage'),JARVISTRACE_SEGMENT_SPOOL=str(run/'spool'),
             JARVISTRACE_WORKLOAD_DIAGNOSTICS='1',JARVISTRACE_MODEL_METRICS='1')
    services={}
    stop=Event()
    monitors=[]
    try:
        launch_counters(env,run,services,launch)
        for fn,arg in [(collect,(run,services,stop)),(database_loop,(run,stop)),(docker_loop,(run,stop))]:
            thread=Thread(target=fn,args=arg,daemon=True)
            thread.start()
            monitors.append(thread)
        json_line(run/'events.jsonl',event='worker_control_started',jobs=18,seeds=seeds)
        worker=launch(env,run,services,'jarvis_worker',[sys.executable,'-m','src.stage12_worker',
            '--continuous-segments','--prewarm-models','--max-jobs','18','--poll-seconds','.4',
            '--weights',str(options.weights.resolve(strict=True)),'--output-root',str(run/'index')])
        code=worker.wait(timeout=1200)
        statuses=[row['status'] for row in job_data()]
        json_line(run/'events.jsonl',event='worker_control_completed',code=code,statuses=statuses)
        if code or statuses.count('ready')!=18:
            raise RuntimeError('Worker control did not index the full queue')
    finally:
        stop.set()
        for proc in reversed(list(services.values())):
            stop_owned(proc)
        for thread in monitors:
            thread.join(3)
        manifest(run,seeds)
        json_line(run/'events.jsonl',event='owned_process_shutdown',
                  remaining=[name for name,proc in services.items() if proc.poll() is None],**shutil_sizes(run))
        from src.owned_scratch import ROOT_NAME, reconcile
        root=run/'tmp'/ROOT_NAME
        if root.exists():
            result=reconcile(root=root)
            json_line(run/'events.jsonl',event='owned_scratch_recovered',**result,**shutil_sizes(run))


if __name__=='__main__':
    main()
