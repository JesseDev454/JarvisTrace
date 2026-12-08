"""Run a controlled 20-minute local two-camera benchmark using a dedicated database.

Prepare source-a.mp4 and source-b.mp4 in --lab (60s H.264, 1080p24, closed
one-second GOP). An existing authorized Windows lab provides model weights,
MediaMTX and PostgreSQL. Credentials come from environment or a private local
account file created under --lab. Outputs never include passwords or paths
from unrelated command lines. Run from the repository root.
"""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time

import psutil
import requests

from src.pg_config import open_database
from src.stage12_workspace import PostgresWorkspaceStore


NO_WINDOW = subprocess.CREATE_NO_WINDOW
DB_CONTAINER = 'jarvis-stage84-postgres'
CAMERAS = ('stage84-a', 'stage84-b')
QUERIES = ('black backpack', 'handbag beside a bench', 'water bottle', 'laptop on a table')
PORT = 18897
RTSP_PORT = 18584
HLS_PORT = 8888
MTX_PORT = 9997


def utc():
    return datetime.now(timezone.utc).isoformat()


def json_line(path, **row):
    with path.open('a', encoding='utf-8') as file:
        file.write(json.dumps({'at': utc(), **row}, default=str) + '\n')


def output(command, timeout=15):
    return subprocess.check_output(command, text=True, timeout=timeout, creationflags=NO_WINDOW,
                                   stderr=subprocess.DEVNULL).strip()


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def account_setup(lab):
    file = lab/'benchmark-accounts.json'
    store = PostgresWorkspaceStore()
    if not file.exists():
        accounts = {
            role: dict(email=f'{role}@stage84.example.test', password=secrets.token_urlsafe(24))
            for role in ('administrator', 'investigator', 'restricted')
        }
        with file.open('x', encoding='utf8') as stream:
            json.dump(accounts, stream)
    accounts = json.loads(file.read_text())
    if store.user_count():
        raise RuntimeError('The benchmark requires a fresh dedicated database for each variant')
    store.setup_admin('Stage 8.4 admin', **accounts['administrator'])
    for camera in CAMERAS:
        store.create_camera(camera, camera, 'mediamtx', camera)
    for role, cameras in [('investigator', CAMERAS), ('restricted', CAMERAS[:1])]:
        store.create_user(role, role='investigator', cameras=cameras, **accounts[role])
    return accounts


def login(url, account):
    session = requests.Session()
    reply = session.post(url+'/api/login', json=account, timeout=15)
    reply.raise_for_status()
    return session


def group_process(name, parent_group):
    name = name.lower()
    if name in {'blender.exe', 'blender'}:
        return 'blender'
    if 'mcp-for-blender' in name:
        return 'blender_mcp'
    if 'studiomcp' in name:
        return 'studio_mcp'
    if 'codex' in name or name.startswith('node_repl'):
        return 'other_agent_host'
    if name.startswith('postgres'):
        return 'other_native_postgres'
    if 'docker' in name or name in {'vmmem', 'vmmemwsl', 'wslhost.exe', 'wslrelay.exe'}:
        return 'docker_wsl_shared'
    if 'ffmpeg' in name:
        return 'other_ffmpeg'
    if parent_group in {'blender', 'blender_mcp', 'studio_mcp', 'other_agent_host'}:
        return parent_group
    if name in {'python.exe','pythonw.exe','node.exe','pwsh.exe','powershell.exe'}:
        return 'other_unattributed_runtime'
    return 'other_background'


def resource_loop(run, processes, done):
    seen = {}
    previous = {}
    io = psutil.disk_io_counters()
    previous_disk = (time.monotonic(), io)
    psutil.cpu_percent()
    while not done.is_set():
        stamp = time.monotonic()
        groups = defaultdict(lambda: dict(cpu_percent=0., rss=0, read_bytes=0, write_bytes=0,
                                           processes=0, active_processes=0))
        rows = {}
        roots = {v.pid: k for k,v in list(processes.items()) if v.poll() is None}
        for proc in psutil.process_iter(['pid','ppid','name','create_time','cpu_times','memory_info']):
            # Windows PID 0 time represents idle counters rather than work.
            if proc.pid == 0:
                continue
            try:
                info = proc.info
                if info['cpu_times'] is None or info['memory_info'] is None:
                    continue
                rows[proc.pid] = info
            except (psutil.Error, KeyError):
                continue

        def category(pid, visited=()):
            if pid not in rows or pid in visited:
                return 'other_background'
            if pid in roots:
                return roots[pid]
            record = rows[pid]
            parent = category(record['ppid'], (*visited,pid))
            if parent in roots.values():
                if 'ffmpeg' in record['name'].lower() or 'ffprobe' in record['name'].lower():
                    return parent+'_decode'
                return parent
            return group_process(record['name'], parent)

        pid_groups = {}
        pid_names = {}
        for pid, row in rows.items():
            identity = (pid,row['create_time'])
            name = category(pid)
            pid_groups[pid] = name
            pid_names[pid] = row['name']
            sample = groups[name]
            sample['processes'] += 1
            sample['rss'] += row['memory_info'].rss
            ct = row['cpu_times'].user + row['cpu_times'].system
            try:
                data = psutil.Process(pid).io_counters()
                rb, wb = data.read_bytes, data.write_bytes
            except (psutil.Error, AttributeError, OSError):
                rb, wb = 0, 0
            if identity in previous:
                old, cpu, old_r, old_w = previous[identity]
                fraction = 100 * max(0,ct-cpu) / max(.1,stamp-old) / psutil.cpu_count()
                sample['cpu_percent'] += fraction
                sample['active_processes'] += int(fraction >= .10)
                sample['read_bytes'] += max(0, rb-old_r)
                sample['write_bytes'] += max(0, wb-old_w)
            seen[identity] = (stamp,ct,rb,wb)
        previous, seen = seen, {}
        io = psutil.disk_io_counters()
        old, last_io = previous_disk
        previous_disk = (stamp,io)
        fs = shutil_sizes(run)
        try:
            gpu = output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks_event_reasons.hw_thermal_slowdown',
                          '--format=csv,noheader,nounits'],4).splitlines()[0].split(',')
            gpu = dict(zip(('vram_mib','util_pct','temp_c','power_w','graphics_mhz','thermal_slowdown'),(x.strip() for x in gpu)))
        except (OSError, IndexError, subprocess.SubprocessError):
            gpu = {}
        json_line(run/'resources.jsonl', cpu=psutil.cpu_percent(), ram=psutil.virtual_memory().used,
                  free_disk=psutil.disk_usage(str(run)).free, groups=groups, pid_groups=pid_groups, pid_names=pid_names,
                  physical_disk_read_bps=(io.read_bytes-last_io.read_bytes)/max(.1,stamp-old),
                  physical_disk_write_bps=(io.write_bytes-last_io.write_bytes)/max(.1,stamp-old),gpu=gpu,**fs)
        done.wait(5)


def shutil_sizes(run):
    def size(folder, pattern='*'):
        total = 0
        count = 0
        for path in folder.glob(pattern):
            try:
                if path.is_file():
                    total += path.stat().st_size
                    count += 1
            except OSError:
                continue
        return total,count
    recorder, source_files = size(run/'recordings','*/*.mp4')
    ts_bytes, ts_files = size(run/'original-ts','*/*.ts')
    journal_bytes, journal_files = size(run/'conversion-journal','*.json')
    stored, managed_files = size(run/'storage','*.mp4')
    scratch, scratch_files = size(run/'tmp','**/*')
    index, index_files = size(run/'index','**/*')
    spool, spool_files = size(run/'spool')
    return dict(recorder_bytes=recorder, source_files=source_files, stored_bytes=stored, managed_files=managed_files,
                original_ts_bytes=ts_bytes, original_ts_files=ts_files,
                conversion_journal_bytes=journal_bytes, conversion_journal_files=journal_files,
                scratch_bytes=scratch, scratch_files=scratch_files, index_artifact_bytes=index,
                index_artifact_files=index_files, spool_bytes=spool, spool_files=spool_files)


def database_loop(run, done):
    while not done.is_set():
        try:
            with open_database(readonly=True) as conn:
                rows = conn.execute("""SELECT v.video_id,v.camera_id,v.duration_seconds,j.job_id,j.status,
                   j.attempt_count,j.created_at,j.updated_at,j.failure_reason,
                   r.coverage_end_seconds,r.capture_start_utc,e.received_at,e.notified_at
                   FROM video_recordings v JOIN app_recordings r USING(video_id)
                   JOIN indexing_jobs j USING(video_id)
                   LEFT JOIN mediamtx_segment_events e USING(video_id)
                   WHERE v.camera_id=ANY(%s) ORDER BY j.created_at,v.video_id""", (list(CAMERAS),)).fetchall()
                capacity = conn.execute("""SELECT pg_database_size(current_database()) AS db_bytes,
                    pg_total_relation_size('protected_derivatives') AS derivative_table_bytes,
                    pg_total_relation_size('visual_embeddings') AS embedding_table_bytes""").fetchone()
            queue = [r for r in rows if r['status']=='queued']
            age = max(((datetime.now(timezone.utc)-r['created_at']).total_seconds() for r in queue),default=0)
            json_line(run/'job-samples.jsonl', jobs=rows, queued=len(queue), oldest_queued_seconds=age, **capacity)
        except Exception as error:
            json_line(run/'job-samples.jsonl', error=type(error).__name__)
        done.wait(5)


def docker_loop(run, done):
    while not done.is_set():
        try:
            stats = json.loads(output(['docker','stats','--no-stream','--format','{{json .}}',DB_CONTAINER],10))
            json_line(run/'postgres-container.jsonl', cpu=stats['CPUPerc'], memory=stats['MemUsage'],
                      block_io=stats['BlockIO'], network_io=stats['NetIO'], processes=stats['PIDs'])
        except (OSError, subprocess.SubprocessError, KeyError, ValueError) as error:
            json_line(run/'postgres-container.jsonl', error=type(error).__name__)
        done.wait(14)


def request(url, client, path, **kwargs):
    start = time.perf_counter()
    try:
        response = client.request(kwargs.pop('method','GET'),url+path,timeout=20,**kwargs)
        row = dict(ms=(time.perf_counter()-start)*1000,status=response.status_code,bytes=len(response.content))
        for header, key in [('X-Preview-Cache','cache'),('X-Presentation-Seconds','presentation'),
                            ('X-JarvisTrace-Request-ID','request_id')]:
            if header in response.headers:
                row[key] = response.headers[header]
        if response.status_code == 503:
            try:
                row['detail'] = response.json().get('detail')
            except ValueError:
                pass
        return row,response
    except requests.RequestException as error:
        return dict(ms=(time.perf_counter()-start)*1000,error=type(error).__name__),None


def job_data():
    with open_database(readonly=True) as conn:
        return conn.execute("""SELECT v.video_id, v.camera_id, v.fps, v.duration_seconds, v.local_video_path,
             r.capture_start_utc, r.source_sha256, r.source_type, r.coverage_end_seconds, j.job_id, j.status, j.attempt_count,
             j.failure_reason, j.created_at, j.updated_at,e.received_at,e.notified_at,
             (SELECT count(*) FROM visual_embeddings x WHERE x.video_id=v.video_id) AS embeddings,
             (SELECT count(*) FROM protected_derivatives d WHERE d.video_id=v.video_id) AS derivatives
             FROM video_recordings v JOIN app_recordings r USING(video_id) JOIN indexing_jobs j USING(video_id)
             LEFT JOIN mediamtx_segment_events e USING(video_id)
             WHERE v.camera_id=ANY(%s) ORDER BY r.capture_start_utc,v.video_id""",(list(CAMERAS),)).fetchall()


def media_id(row):
    return sha256('\0'.join(row[key] for key in ('video_id','camera_id','source_sha256')).encode()).hexdigest()


def activity(url, run, seeds, account, stop, cameras=CAMERAS):
    client = login(url,account)
    index = 0
    start = time.monotonic()
    while not stop.is_set():
        camera = cameras[index%len(cameras)]
        scope = seeds[camera]['video_id'] if index%3==0 else None
        payload = dict(query=QUERIES[(index//2)%len(QUERIES)],mode='hybrid',camera_id=camera,limit=5)
        if scope:
            payload['video_id'] = scope
        row, response = request(url,client,'/api/search',method='POST',json=payload)
        found = response.json().get('results',[]) if response is not None and response.ok else []
        json_line(run/'search.jsonl', seq=index, query=payload['query'], camera=camera, scope=scope,
                  matches=len(found), **row)
        if found and index%3==1:
            img = next((e['evidence_url'] for hit in found for channel in hit.get('channels',{}).values()
                        for e in channel.get('evidence',[]) if 'evidence_url' in e), None)
            if img:
                row,_ = request(url,client,img)
                json_line(run/'media.jsonl', kind='search_image', camera=camera, **row)
        index += 1
        stop.wait(max(.05, start+index*8-time.monotonic()))


def media_activity(url, run, seeds, account, stop, cameras=CAMERAS):
    client = login(url,account)
    index = 0
    while not stop.is_set():
        camera = cameras[index%len(cameras)]
        target = media_id(seeds[camera])
        duration = seeds[camera]['duration_seconds']
        route = f'/media/{target}'
        path = f'/api/recording-history/{target}'
        operations = [('timeline',route+f'/timeline-preview?at_ms={min(int(duration*1000)-1,2000+2000*(index%8))}',{}),
                      ('poster',route+'/poster',{}),('range',route,{'headers':{'Range':'bytes=0-65535'}}),
                      ('history',path,{})]
        for kind, endpoint, options in operations:
            row, response = request(url,client,endpoint,**options)
            json_line(run/'media.jsonl', kind=kind, camera=camera, **row)
            if kind=='history' and response is not None and response.ok:
                histories = response.json().get('histories',{})
                track = next((k for k,v in histories.items() if v.get('representative')), None)
                if track:
                    row,_ = request(url,client,path+'/thumbnail/'+track)
                    json_line(run/'media.jsonl',kind='crop',camera=camera,**row)
        index += 1
        stop.wait(13)


def availability(url, run, seeds, account, stop, cameras=CAMERAS):
    client = login(url,account)
    seed_ids = {seed['video_id'] for seed in seeds.values()}
    seen = set()
    while not stop.is_set():
        try:
            for item in job_data():
                key = item['video_id']
                if key in seen or key in seed_ids or item['status']!='ready':
                    continue
                row, response = request(url,client,'/api/search',method='POST',
                    json=dict(query='black backpack',mode='hybrid',camera_id=item['camera_id'],video_id=key,limit=2))
                candidate_ids = [r['video_id'] for r in response.json().get('results',[])] if response is not None and response.ok else []
                elapsed = ((datetime.now(timezone.utc)-(item['notified_at'] or item['received_at'])).total_seconds()
                           if item['received_at'] else None)
                release = key in candidate_ids
                json_line(run/'availability.jsonl', video_id=key, camera=item['camera_id'],
                          since_notification_seconds=elapsed, observed_searchable=release, **row)
                if release:
                    seen.add(key)
        except Exception as error:
            json_line(run/'availability.jsonl',error=type(error).__name__)
        stop.wait(4)


def launch(env, run, processes, name, argv):
    from src.owned_scratch import ROOT_NAME, allocate, bind_consumer

    browser_area = (allocate('browser', root=run/'tmp'/ROOT_NAME)
                    if name == 'jarvis_browser' and (run.name in ('stage8421-smoke','stage8422-smoke','stage843-sustained')
                                                     or run.name.startswith('stage844-')) else None)
    if browser_area:
        env = dict(env, TMP=str(browser_area), TEMP=str(browser_area))
    with (run/(name+'.log')).open('wb') as log:
        process = subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   creationflags=NO_WINDOW)
    processes[name] = process
    if browser_area:
        bind_consumer(browser_area, process.pid)
    json_line(run/'events.jsonl',event='started',process=name,pid=process.pid)
    return process


def stop_owned(process):
    if process.poll() is None:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.Error:
            children = []
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def manifest(run, seeds):
    rows = job_data()
    for row in rows:
        path = Path(row.pop('local_video_path'))
        row['file_exists'] = path.is_file()
        row['file_bytes'] = path.stat().st_size if path.is_file() else None
        row['seed'] = row['video_id'] in {seed['video_id'] for seed in seeds.values()}
    with open_database(readonly=True) as conn:
        counts = conn.execute("""SELECT
          (SELECT count(*) FROM (SELECT video_id,kind,slot FROM protected_derivatives
             GROUP BY video_id,kind,slot HAVING count(*)>1) t) AS duplicate_derivatives,
          (SELECT count(*) FROM (SELECT video_id,source_sha256,frame_index,variant,bbox_key,encoder_key
             FROM visual_embeddings GROUP BY video_id,source_sha256,frame_index,variant,bbox_key,encoder_key
             HAVING count(*)>1) t) AS duplicate_embeddings""").fetchone()
    recordings = [dict(camera=f.parent.name, file=f.name, bytes=f.stat().st_size) for f in (run/'recordings').glob('*/*.mp4')]
    (run/'manifest.json').write_text(json.dumps(dict(jobs=rows,files=recordings,**counts),indent=2,default=str),encoding='utf8')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--lab', type=Path,required=True)
    parser.add_argument('--weights', type=Path,required=True)
    profiles = {'stage844-single':'stage844b','stage844-dual':'stage844c','stage844-dual-quiet':'stage844d'}
    parser.add_argument('--variant',required=True,choices=('ambient','low-contention','stage842-smoke','stage8421-smoke',
                        'stage8422-smoke','stage843-sustained',*profiles))
    parser.add_argument('--api-read-pool', action='store_true', help='Opt in to the measured API read-pool candidate')
    args = parser.parse_args()
    expected_database = {'ambient':'stage84run','low-contention':'stage84low','stage842-smoke':'stage842smoke',
                         'stage8421-smoke':'stage8421smoke','stage8422-smoke':'stage8422smoke',
                         'stage843-sustained':'stage843run',**profiles}[args.variant]
    if os.environ.get('DB_NAME') != expected_database or os.environ.get('DB_PORT') != '16484':
        parser.error('Configure only the dedicated Stage 8.4 PostgreSQL service')
    sustained_ts = args.variant == 'stage843-sustained'
    diagnostic = args.variant in profiles
    investigation = args.variant != 'stage844-dual-quiet'
    cameras = CAMERAS[:1] if args.variant == 'stage844-single' else CAMERAS
    use_ts = args.variant == 'stage8422-smoke' or sustained_ts or diagnostic
    short_run = args.variant in ('stage842-smoke', 'stage8421-smoke','stage8422-smoke')
    seconds = (310 if short_run else 490 if args.variant in ('stage844-dual','stage844-dual-quiet') else 1210)
    lab = args.lab.resolve(strict=True)
    paths = {camera:lab/f'source-{suffix}.mp4' for camera,suffix in zip(CAMERAS,('a','b'))}
    for path in paths.values():
        path.resolve(strict=True)
    disk_free = psutil.disk_usage(str(lab)).free
    # Four source-sized copies budget transport, staging, managed and index
    # data. Keep the worker's existing ten GiB operating reserve as well.
    projected_bytes = 4 * sum(path.stat().st_size for path in paths.values()) * (seconds // 60 + 1)
    if (sustained_ts or diagnostic) and disk_free < 10 * 1024**3 + projected_bytes:
        parser.error('Available disk space is below the workload estimate and worker reserve')
    run = lab/args.variant
    run.mkdir()
    for key in ('recordings','storage','tmp','spool','index'):
        (run/key).mkdir()
    token=secrets.token_urlsafe(40)
    env=dict(os.environ,JARVISTRACE_STORAGE_ROOT=str(run/'storage'),
             JARVISTRACE_MEDIAMTX_RECORDINGS_ROOT=str(run/'recordings'),JARVISTRACE_SEGMENT_SPOOL=str(run/'spool'),
             JARVISTRACE_MEDIAMTX_TOKEN=token,JARVISTRACE_MEDIAMTX_HOOK_PORT=str(PORT),TEMP=str(run/'tmp'),TMP=str(run/'tmp'),
             JARVISTRACE_SEARCH_PREWARM='1',JARVISTRACE_MODEL_METRICS='1')
    if use_ts:
        (run/'original-ts').mkdir()
        env.update(JARVISTRACE_TS_SOURCE_ROOT=str(run/'original-ts'),
                   JARVISTRACE_TS_JOURNAL=str(run/'conversion-journal'),
                   JARVISTRACE_TS_FINALIZER_PYTHON=sys.executable)
    if diagnostic:
        env.update(JARVISTRACE_WORKLOAD_DIAGNOSTICS='1', JARVISTRACE_BENCH_CAMERAS=','.join(cameras))
    services={}
    import socket
    for port in (PORT, RTSP_PORT, HLS_PORT, MTX_PORT):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.bind(('127.0.0.1', port))
    terminated=threading.Event()
    ingest_stopped=threading.Event()
    accounts=account_setup(lab)
    seeds={}
    url=f'http://127.0.0.1:{PORT}'
    config=(Path.cwd()/'config/mediamtx/mediamtx.yml').read_text()
    config=config.replace('127.0.0.1:8554',f'127.0.0.1:{RTSP_PORT}').replace('127.0.0.1:8888',f'127.0.0.1:{HLS_PORT}')
    config=config.replace('127.0.0.1:9997',f'127.0.0.1:{MTX_PORT}').replace('webrtc: yes','webrtc: no')
    config=config.replace('./mediamtx/recordings/',(run/('original-ts' if use_ts else 'recordings')).as_posix()+'/')
    if use_ts:
        config=config.replace('recordFormat: fmp4','recordFormat: mpegts')
        config=config.replace('scripts/mediamtx_segment_hook.ps1','scripts/mediamtx_ts_hook.ps1')
    (run/'mediamtx.yml').write_text(config,encoding='utf8')
    data=dict(variant=args.variant,seconds_per_publisher=seconds,size=[1920,1080],fps=24,gop_frames=24,
              segment_seconds=60,tracking_sample_fps=5,model_digest=digest(args.weights),
              record_format='mpegts' if use_ts else 'fmp4', api_read_pool=args.api_read_pool,
              active_cameras=list(cameras), investigation=investigation, diagnostic=diagnostic,
              disk_free_before=disk_free, projected_media_and_index_bytes=projected_bytes,
              source_hashes={key:digest(path) for key,path in paths.items()},started_at=utc())
    (run/'configuration.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    threads=[]
    try:
        monitor = resource_loop
        if diagnostic:
            from scripts.stage844_telemetry import collect, launch_counters
            launch_counters(env,run,services,launch)
            monitor = collect
        else:
            launch(env,run,services,'monitor_gpu',['powershell','-NoProfile','-File','scripts/stage84_gpu_counters.ps1'])
        api_env = dict(env, JARVISTRACE_API_READ_POOL='1' if args.api_read_pool else '0')
        launch(api_env,run,services,'jarvis_api',[sys.executable,'-m','src.stage12','--port',str(PORT),
               '--storage-root',str(run/'storage'),'--storage-root',str(run/'index/images')])
        launch(env,run,services,'mediamtx',[env['GROUP8_TEST_MEDIAMTX'],str(run/'mediamtx.yml')])
        if use_ts:
            launch(env,run,services,'ts_finalizer',[sys.executable,'-m','src.ts_finalization','serve'])
        launch(env,run,services,'jarvis_worker',[sys.executable,'-m','src.stage12_worker','--continuous-segments',
               '--weights',str(args.weights.resolve()),'--output-root',str(run/'index'),'--poll-seconds','.5','--prewarm-models'])
        for fn,arg in [(monitor,(run,services,terminated)),(database_loop,(run,terminated)),(docker_loop,(run,terminated))]:
            thread = threading.Thread(target=fn,args=arg,daemon=True)
            thread.start()
            threads.append(thread)
        for _ in range(240):
            try:
                if requests.get(url+'/api/session',timeout=.8).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(.25)
        admin=login(url,accounts['administrator'])
        for _ in range(480):
            if admin.get(url+'/api/search/readiness',timeout=10).json().get('visual')=='ready':
                break
            time.sleep(.25)
        else:
            raise RuntimeError('Search model did not prewarm')
        for camera, path in paths.items():
            folder=run/'recordings'/camera
            folder.mkdir()
            target=folder/(str(int(time.time())-300)+'-123456.mp4')
            subprocess.run(['ffmpeg','-hide_banner','-v','error','-i',str(path),'-t','12','-c','copy',str(target)],
                           check=True,creationflags=NO_WINDOW)
            hook=admin.post(url+'/api/mediamtx/segment',headers={'Authorization':'Bearer '+token},timeout=30,
                           json=dict(path=camera,segment_path=str(target),notified_at=utc()))
            hook.raise_for_status()
            seeds[camera]=hook.json()['video_id']
        deadline=time.monotonic()+420
        wanted=set(seeds.values())
        while time.monotonic()<deadline:
            rows=[row for row in job_data() if row['video_id'] in wanted]
            if len(rows)==2 and all(row['status']=='ready' for row in rows):
                seeds={row['camera_id']:row for row in rows}
                break
            if any(row['status']=='failed' for row in rows):
                raise RuntimeError('Seed failed; inspect worker log')
            time.sleep(1)
        else:
            raise TimeoutError('Seed jobs did not become ready')
        investigators=accounts['investigator']
        for camera in CAMERAS:
            prime=login(url,investigators)
            first=prime.post(url+'/api/search',json=dict(query=QUERIES[0],mode='hybrid',camera_id=camera),timeout=30)
            first.raise_for_status()
        if args.variant == 'stage8421-smoke' or use_ts:
            restricted = login(url, accounts['restricted'])
            opaque = media_id(seeds[CAMERAS[1]])
            for endpoint in (f'/media/{opaque}', f'/media/{opaque}/timeline-preview?at_ms=0',
                             f'/media/{opaque}/poster', f'/api/recording-history/{opaque}'):
                row, _ = request(url, restricted, endpoint)
                json_line(run/'authorization.jsonl', endpoint=endpoint, **row)
                if row.get('status') != 403:
                    raise RuntimeError('Restricted media probe was not denied')

        for camera in cameras:
            path=paths[camera]
            launch(env,run,services,'publisher_'+camera[-1],['ffmpeg','-hide_banner','-v','warning','-stats_period','5',
                   '-progress','pipe:1','-re','-stream_loop','-1','-i',str(path),'-t',str(seconds),'-an','-c:v','copy',
                   '-f','rtsp','-rtsp_transport','tcp',f'rtsp://127.0.0.1:{RTSP_PORT}/{camera}'])
        json_line(run/'events.jsonl',event='uninterrupted_ingestion_started',seed_ids={key:row['video_id'] for key,row in seeds.items()})
        if investigation:
            launch(env,run,services,'jarvis_browser',['node','scripts/stage84_browser.mjs',str(run),str(lab/'benchmark-accounts.json')])
            for fn,stop in [(activity,ingest_stopped),(media_activity,ingest_stopped),(availability,terminated)]:
                thread=threading.Thread(target=fn,args=(url,run,seeds,investigators,stop,cameras),daemon=True)
                thread.start()
                threads.append(thread)
        for key in ('publisher_'+camera[-1] for camera in cameras):
            code=services[key].wait(timeout=seconds+90)
            json_line(run/'events.jsonl',event='publisher_exit',process=key,code=code)
        ingest_stopped.set()
        (run/'stop-browser').touch()
        json_line(run/'events.jsonl',event='uninterrupted_ingestion_ended')
        deadline=time.monotonic()+(180 if short_run or (diagnostic and len(cameras)==2) else 480)
        quiet=0
        while time.monotonic()<deadline:
            rows=job_data()
            converting = use_ts and any(not path.with_name(path.name.replace('.closed.json','.accepted.json')).exists()
                                        for path in (run/'conversion-journal').glob('*.closed.json'))
            quiet = 0 if converting or any(r['status'] in {'queued','processing'} for r in rows) else quiet+1
            manifest(run,seeds)
            if quiet>=3:
                break
            time.sleep(5)
        json_line(run/'events.jsonl',event='drain_finished',complete=quiet>=3)
    finally:
        ingest_stopped.set()
        terminated.set()
        for process in reversed(list(services.values())):
            stop_owned(process)
        for thread in threads:
            thread.join(timeout=3)
        if seeds and all(isinstance(k,dict) for k in seeds.values()):
            manifest(run,seeds)
        json_line(run/'events.jsonl',event='owned_process_shutdown',remaining=[name for name,proc in services.items() if proc.poll() is None],**shutil_sizes(run))
        if args.variant == 'stage8421-smoke' or use_ts:
            from src.owned_scratch import ROOT_NAME, reconcile

            root = run/'tmp'/ROOT_NAME
            browsers=list(root.glob('browser-*'))
            for path in browsers or [None]:
                result = reconcile(root=root, released=path)
                json_line(run/'events.jsonl', event='owned_scratch_recovered', **result, **shutil_sizes(run))


if __name__=='__main__':
    main()
