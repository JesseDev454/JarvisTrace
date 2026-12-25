"""Run the local Windows demo in one foreground supervisor."""
import argparse
from contextlib import ExitStack
import json
import msvcrt
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from dotenv import dotenv_values
from src.pg_config import ROOT, open_database, connection_parameters

STATE = ROOT / 'outputs/demo_windows'
STOP = STATE / 'stop'
URL = 'http://127.0.0.1:8770'


def wait_for(description, predicate, seconds, children=()):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if STOP.exists():
            raise InterruptedError('Stop requested')
        for child in children:
            if child.poll() is not None:
                raise RuntimeError(f'{child.args[0]} exited with code {child.returncode}')
        if result := predicate():
            return result
        time.sleep(1)
    raise TimeoutError(description)


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(('127.0.0.1', port)) == 0


def api_ready():
    try:
        with urlopen(URL + '/api/session', timeout=3) as response:
            return response.status == 200
    except OSError:
        return False


def ensure_database():
    config = connection_parameters()
    if config['host'] not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('Demo requires a local database host')
    if not listening(config['port']) and config['port'] == 15432:
        docker = shutil.which('docker')
        if not docker:
            raise RuntimeError('Start the local PostgreSQL server or install Docker Desktop')
        def docker_ready():
            return subprocess.run([docker, 'info', '--format', '{{.ServerVersion}}'],
                                  capture_output=True, timeout=10).returncode == 0
        if not docker_ready():
            desktop = next((path for path in (
                Path(os.environ['LOCALAPPDATA']) / 'Programs/DockerDesktop/Docker Desktop.exe',
                Path(os.environ['ProgramFiles']) / 'Docker/Docker/Docker Desktop.exe',
            ) if path.is_file()), None)
            if desktop:
                subprocess.Popen([str(desktop)], creationflags=subprocess.CREATE_NO_WINDOW)
            wait_for('Docker Desktop did not become ready', docker_ready, 120)
        subprocess.run([docker, 'start', 'group8-postgres'], check=True, timeout=30)
        wait_for('PostgreSQL port 15432 did not open', lambda: listening(15432), 30)
    with open_database(readonly=True) as conn:
        revision = conn.execute('SELECT version_num FROM alembic_version').fetchone()
    from alembic.config import Config
    from alembic.script import ScriptDirectory
    head = ScriptDirectory.from_config(Config(str(ROOT / 'alembic.ini'))).get_current_head()
    if not revision or revision['version_num'] != head:
        raise RuntimeError(f'Expected database revision {head}. Back up the database and run src.stage10 migrate.')


def stop_process(process):
    if process.poll() is None:
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       capture_output=True, timeout=30)
        process.wait(timeout=10)


def publish(video, camera, finite, *, copy=False):
    loop = [] if finite else ['-stream_loop', '-1']
    # Normalize timestamps and avoid B-frame reordering across RTSP.
    encoding = ['-c:v', 'copy'] if copy else [
        '-vf', 'fps=30', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-preset', 'ultrafast', '-tune', 'zerolatency', '-g', '30', '-threads', '2']
    return ['ffmpeg', '-nostdin', '-re', *loop, '-i', str(video), '-map', '0:v:0',
            *encoding,
            '-an', '-rtsp_transport', 'tcp', '-f', 'rtsp',
            f'rtsp://127.0.0.1:8554/{camera}']


def smoke(video, start, services, log_dir, env, *, crop=False, phone_video=None):
    from src.stage12_workspace import PostgresWorkspaceStore
    store = PostgresWorkspaceStore()
    suffix = secrets.token_hex(4)
    allowed, restricted = f'SMOKE_{suffix}_A', f'SMOKE_{suffix}_B'
    password = secrets.token_urlsafe(24)
    emails = [f'smoke-{suffix}-{label}@example.com' for label in ('a', 'b')]
    processes = []
    videos = [video, phone_video or video]
    expected = {}
    for camera, email, source in zip((allowed, restricted), emails, videos):
        if crop:
            normalized = log_dir / f'{camera}-normalized.mp4'
            with (log_dir / f'{camera}-normalize.log').open('wb') as log:
                subprocess.run([
                    'ffmpeg','-nostdin','-i',str(source),'-map','0:v:0','-an',
                    '-vf','fps=30','-c:v','libx264','-pix_fmt','yuv420p',
                    '-preset','ultrafast','-tune','zerolatency','-g','30','-threads','2',
                    str(normalized),
                ], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            source = normalized
            expected[camera] = float(subprocess.check_output([
                'ffprobe','-v','error','-show_entries','format=duration',
                '-of','default=noprint_wrappers=1:nokey=1',str(source)
            ], text=True, timeout=10).strip())
            if not 0 < expected[camera] < 59:
                raise ValueError('Crop smoke requires clips shorter than 59 seconds')
        store.create_camera(camera, camera, 'mediamtx', camera)
        store.create_user(camera, email, password, 'investigator', [camera])
        process = start(camera, publish(source, camera, True, copy=crop))
        processes.append(process)
        if crop:
            wait_for('Finite crop smoke publisher timed out', lambda: process.poll() is not None,
                     90, services)
            if process.returncode:
                raise RuntimeError(f'Publisher for {camera} failed. See its log.')

    def ready():
        relay_log = (log_dir / 'mediamtx.log').read_text(errors='replace')
        if 'Invoke-RestMethod :' in relay_log:
            raise RuntimeError('MediaMTX segment hook failed. See mediamtx.log.')
        for process in processes:
            if process.poll() not in (0, None):
                raise RuntimeError(f'FFmpeg publisher exited with code {process.returncode}')
        rows = [row for row in store.list_jobs() if row['camera_id'] in (allowed, restricted)]
        if crop and (len(rows)>2 or len({row['camera_id'] for row in rows})!=len(rows)
                     or any(abs(row['duration_seconds']-expected[row['camera_id']])>0.5 for row in rows)):
            raise RuntimeError('Expected one complete segment per smoke camera.')
        jobs = {row['camera_id']: row for row in rows}
        for job in jobs.values():
            if job['status'] == 'failed':
                raise RuntimeError(f"Indexing failed for {job['job_id']}: {job['failure_reason']}")
        if len(jobs) == 2 and all(job['status'] == 'ready' for job in jobs.values()):
            return jobs

    jobs = wait_for('MediaMTX recordings did not reach Ready', ready, 600, services)
    from src.pg_config import open_database
    with open_database(readonly=True) as conn:
        if phone_video and not conn.execute("""
            SELECT 1 FROM visual_embeddings WHERE video_id=%s AND variant='crop'
            AND crop_provenance->>'class_id'='67' LIMIT 1
        """, (jobs[restricted]['video_id'],)).fetchone():
            raise RuntimeError('The phone recording did not produce a detector class 67 crop.')
        for job in jobs.values():
            timing = conn.execute("""
                SELECT e.event_id, e.received_at, j.updated_at AS ready_at,
                       extract(epoch from j.updated_at-e.received_at)::float8 AS hook_to_ready_seconds
                FROM mediamtx_segment_events e JOIN indexing_jobs j USING(video_id)
                WHERE j.job_id=%s
            """, (job['job_id'],)).fetchone()
            if timing:
                job.update(event_id=timing['event_id'], received_at=timing['received_at'].isoformat(),
                           ready_at=timing['ready_at'].isoformat(),
                           hook_to_ready_seconds=timing['hook_to_ready_seconds'])
    (log_dir / 'jobs.json').write_text(json.dumps(jobs, indent=2))
    print('Both recordings are Ready. Checking search and playback in Chrome.', flush=True)
    previous = store.crop_search_setting() if crop else None
    if crop:
        from src.workspace_crops import REVISION, ENCODER_KEY
        if not all(store.has_crop_scope(REVISION, ENCODER_KEY, video_id=job['video_id'])
                   for job in jobs.values()):
            raise RuntimeError('Smoke recordings lack compatible crop evidence. See worker.log.')
        store.set_crop_search_setting(True)
    try:
        browser_pass = log_dir / 'browser.passed'
        browser = start('browser', ['node', 'frontend/scripts/demo_smoke.cjs'], env | {
            'DEMO_EMAIL': emails[0], 'DEMO_RESTRICTED_EMAIL': emails[1],
            'DEMO_PASSWORD': password, 'DEMO_ALLOWED_VIDEO': jobs[allowed]['video_id'],
            'DEMO_RESTRICTED_VIDEO': jobs[restricted]['video_id'], 'DEMO_CAMERA': allowed,
            'DEMO_CROP': '1' if crop else '0',
            'DEMO_LAPTOP_PHONE': '1' if phone_video else '0',
            'DEMO_BROWSER_PASS_FILE': str(browser_pass),
        })

        def browser_done():
            code = browser.poll()
            if code not in (None, 0):
                raise RuntimeError('Production browser smoke failed. See browser logs.')
            if code == 0 and not browser_pass.is_file():
                raise RuntimeError('Browser exited without recording successful assertions.')
            return browser_pass.is_file()

        wait_for('Production browser smoke timed out', browser_done, 240, services)
        try:
            browser.wait(timeout=10)
        except subprocess.TimeoutExpired:
            print('Browser assertions passed. Closing the smoke browser process tree.', flush=True)
            stop_process(browser)
    finally:
        if crop:
            store.set_crop_search_setting(previous)
    print('Smoke passed: both recordings Ready, scoped search, playback and access checks passed.', flush=True)


def run(args):
    STOP.unlink(missing_ok=True)
    log_dir = STATE / f"run-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
    log_dir.mkdir()
    print(f'Logs: {log_dir}', flush=True)
    if any(listening(port) for port in (8770, 8554, 8888, 8889)):
        raise RuntimeError('A required port is already in use. Stop the existing instance first.')
    binary = args.mediamtx or shutil.which('mediamtx')
    if not binary:
        candidates = sorted((Path.home() / 'Downloads').glob('mediamtx*_windows_amd64/mediamtx.exe'))
        binary = str(candidates[-1]) if candidates else None
    if not binary:
        raise RuntimeError('Provide the MediaMTX binary with -MediaMTX')
    env = os.environ.copy()
    token = env.get('JARVISTRACE_MEDIAMTX_TOKEN', dotenv_values(
        ROOT / 'scene-search-prototype/.env').get('JARVISTRACE_MEDIAMTX_TOKEN'))
    env['JARVISTRACE_MEDIAMTX_TOKEN'] = token or secrets.token_urlsafe(32)
    env['JARVISTRACE_MEDIAMTX_RECORDINGS_ROOT'] = str(ROOT / 'mediamtx/recordings')
    env['PYTHONUNBUFFERED'] = '1'
    env.setdefault('HF_HUB_ETAG_TIMEOUT', '5')
    ensure_database()
    has_bundle = (ROOT / 'frontend/dist/index.html').is_file()
    has_browser_driver = (ROOT / 'frontend/node_modules/@playwright/test/package.json').is_file()
    if not has_bundle or (args.action == 'smoke' and not has_browser_driver):
        npm = shutil.which('npm.cmd')
        if not npm:
            raise RuntimeError('npm is required to build the frontend')
        for command in (('ci',) if has_bundle else ('ci', 'run build')):
            subprocess.run([npm, *command.split()], cwd=ROOT / 'frontend', check=True, timeout=300)
    config = 'config/mediamtx/mediamtx.yml'
    subprocess.run([binary, f'--validate-conf={config}'], check=True, env=env)
    video = args.video or (ROOT / 'scene-search-prototype/videos/test01.mp4'
                           if args.action == 'smoke' else None)
    if video and (not Path(video).is_file() or not shutil.which('ffmpeg')):
        raise RuntimeError('Publishing requires an existing clip and ffmpeg on PATH')
    if args.action == 'start' and video:
        from src.stage12_workspace import PostgresWorkspaceStore
        if not PostgresWorkspaceStore().camera_for_mtx_path(args.camera_path):
            raise RuntimeError(f'Register MediaMTX path {args.camera_path} in Cameras first')
    with ExitStack() as resources:
        def start(name, command, process_env=env):
            with (log_dir / f'{name}.log').open('wb') as log:
                process = subprocess.Popen(command, cwd=ROOT, env=process_env,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            resources.callback(stop_process, process)
            return process

        cameras = []
        if args.action == 'start' and not video:
            from src.tapo_live import Camera, load
            from src.stage12_workspace import PostgresWorkspaceStore
            store = PostgresWorkspaceStore()
            cameras = [Camera(item) for item in load()]
            if cameras:
                env.setdefault('HF_HUB_OFFLINE', '1')
                env.setdefault('YOLO_AUTOINSTALL', 'false')
                env['JARVISTRACE_PREVIEW_CAMERAS'] = ','.join(c.item['camera'] for c in cameras)
        api = start('api', [sys.executable, '-m', 'src.stage12'])
        wait_for('FastAPI did not become ready', api_ready, 60, [api])
        worker = start('worker', [sys.executable, '-m', 'src.stage12_worker'])
        relay = start('mediamtx', [binary, config])
        services = [api, worker, relay]
        wait_for('MediaMTX did not open port 8554', lambda: listening(8554), 30, services)
        if args.action == 'smoke':
            smoke(video, start, services, log_dir, env, crop=args.crop, phone_video=args.phone_video)
        else:
            if cameras:
                # Close publishers first. Allow the segment hooks and worker to finish
                # before the relay and API stop, with bounded waiting on failure.
                def drain():
                    deadline = time.monotonic() + 48
                    time.sleep(8)
                    while time.monotonic() < deadline:
                        with open_database(readonly=True) as conn:
                            if not conn.execute("SELECT 1 FROM indexing_jobs WHERE status IN ('queued','processing') LIMIT 1").fetchone():
                                return
                        time.sleep(1)
                    print('Index work pending at shutdown. Check Processing on restart.', flush=True)
                resources.callback(drain)
                for camera in cameras:
                    resources.callback(camera.close)
            publisher = start('publisher', publish(video, args.camera_path, False)) if video else None
            publisher_started = time.monotonic()
            reconnect_at = None
            delay = 1
            reconnect_count = 0
            print(f'JarvisTrace is ready at {URL}. Use Ctrl+C or run the stop command.', flush=True)
            while not STOP.exists():
                for camera in cameras:
                    camera.tick(store)
                for process in services:
                    if process.poll() is not None:
                        raise RuntimeError(f'{process.args[0]} exited with code {process.returncode}')
                now = time.monotonic()
                if publisher is not None and publisher.poll() is not None:
                    if reconnect_at is None:
                        if now - publisher_started >= 60:
                            delay = 1
                        reconnect_at = now + delay
                        print(f'Publisher disconnected. Reconnecting in {delay}s.', flush=True)
                        delay = min(delay * 2, 30)
                    elif now >= reconnect_at:
                        reconnect_count += 1
                        publisher = start(f'publisher-reconnect-{reconnect_count}', publish(video, args.camera_path, False))
                        publisher_started = now
                        reconnect_at = None
                time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'stop', 'smoke'))
    parser.add_argument('--mediamtx')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--phone-video', type=Path,
                        help='Use C1DK7 for laptop playback and this second clip for negative checks')
    parser.add_argument('--crop', action='store_true',
                        help='Smoke test crop search with the reviewed Clip C as --video')
    parser.add_argument('--camera-path', default='CAM-TEST')
    args = parser.parse_args()
    if args.crop and (args.action != 'smoke' or not args.video):
        parser.error('--crop requires smoke and a reviewed clip as --video')
    if args.phone_video and (not args.crop or not args.phone_video.is_file()):
        parser.error('--phone-video requires crop smoke and an existing phone clip')
    if len(args.camera_path) > 120 or not re.fullmatch(r'[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*', args.camera_path):
        parser.error('Invalid MediaMTX camera path')
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'supervisor.lock').open('a+b') as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            if args.action != 'stop':
                parser.exit(1, 'A JarvisTrace supervisor is already running.\n')
            STOP.touch()
            for _ in range(60):
                time.sleep(1)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    continue
                print('JarvisTrace demo stopped.')
                return
            parser.exit(1, 'Stop requested, but shutdown has not completed.\n')
        if args.action == 'stop':
            print('No JarvisTrace demo is running.')
            return
        try:
            run(args)
        except (KeyboardInterrupt, InterruptedError):
            print('JarvisTrace demo stopped.')
        except Exception as exc:
            parser.exit(1, f'{exc}\n')
        finally:
            STOP.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
