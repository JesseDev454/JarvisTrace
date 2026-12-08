"""Verify ordinary upload indexing and protected playback against a disposable database."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import requests

from scripts.stage84_sustained import NO_WINDOW, account_setup, digest, login, stop_owned, utc
from src.owned_scratch import ROOT_NAME, reconcile
from src.pg_config import open_database


def check_status(response, expected):
    if response.status_code != expected:
        raise RuntimeError(f'{response.request.method} returned {response.status_code}; expected {expected}')
    return response


def recording(client, base, video_id):
    collection = check_status(client.get(base + '/api/recordings', timeout=20), 200).json()
    return next(row for row in collection['recordings'] if row['video_id'] == video_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--port', type=int, default=18925)
    args = parser.parse_args()
    if os.environ.get('DB_NAME') != 'stage844upload' or os.environ.get('DB_PORT') != '16484':
        parser.error('Use the dedicated Stage 8.4.4 upload database')
    if not args.source.is_file() or not 1024 <= args.port < 65536:
        parser.error('Supply a verified source file and an available local port')
    root = args.root.resolve()
    run = root / 'lab' / 'stage844-upload'
    run.mkdir()
    storage = run / 'storage'
    images = run / 'outputs' / 'stage10' / 'images'
    temp = run / 'tmp'
    for directory in (storage, temp, run / 'recordings', run / 'spool'):
        directory.mkdir()
    images.mkdir(parents=True)
    accounts = account_setup(root / 'lab')
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, JARVISTRACE_STORAGE_ROOT=str(storage), TMP=str(temp), TEMP=str(temp),
               JARVISTRACE_MEDIAMTX_RECORDINGS_ROOT=str(run / 'recordings'),
               JARVISTRACE_SEGMENT_SPOOL=str(run / 'spool'),
               PYTHONPATH=os.pathsep.join(filter(None, (str(repo), os.environ.get('PYTHONPATH')))))
    base = f'http://127.0.0.1:{args.port}'
    report = dict(started_at=utc(), source_sha256=digest(args.source))
    with (run / 'api.log').open('w', encoding='utf-8') as api_log:
        api = subprocess.Popen(
            [sys.executable, '-m', 'src.stage12', '--port', str(args.port),
             '--storage-root', str(storage), '--storage-root', str(images)],
            cwd=repo, env=env, stdout=api_log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
        )
        try:
            for _ in range(240):
                if api.poll() is not None:
                    raise RuntimeError('Upload test API exited before readiness')
                try:
                    if requests.get(base + '/api/session', timeout=.8).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.25)
            else:
                raise RuntimeError('Upload test API failed to start')
            administrator = login(base, accounts['administrator'])
            investigator = login(base, accounts['investigator'])
            restricted = login(base, accounts['restricted'])
            with args.source.open('rb') as file:
                upload = check_status(administrator.post(
                    base + '/api/recordings/upload', data={'camera_id': 'stage84-b'},
                    files={'file': ('stage844-authorized.mp4', file, 'video/mp4')}, timeout=45,
                ), 202).json()
            report['upload'] = upload
            video_id = upload['video_id']
            queued = recording(investigator, base, video_id)
            assert queued['status'] == 'queued' and not queued['indexed']
            assert queued['capture_start'] is None and queued['capture_end'] is None
            report['queued_recording'] = queued
            start = time.perf_counter()
            with (run / 'worker.log').open('w', encoding='utf-8') as worker_log:
                subprocess.run([sys.executable, '-m', 'src.stage12_worker', '--once'],
                               cwd=run, env=env, stdout=worker_log, stderr=subprocess.STDOUT,
                               creationflags=NO_WINDOW, timeout=180, check=True)
            ready = recording(investigator, base, video_id)
            report.update(worker_wall_seconds=time.perf_counter() - start, ready_recording=ready)
            assert ready['status'] == 'ready' and ready['indexed'] and ready['playback_url']
            reply = check_status(investigator.post(
                base + '/api/search', json={'query': 'black backpack', 'mode': 'hybrid',
                                            'camera_id': 'stage84-b', 'video_id': video_id}, timeout=45,
            ), 200).json()
            matches = [item for item in reply['results'] if item['video_id'] == video_id]
            assert matches, 'The uploaded recording was missing from scoped search'
            endpoint = base + ready['playback_url']
            playback = check_status(investigator.get(
                endpoint, headers={'Range': 'bytes=0-65535'}, timeout=20,
            ), 206)
            with args.source.open('rb') as source:
                assert playback.content == source.read(65536), 'Playback bytes differ from the uploaded source'
            denial = check_status(restricted.get(endpoint, timeout=15), 403)
            preview = endpoint + '/timeline-preview?at_ms=2000'
            check_status(investigator.get(preview, timeout=20), 200)
            cached = check_status(investigator.get(preview, timeout=20), 200)
            assert cached.headers.get('X-Preview-Cache') == 'hit'
            # Use the same authenticated session after changing only the lab grant.
            with open_database() as connection:
                removed = connection.execute("""DELETE FROM app_camera_access
                    WHERE camera_id=%s AND user_id=(SELECT user_id FROM app_users WHERE email=%s)""",
                    ('stage84-b', accounts['investigator']['email'])).rowcount
                assert removed == 1
            revoked_preview = check_status(investigator.get(preview, timeout=15), 403)
            revoked_playback = check_status(investigator.get(endpoint, timeout=15), 403)
            report.update(search_result_count=len(matches), first_search_result=matches[0],
                          playback_status=playback.status_code, content_range=playback.headers['Content-Range'],
                          restricted_playback_status=denial.status_code,
                          preview_before_revocation=cached.headers.get('X-Preview-Cache'),
                          revoked_preview_status=revoked_preview.status_code,
                          revoked_playback_status=revoked_playback.status_code, completed_at=utc(), status='passed')
        finally:
            try:
                stop_owned(api)
                owned = temp / ROOT_NAME
                if owned.exists():
                    report['scratch_reconciliation'] = reconcile(root=owned)
            finally:
                (run / 'upload-verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
