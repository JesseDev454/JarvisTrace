"""Frozen Phase 4.1 comparison. Run from repository root."""
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import uuid

from psycopg import sql
from fastapi.testclient import TestClient
from src.pg_config import open_database
from src.phase3_tracking import run as track
from src.phase4_semantic import index_recording, search
from src.stage10 import _encoder, _file_hash, index_recording as legacy_index
from src.stage11 import search as legacy_search
from src.stage12 import PlaybackCatalog, create_app
from src.stage12_workspace import PostgresWorkspaceStore
from src.stage13_index import create_isolated_schema
from src.visual_index import VisualIndex

LABELS = Path('datasets/mevid/G507/evaluation/frame_aligned/interval_review_v1/annotations.verified.json')
OUT = Path('outputs/phase41')
PROFILES = [('frame',),('object',),('context',),('frame','object','context'),
            ('frame','object','context','track')]


def browser_check(app, cookie, playback, target, index_jobs):
    import uvicorn

    with socket.socket() as reserved:
        reserved.bind(('127.0.0.1', 0))
        port = reserved.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port,log_level='warning'))
    thread = threading.Thread(target=server.run,daemon=True)
    thread.start()
    log = OUT/'browser.json'
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(.05)
        else:
            raise RuntimeError('Isolated browser listener failed to start')
        env = dict(os.environ, PHASE41_BASE=f'http://127.0.0.1:{port}',
                   PHASE41_COOKIE=cookie, PHASE41_PLAYBACK=playback, PHASE41_TARGET=str(target),
                   PHASE41_MARKER=str((OUT/'browser.ready').resolve()))
        marker = Path(env['PHASE41_MARKER'])
        marker.unlink(missing_ok=True)
        script = (Path('tools')/'phase41_browser.mjs').read_text(encoding='utf-8-sig')
        with log.open('w') as output, (OUT/'browser-errors.txt').open('w') as errors:
            browser = subprocess.Popen(['node','--input-type=module','-e',script],
                cwd='frontend', env=env, stdout=output, stderr=errors)
            try:
                for _ in range(100):
                    if marker.is_file():
                        break
                    if browser.poll() is not None:
                        raise RuntimeError('Browser failed before playback')
                    time.sleep(.1)
                else:
                    raise RuntimeError('Browser did not become ready')
                with ThreadPoolExecutor(max_workers=1) as pool:
                    start = time.perf_counter()
                    task = pool.submit(index_jobs)
                    if browser.wait(timeout=45):
                        raise RuntimeError('Browser seek failed')
                    overlap = not task.done()
                    task.result()
                return dict(json.loads(log.read_text()), indexing_active_at_browser_exit=overlap,
                            elapsed_seconds=time.perf_counter()-start)
            finally:
                if browser.poll() is None:
                    browser.terminate()
                    browser.wait(timeout=5)
    finally:
        server.should_exit=True
        thread.join(timeout=5)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=LABELS)
    parser.add_argument('--name', choices=('calibration','held-out'))
    parser.add_argument('--workload-only', action='store_true')
    options = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    labels = json.loads(options.labels.read_text(encoding='utf-8-sig'))
    clips = labels['clips']
    ids = {clip['video_id'] for clip in clips}
    queries = [q for q in labels['queries'] if q['review_status']=='verified'
               and q['scope_review_complete'] and set(q['scope_video_ids'])==ids]
    assert any(q['present'] for q in queries) and any(not q['present'] for q in queries)
    workload_only = options.workload_only
    if workload_only:
        clips = clips[:2]
    destination = OUT/(options.name+'.json' if options.name else
                       'workload.json' if workload_only else 'results.json')
    schema = 'stage13_phase41_' + uuid.uuid4().hex[:12]
    create_isolated_schema(schema)

    def connect(**kwargs):
        return open_database(schema=schema, **kwargs)

    try:
        index = VisualIndex(schema=schema)
        analysis_files = {}
        for clip in clips:
            video = Path(clip['clip_path'])
            digest = _file_hash(video)
            assert digest == clip['source_sha256'], clip['video_id']
            video_id = clip['video_id']
            with connect() as c:
                c.execute("""INSERT INTO video_recordings
                    (video_id,local_video_path,camera_id,fps,duration_seconds) VALUES (%s,%s,%s,%s,%s)""",
                    (video_id,str(video),clip['camera_id'],clip['fps'],clip['duration_seconds']))
            directory = OUT/video_id
            full = directory/'analysis.json'
            if not full.exists():
                track(video,Path('scene-search-prototype/yolo11n.pt'),directory,clip['camera_id'],
                      video_id,5,clip['duration_seconds'],'0')
            analysis = json.loads(full.read_text())
            assert analysis['source_sha256']==digest and analysis['detector']['imgsz']==640
            stride = round(clip['fps']*2)
            analysis['frames'] = [frame for frame in analysis['frames'] if frame['frame'] % stride == 0]
            sampled = directory/'analysis-semantic.json'
            sampled.write_text(json.dumps(analysis))
            analysis_files[video_id] = sampled
        encoder = _encoder()
        builds = {}
        for video_id, path in analysis_files.items():
            builds[video_id] = index_recording(video_id,analysis=path,index=index,encoder=encoder)
            if not workload_only:
                legacy_index(video_id,every_seconds=2,max_frames=20,index=index,encoder=encoder,output_root=OUT/'legacy')
        detailed = {}
        for profile in ([] if workload_only else ['legacy-frame',*PROFILES]):
            results = []
            for q in queries:
                start = time.perf_counter()
                if profile == 'legacy-frame':
                    rows = legacy_search(q['query'],variant='frame',text_weight=0,limit=100,
                        visual_index=index,encoder=encoder,camera_ids=['G507'])['results']
                else:
                    rows = search(q['query'],sources=profile,index=index,encoder=encoder,
                                  camera_ids=['G507'],limit=100)['results']
                relevant = q['relevant_intervals']
                expected = {(t['video_id'], bucket) for t in relevant
                            for bucket in range(math.floor(t['start_seconds']/4),
                                math.ceil(t['end_seconds']/4))}
                hits = [i for i,r in enumerate(rows,1) if any(
                    r['video_id']==t['video_id'] and max(r['start_seconds'],t['start_seconds'])
                    < min(r['end_seconds'],t['end_seconds']) for t in relevant)]
                results.append(dict(query=q['query_id'],present=q['present'],total=len(rows),
                    rank=hits[0] if hits else None,hits_at_5=sum(i<=5 for i in hits),
                    relevant_windows=len(expected),
                    seconds=time.perf_counter()-start, windows=[dict(video_id=r['video_id'],
                    start=r['start_seconds'],end=r['end_seconds'],score=r['rrf_score'], camera_id=r['camera_id'], source_sha256=r['source_sha256'],
                    relevant=ordinal in hits,channels={name:dict(similarity=entry['best_similarity'],
                        rank=entry['rank'],category=next((e.get('crop_provenance',{}).get('category')
                            for e in entry['evidence'] if e.get('crop_provenance')),None))
                        for name,entry in r['channels'].items()})
                        for ordinal,r in enumerate(rows,1)]))
            detailed[profile if isinstance(profile,str) else '+'.join(profile)] = results
        evidence = dict(annotations_sha256=hashlib.sha256(options.labels.read_bytes()).hexdigest(),
                        builds=builds,profiles=detailed,
                        settings=dict(track_fps=5, detector_imgsz=640, every_seconds=2,
                            window_seconds=4, per_source_limit=100, minimum_similarity=None,
                            category_filter=None))
        destination.write_text(json.dumps(evidence,indent=2))
        if options.name:
            return
        with patch('src.stage12.open_database',connect):
            catalog = PlaybackCatalog.from_database([Path('datasets/mevid').resolve()])
        app = create_app(catalog=catalog,store=PostgresWorkspaceStore(connect),
                         roots=[Path('datasets/mevid').resolve()])
        with patch('src.phase4_semantic.VisualIndex',return_value=index), \
                patch('src.phase4_semantic._encoder',return_value=encoder), \
                TestClient(app,base_url='http://127.0.0.1',client=('127.0.0.1',1234)) as client:
            client.post('/api/setup/admin',json=dict(display_name='Phase 4.1',
                email='phase41@example.test',password='isolated-phase41-fixture')).raise_for_status()
            query = dict(query=next(q['query'] for q in queries if q['present']),
                         camera_id='G507',semantic_sources=['frame','object','context','track'])
            initial = client.post('/api/search',json=query)
            initial.raise_for_status()
            playback = initial.json()['results'][0]['playback_url']
            assert playback
            def read():
                start = time.perf_counter()
                response = client.get(playback,headers={'Range':'bytes=0-65535'})
                assert response.status_code==206 and len(response.content)==65536
                return time.perf_counter()-start
            with ThreadPoolExecutor(max_workers=2) as pool:
                pending = pool.submit(index_recording,clips[0]['video_id'],
                    analysis=analysis_files[clips[0]['video_id']],index=index,encoder=encoder,every=1)
                concurrent = []
                while not pending.done():
                    range_call = pool.submit(read)
                    start = time.perf_counter()
                    response = client.post('/api/search',json=query)
                    response.raise_for_status()
                    concurrent.append({'search_seconds':time.perf_counter()-start,'range_seconds':range_call.result()})
                evidence['mixed'] = dict(index=pending.result(),requests=concurrent)
            destination.write_text(json.dumps(evidence,indent=2))
            first = initial.json()['results'][0]

            def reindex():
                for repeat in range(2):
                    for clip in clips:
                        video_id = clip['video_id']
                        index_recording(video_id,analysis=analysis_files[video_id],
                                        index=index,encoder=encoder,every=.5)

            evidence['browser'] = browser_check(app,client.cookies['jarvistrace_session'],
                playback,first['start_seconds']+.25,reindex)
        destination.write_text(json.dumps(evidence,indent=2))
    finally:
        with open_database() as c:
            c.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))


if __name__=='__main__':
    main()
