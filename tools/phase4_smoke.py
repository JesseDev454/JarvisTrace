"""Run the controlled Phase 4 comparison in a disposable PostgreSQL schema."""
import json
from pathlib import Path
import time
import uuid
from unittest.mock import patch

from psycopg import sql

from src.pg_config import open_database
from src.phase4_semantic import index_recording, search
from src.stage10 import _encoder
from src.stage13_index import create_isolated_schema
from src.visual_index import VisualIndex


def main():
    import psutil
    import torch

    schema = 'stage13_phase4_test_' + uuid.uuid4().hex[:12]
    create_isolated_schema(schema)
    try:
        source = Path('scene-search-prototype/videos/test01.mp4').resolve()
        with open_database(schema=schema) as connection:
            connection.execute("""INSERT INTO video_recordings
                (video_id,local_video_path,camera_id,fps,duration_seconds)
                VALUES (%s,%s,%s,24,10)""", ('test01', str(source), 'CAM-TEST'))
        index = VisualIndex(schema=schema)
        encoder = _encoder()
        if encoder.device_str.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        config = dict(analysis=Path('outputs/phase3/test01-cuda/analysis.json'),
                      limit=12, index=index, encoder=encoder)
        result = index_recording('test01', **config)
        repeat = index_recording('test01', **config)
        assert all(v > 0 for v in result['inserted'].values()), result
        assert not any(repeat['inserted'].values()), repeat
        with open_database(schema=schema, readonly=True) as connection:
            relation = connection.execute(
                "SELECT pg_total_relation_size('visual_embeddings') AS bytes").fetchone()['bytes']
        searches = {}
        for channels in [('frame',), ('object',), ('context',), ('frame','object','context'),
                         ('frame','object','context','track')]:
            start = time.perf_counter()
            run = search('black backpack', sources=channels, index=index, encoder=encoder,
                         camera_ids=['CAM-TEST'])
            searches['+'.join(channels)] = dict(seconds=time.perf_counter()-start,
                windows=run['total'], ranges=[[r['start_seconds'],r['end_seconds']] for r in run['results']],
                first_reviewed_window_rank=next((rank for rank, row in enumerate(run['results'], 1)
                    if row['start_seconds'] == 4 and row['end_seconds'] == 8), None))
        assert search('black backpack', sources=['frame'], index=index, encoder=encoder,
                      camera_ids=['OTHER'])['total'] == 0
        with open_database(schema=schema) as connection:
            connection.execute("""INSERT INTO video_recordings
                (video_id,local_video_path,camera_id,fps,duration_seconds)
                VALUES (%s,%s,%s,24,10)""", ('frames-only', str(source), 'FALLBACK'))
        fallback = index_recording('frames-only', limit=2, index=index, encoder=encoder)
        assert fallback['inserted'] == dict(frame=2, object=0, context=0, track=0)
        assert search('black backpack', sources=['frame','object','track'], index=index,
                      encoder=encoder, camera_ids=['FALLBACK'])['total'] > 0
        from fastapi.testclient import TestClient
        from src.stage12 import PlaybackCatalog, create_app
        from src.stage12_workspace import PostgresWorkspaceStore

        def connect(**kwargs):
            return open_database(schema=schema, **kwargs)

        with patch('src.stage12.open_database', connect):
            catalog = PlaybackCatalog.from_database([source.parent])
        app = create_app(catalog=catalog, store=PostgresWorkspaceStore(connect))
        with patch('src.phase4_semantic.VisualIndex', return_value=index), \
                patch('src.phase4_semantic._encoder', return_value=encoder), \
                TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 1234)) as client:
            client.post('/api/setup/admin', json=dict(display_name='Phase Four',
                email='phase4@example.test', password='isolated-phase-four-fixture')).raise_for_status()
            first = client.post('/api/search', json=dict(query='black backpack',
                camera_id='CAM-TEST', semantic_sources=['frame','object','context','track'], limit=1))
            first.raise_for_status()
            page = first.json()
            assert page['next_offset'] == 1
            result_row = page['results'][0]
            assert client.get(result_row['playback_url'], headers={'Range':'bytes=0-7'}).status_code == 206
            urls = [e['evidence_url'] for channel in result_row['channels'].values()
                    for e in channel['evidence'] if e.get('evidence_url')]
            assert urls and client.get(urls[0]).status_code == 200
        print(json.dumps(dict(index=result, reindex=repeat, queries=searches,
            frames_only=fallback,
            api=dict(search_status=200, playback_status=206, thumbnail_status=200),
            relation_bytes=relation, process_rss_bytes=psutil.Process().memory_info().rss,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if encoder.device_str.startswith('cuda') else None),
            indent=2))
    finally:
        with open_database() as connection:
            connection.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))


if __name__ == '__main__':
    main()
