"""Isolated Gate D. Index actual fixture videos through the frozen engine, never inject labels."""
import json
import sqlite3
import sys
import time
from pathlib import Path

import torch

from tools.gate_c_compare import CTRL_MANIFEST, model_for
from tools.gate_c_integrity import check
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.worker_integration import build_default_hybrid_engine
from src.fine_grained.gpu_manager import GPUResourceManager

ROOT = Path('outputs/GateD')


def run(name):
    if name not in ('384','512','openclip'):
        raise ValueError(name)
    manifest=json.loads(check(CTRL_MANIFEST,json.loads(Path('outputs/GateC/openclip.scores.json').read_bytes())['manifest']).read_bytes())
    path=ROOT/name
    path.mkdir(exist_ok=False)
    db=path/'index.db'
    gpu=GPUResourceManager(headroom_mb=768,allow_cpu_fallback=False)
    eng=build_default_hybrid_engine(ObservationStore(db),enable_ocr=False,enable_deep_detector=False,gpu_manager=gpu)
    eng.embedder=model_for(name)
    index=[]
    for c in manifest['clips']:
        result=eng.index_video(c['clip_path'],video_id=c['video_id'],camera_id='CONTROLLED',sample_every_seconds=1.,
                               enable_tiles=True,enable_ocr=False,expected_sha256=c['source_sha256'])
        index.append(result)
        print(result,flush=True)
    rows=[]
    with sqlite3.connect(db) as con:
        for rerank in (False,True):
            for q in manifest['queries']:
                ids=q.get('scope_videos',[c['video_id'] for c in manifest['clips']])
                start=time.perf_counter()
                out=eng.search_text(q['query'],camera_ids=['CONTROLLED'],video_ids=ids,limit=5,rerank_top_k=5,
                                    use_reranker=rerank,enable_deep_fallback=False)
                torch.cuda.synchronize()
                elapsed=1000*(time.perf_counter()-start)
                candidates=[]
                for hit in out['all_candidates']:
                    if hit['video_id'] not in ids:
                        raise ValueError('scope')
                    table,key=('fg_observations','observation_id') if hit['source_channel']=='object_observation' else ('fg_frames','frame_id')
                    t,=con.execute(f'SELECT timestamp_s FROM {table} WHERE {key}=? AND video_id=?',(hit['observation_id'],hit['video_id'])).fetchone()
                    candidates.append(dict(time=t,**{k:hit.get(k) for k in ['video_id','source_channel','observation_id','category',
                        'track_id','accepted','bbox_xyxy','match_outcome','channels','evidence_hits','contradictions']}))
                rows.append(dict(q=q['query_id'],rerank=rerank,ms=elapsed,candidates=candidates))
                print(q['query_id'],rerank,out['overall_outcome'],flush=True)
    (ROOT/(name+'.json')).write_text(json.dumps(dict(index=index,rows=rows,peak_mib=torch.cuda.max_memory_allocated()/2**20),indent=2))


if __name__=='__main__':
    run(sys.argv[1])
