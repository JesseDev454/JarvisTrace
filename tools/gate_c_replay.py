"""Recheck Gate C index results from private copies in independent processes."""
import sqlite3,sys,time,json,subprocess
from pathlib import Path
from tools.gate_c_pipeline import offline_reranker
from tools.gate_c_real import ROOT,LABELS,model_for,relevant,torch
from src.fine_grained.worker_integration import build_default_hybrid_engine
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.gpu_manager import GPUResourceManager


def run(name):
    source=ROOT/('run-'+name)/'copy.db'
    dest=ROOT/(name+'-recheck.db')
    if dest.exists():
        raise FileExistsError(dest)
    with sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True) as src,sqlite3.connect(dest) as copy:
        src.backup(copy)
    gpu=GPUResourceManager(headroom_mb=768,allow_cpu_fallback=False)
    engine=build_default_hybrid_engine(ObservationStore(dest),enable_ocr=False,enable_deep_detector=False,gpu_manager=gpu)
    engine.embedder=model_for(name)
    if name=='fg':
        offline_reranker(engine)
    qs=[q for q in json.loads(LABELS.read_bytes())['queries'] if q['review_status']=='verified']
    rows=[]
    for trial in range(3):
        before=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader']).decode().strip()
        for q in (qs[::-1] if trial==1 else qs):
            start=time.perf_counter()
            # The frozen worker reserves only 700 MiB for any encoder. Qwen needs over 4 GiB.
            if name=="qwen":
                gpu.unload("reranker:"+engine.reranker.model_id)
            out=engine.search_text(q['query'],camera_ids=['G507'],video_ids=q['scope_video_ids'],limit=5,
                                   use_reranker=True,rerank_top_k=5,enable_deep_fallback=False)
            torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1000
            hits=[]
            for result in out['accepted_results']:
                vid=result['video_id']
                if vid not in q['scope_video_ids']:
                    raise ValueError(vid)
                table,key=('fg_observations','observation_id') if result['source_channel']=='object_observation' else ('fg_frames','frame_id')
                ts=copy.execute(f'SELECT timestamp_s FROM {table} WHERE {key}=? AND video_id=?',(result['observation_id'],vid)).fetchone()[0]
                if not result['start_seconds']<=ts<result['end_seconds']:
                    raise ValueError('timestamp mismatch')
                hits.append(dict(vid=vid,time=ts,interval_hit=relevant(q,vid,ts),bbox=result['bbox_xyxy'],
                                 channel=result['source_channel'],file=Path(result['crop_path']).name))
            rows.append(dict(trial=trial,q=q['query_id'],ms=ms,hits=hits,before=before))
        print(name,trial,flush=True)
    (ROOT/(name+'.recheck.json')).write_text(json.dumps(dict(rows=rows,peak_mib=torch.cuda.max_memory_allocated()/2**20),indent=2))


if __name__=='__main__':
    if sys.argv[1] not in ('384','512','openclip','qwen','fg'):
        raise ValueError('unknown profile')
    run(sys.argv[1])
