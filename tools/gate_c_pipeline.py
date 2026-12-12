"""Isolated raw recording -> new local index -> Gate B search, without production writes."""
import json,sys,time
import torch
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.worker_integration import build_default_hybrid_engine
from src.fine_grained.gpu_manager import GPUResourceManager
from tools.gate_c_real import LABELS, ROOT, model_for


def offline_reranker(engine):
    from pathlib import Path
    adapter=engine.reranker
    path=Path.home()/'.cache/huggingface/hub'/('models--'+adapter.repo_id.replace('/','--'))/'snapshots'/adapter.revision
    if not path.is_dir():
        raise FileNotFoundError(path)
    adapter.repo_id=str(path)


def run(name,resume=False):
    target=ROOT/('run-'+name)
    if resume:
        if name!='fg' or not (target/'copy.db').exists() or (ROOT/'fg.pipeline.json').exists():
            raise ValueError('Only the interrupted FG run can be resumed')
    else:
        target.mkdir(exist_ok=False)
    labels=json.loads(LABELS.read_bytes())
    gpu=GPUResourceManager(headroom_mb=768,allow_cpu_fallback=False)
    engine=build_default_hybrid_engine(ObservationStore(target/'copy.db'),enable_deep_detector=False,enable_ocr=False,gpu_manager=gpu)
    engine.embedder=model_for(name)
    if name=='fg':
        offline_reranker(engine)
    index=[]
    if resume:
        import ast
        log=(ROOT/'fg.pipeline.log').read_bytes()
        lines=log.decode('utf-16' if log.startswith(b'\xff\xfe') else 'utf-8-sig').splitlines()
        index=[ast.literal_eval(x) for x in lines if x.startswith("{'video_id':")]
        if [x['source_sha256'] for x in index]!=[x['source_sha256'] for x in labels['clips']]:
            raise ValueError('Incomplete index')
    for clip in [] if resume else labels['clips']:
        recording=engine.index_video(clip['clip_path'],video_id=clip['video_id'],camera_id='G507',
                sample_every_seconds=2.,enable_tiles=True,enable_ocr=False,expected_sha256=clip['source_sha256'])
        index.append(recording)
        print(recording,flush=True)
    rows=[]
    for rerank in (False,True):
        for repeat in range(2):
            for q in labels['queries']:
                if q['review_status']!='verified':
                    continue
                start=time.perf_counter()
                out=engine.search_text(q['query'],video_ids=q['scope_video_ids'],camera_ids=['G507'],
                                       limit=5,rerank_top_k=5,use_reranker=rerank,enable_deep_fallback=False)
                torch.cuda.synchronize()
                ms=1000*(time.perf_counter()-start)
                results=[]
                for hit in out['accepted_results']:
                    vid=hit['video_id']
                    if vid not in q['scope_video_ids']:
                        raise ValueError('scope violation')
                    a,b=hit['start_seconds'],hit['end_seconds']
                    ok=any(y['video_id']==vid and max(a,y['start_seconds'])<min(b,y['end_seconds']) for y in q['relevant_intervals'])
                    results.append(dict(vid=vid,start=a,end=b,overlap=ok))
                rows.append(dict(q=q['query_id'],positive=q['present'],repeat=repeat,rerank=rerank,ms=ms,
                                 outcome=out['overall_outcome'],results=results))
                print(q['query_id'],repeat,rerank,round(ms),len(results),flush=True)
    (ROOT/f'{name}.pipeline.json').write_text(json.dumps(dict(index=index,rows=rows,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,evictions=gpu.status()['eviction_count']),indent=2))


if __name__=='__main__':
    if sys.argv[1] not in ('openclip','384','512','qwen','fg'):
        raise ValueError('Unknown profile')
    run(sys.argv[1], '--resume' in sys.argv)
