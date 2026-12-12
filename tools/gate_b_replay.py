"""Re-score only the existing R9 diagnostic data in a private copy."""
from pathlib import Path
import sys, json, sqlite3, time, subprocess
from src.fine_grained.observation_store import ObservationStore
from src.fine_grained.worker_integration import build_default_hybrid_engine
from src.fine_grained.gpu_manager import GPUResourceManager
from tools.rd_eval_hybrid_e2e import REPO_DATA, interval_overlaps
import torch

def run(headroom, name, rerank=True):
    torch.set_num_threads(6)
    root=Path('outputs/gateB')/name
    root.mkdir(exist_ok=False)
    db=Path('outputs/rd_benchmarks/real_cctv_hybrid.sqlite3')
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(root/'copy.db') as dest:
        src.backup(dest)
    gpu=GPUResourceManager(headroom_mb=headroom, allow_cpu_fallback="--require-gpu" not in sys.argv)
    engine=build_default_hybrid_engine(ObservationStore(root/'copy.db'),gpu_manager=gpu,enable_ocr=False)
    rows=[]
    for col,path in [('G507_ABC','outputs/stage13/provisional_abc_01/annotations.verified.json'),
                     ('JT_VAL','outputs/stage-6-5-3-2/untouched-validation/annotations.verified.json'),
                     ('G507_R2','datasets/mevid/G507/evaluation/validation_round2/annotations.confirmed.json')]:
        for q in json.loads((REPO_DATA/path).read_text(encoding='utf8'))['queries']:
            if q.get('review_status')!='verified':
                continue
            qid=col+'_'+q['query_id']
            snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader']).decode().strip()
            t=time.perf_counter()
            res=engine.search_text(q['query'], video_ids=q['scope_video_ids'],limit=10,use_reranker=rerank,rerank_top_k=5,enable_deep_fallback=False)
            ms=round((time.perf_counter()-t)*1000,2)
            ranks=[i for i,x in enumerate(res['accepted_results'],1) if any(x['video_id']==v['video_id'] and interval_overlaps(x['start_seconds'],x['end_seconds'],float(v['start_seconds']),float(v['end_seconds'])) for v in q.get('relevant_intervals',[]))]
            if "--require-gpu" in sys.argv and not any(
                    m["model_id"].startswith("reranker:") for m in gpu.status()["loaded_models"]):
                raise RuntimeError("Reranker was not resident")
            row=dict(id=qid,positive=q['present'],ranks=ranks,n=res['accepted_count'],ms=ms,before=snapshot,
                reranker=engine.reranker.device,evictions=gpu.status()['eviction_count'])
            print(row,flush=True)
            rows.append(row)
            (root/(qid+'.json')).write_text(json.dumps(res,indent=2))
            (root/'summary.json').write_text(json.dumps(dict(headroom=headroom,rows=rows,gpu=gpu.status()),indent=2))
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2], "--no-rerank" not in sys.argv)
