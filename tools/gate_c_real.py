"""Gate C development-only R2 retrieval and late fusion. No production writes."""
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from tools.gate_c_compare import ROOT, model_for
from tools.gate_c_integrity import check
from tools.rd_bench_retrieval import REPO_DATA

LABELS=REPO_DATA/'datasets/mevid/G507/evaluation/validation_round2/annotations.confirmed.json'
DB=Path('outputs/rd_benchmarks/real_cctv_hybrid.sqlite3')


def inputs():
    labels=json.loads(LABELS.read_bytes())
    queries=[q for q in labels['queries'] if q['review_status']=='verified']
    paths=[]
    db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        for clip in labels['clips']:
            vid=clip['video_id']
            check(Path(clip['clip_path']),clip['source_sha256'])
            for table,column,where,kind in [
                    ('fg_frames','frame_path',"tile_id='full'",'frame'),
                    ('fg_observations','crop_path',"category IN ('backpack','handbag','suitcase')",'crop')]:
                sql=f'SELECT timestamp_s,{column} FROM {table} WHERE video_id=? AND source_sha256=? AND {where} ORDER BY timestamp_s,{column}'
                for t,p in db.execute(sql,(vid,clip['source_sha256'])):
                    paths.append((vid,t,kind,Path(p)))
    finally:
        db.close()
    if len(paths)!=175 or len(queries)!=5:
        raise ValueError((len(paths),len(queries)))
    return paths,queries


def relevant(q,vid,t):
    return any(r['video_id']==vid and r['start_seconds']<=t<r['end_seconds'] for r in q['relevant_intervals'])


def order(paths,scores,scope):
    ranked={}
    for kind in ['frame','crop']:
        top={}
        for i,(vid,t,k,_) in enumerate(paths):
            if vid in scope and k==kind:
                key=(vid,int(t//4))
                if key not in top or scores[i]>scores[top[key]]:
                    top[key]=i
        ranked[kind]=dict(sorted(top.items(),key=lambda x:-scores[x[1]]))
    fused={}
    for hits in ranked.values():
        for rank,key in enumerate(hits,1):
            fused[key]=fused.get(key,0)+1/(60+rank)
    ranked['rrf']={key:(ranked['crop'][key] if key in ranked['crop'] else ranked['frame'][key])
                   for key in sorted(fused,key=lambda x:-fused[x])}
    return ranked


def run(name):
    paths,qs=inputs()
    gallery=[]
    digest=hashlib.sha256()
    for vid,t,k,p in paths:
        digest.update(hashlib.sha256(p.read_bytes()).digest())
        with Image.open(p) as im:
            gallery.append(im.convert('RGB'))
    model=model_for(name)
    start=time.perf_counter()
    model.load()
    torch.cuda.synchronize()
    load=time.perf_counter()-start
    start=time.perf_counter()
    vectors=np.vstack([model.encode_images([im]) for im in gallery])
    torch.cuda.synchronize()
    index=time.perf_counter()-start
    rows=[]
    for q in qs:
        for repeat in range(2):
            start=time.perf_counter()
            scores=(model.encode_texts([q['query']])@vectors.T)[0]
            if not np.isfinite(scores).all():
                raise ValueError('invalid embedding')
            ranked=order(paths,scores,q['scope_video_ids'])
            elapsed=1000*(time.perf_counter()-start)
            result={}
            for k,ordered in ranked.items():
                result[k]=[dict(i=i,vid=paths[i][0],time=paths[i][1],hit=relevant(q,*paths[i][:2])) for i in list(ordered.values())[:5]]
            if repeat and rows[-1]['results']!=result:
                raise ValueError('unstable order')
            rows.append(dict(q=q['query_id'],positive=q['present'],repeat=repeat,ms=elapsed,results=result))
    out=dict(model=name,load_s=load,index_s=index,items_s=len(paths)/index,peak_mib=torch.cuda.max_memory_allocated()/2**20,
             digest=digest.hexdigest(),labels=hashlib.sha256(LABELS.read_bytes()).hexdigest(),
             warm_ms=float(np.median([r['ms'] for r in rows if r['repeat']])))
    print(out)
    (ROOT/f'{name}.real.json').write_text(json.dumps(dict(**out,rows=rows),indent=2))


if __name__=='__main__':
    run(sys.argv[1])
