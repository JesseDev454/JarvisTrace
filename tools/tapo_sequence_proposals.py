from pathlib import Path
import cv2, json, hashlib, time, sys
import numpy as np
from tools.tapo_light_agreement import detect, overlap
d=Path('outputs/tapo_sequence01')
out=Path('outputs/tapo_sequence02')
def read(p): return json.loads(p.read_text())
def write(p,obj):
    with p.open('x') as f: json.dump(obj,f,indent=1)
manifest=read(d/'manifest.json')
pts=read(d/'pts.json')
records=sorted(manifest['clips'],key=lambda x:x['k'] not in (16,17))
prompts=manifest['prompts']
cats=set(c for _,c in manifest['queries'])
def verify(r):
    with open(r['path'],'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha']
def sample(r,indices):
    if not indices:return
    cap=cv2.VideoCapture(r['path'])
    try:
        for i in range(max(indices)+1):
            assert cap.grab()
            if i in indices:
                ok,bgr=cap.retrieve()
                assert ok and abs(cap.get(0)/1000-pts[str(r['k'])][i])<.001
                yield i,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:cap.release()

def proposals():
    from src.fine_grained.d2_models import OfflineOmDetTurboAdapter
    import torch
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True)
    freeze={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [d/'fresh.json',d/'manifest.json',d/'review.csv',d/'pts.json']}
    if not (out/'freeze.json').exists():write(out/'freeze.json',freeze)
    assert read(out/'freeze.json')==freeze
    model=OfflineOmDetTurboAdapter()
    model.load()
    for r in records:
        k=r['k']; dest=out/f'p{k}.json'
        if dest.exists():continue
        start=time.perf_counter()
        verify(r)
        times=pts[str(k)]
        step=round(1/times[1])
        base=set(range(0,len(times),step))
        prev=None; change={}; candidates={}
        for i,rgb in sample(r,base):
            gray=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(160,90),interpolation=cv2.INTER_AREA)
            if prev is not None:
                delta=cv2.absdiff(gray,prev)
                change[i-step//2]=round(float(np.mean(np.minimum(delta,80))),3)
            prev=gray
            candidates[i]=list(detect(model,rgb,prompts))
        extra=set(sorted(change,key=change.get,reverse=True)[:12])
        for i,rgb in sample(r,extra):candidates[i]=list(detect(model,rgb,prompts))
        write(dest,dict(k=k,step=step,change=change,boxes=candidates,seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20))
        print(k,len(candidates),round(time.perf_counter()-start,1),flush=True)
    model.unload()
if __name__=='__main__':proposals()
