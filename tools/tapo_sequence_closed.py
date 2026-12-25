from tools.tapo_sequence_proposals import *
from tools.tapo_sequence_verify import details
from src.fine_grained.d2_models import OfflineQwenVerifierAdapter
def infer():
    cv2.setNumThreads(1)
    model=OfflineQwenVerifierAdapter()
    model.load()
    for r in records:
        k=r['k']
        dest=out/f'closed{k}.json'
        if dest.exists():continue
        verify(r)
        start=time.perf_counter()
        rows=[a for a in read(out/f'v{k}.json')['rows'] if a['label']=='laptop' and 'scores' in a]
        step=round(.24/pts[str(k)][1])
        idx={a['i']+j for a in rows for j in (-step,0,step) if 0<=a['i']+j<len(pts[str(k)])}
        for i,rgb in sample(r,idx):
            for a in rows:
                if abs(i-a['i']) not in (0,step):continue
                x,y,u,v=a['box']
                dx,dy=(u-x)//8,(v-y)//8
                wide=rgb[max(0,y-dy):v+dy,max(0,x-dx):u+dx].copy()
                scores=[float(model.score(prompt,[wide])[0]) for prompt in ('a closed laptop computer','a handheld mobile phone or smartphone')]
                assert np.isfinite(scores).all()
                a.setdefault('context',[]).append([i,*scores])
        write(dest,dict(rows=rows,seconds=time.perf_counter()-start))
        for a in rows:print(k,a['t'],[[round(x,3) for x in c] for c in a['context']],flush=True)
    model.unload()
if __name__=='__main__':infer()
