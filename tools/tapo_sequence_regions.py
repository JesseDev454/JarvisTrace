from tools.tapo_sequence_proposals import *
from collections import Counter
def shortlist(z,label):
    # One baseline winner plus independent regions and a change-ranked alternate.
    k=z['k']; step=z['step']
    allrows=[dict(i=int(i),t=pts[str(k)][int(i)],box=b,conf=sc,base=int(i)%step==0)
             for i,boxes in z['boxes'].items() for c,sc,b in boxes if c==label]
    for a in allrows:
        similar={x['i'] for x in allrows if x['base'] and overlap(x['box'],a['box'])>=.5}
        a['static']=len(similar)>=10
        a['support']=any(0<abs(x['t']-a['t'])<=1.1 and overlap(a['box'],x['box'])>=.25 for x in allrows)
    keep=[]
    def choose(rows,mode):
        for a in sorted(rows,key=lambda x:-x['conf']):
            if any(overlap(a['box'],x['box'])>=.45 for x in keep):continue
            keep.append(dict(a,mode=mode));break
    base=[x for x in allrows if x['base']]
    choose(base,'original')
    choose(base,'alternate')
    choose([x for x in base if not x['static']],'event')
    choose([x for x in allrows if not x['base'] and not x['static']],'extra')
    return keep

def corroborate():
    from src.fine_grained.d2_models import OfflineGroundingDINOAdapter
    import torch
    cv2.setNumThreads(1)
    model=OfflineGroundingDINOAdapter();model.load()
    for r in records:
        k=r['k'];dest=out/f'd{k}.json'
        if dest.exists():continue
        start=time.perf_counter()
        verify(r);z=read(out/f'p{k}.json')
        rows=[dict(a,label=cat) for cat in sorted(cats) for a in shortlist(z,cat)]
        indices={a['i'] for a in rows}
        single=0
        for i,rgb in sample(r,indices):
            boxes=list(detect(model,rgb,prompts))
            for a in rows:
                if i!=a['i']:continue
                label=a['label']
                a['iou']=max((overlap(b,a['box']) for c,s,b in boxes if c==label),default=0.)
                if a['iou']<.5 and label in ('water bottle','laptop','backpack') and not a['static']:
                    single+=1
                    a['single']=max((overlap(b,a['box']) for c,s,b in detect(model,rgb,[label]) if c==label),default=0.)
        write(dest,dict(k=k,rows=rows,seconds=time.perf_counter()-start,frames=len(indices),extra=single))
        print('dino',k,len(rows),len(indices),single,round(time.perf_counter()-start,1),flush=True)
    model.unload()
if __name__=='__main__':corroborate()
