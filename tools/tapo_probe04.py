"""Offline additional frame probes. No access to reviewed output labels."""
from tools.tapo_batch03 import *
from tools.tapo_sequence_guard import guard
from tools.tapo_sequence_compare import ranking
work=Path('outputs/tapo_sequence04')
probe={
'water bottle':('a drinking bottle with a cap and a cylindrical body','foil or clothing'),
'chair':('a chair with a backrest and a seat, including an upholstered armchair','a wire or clothes hanger'),
'backpack':('a backpack with straps, handle or zipper','a pair of shoes or slippers'),
'laptop':('a notebook computer with a hinged lid or keyboard base','a handheld touchscreen tablet or smartphone')}
def load_data():
    pts.update(read(root/'times.json'))
    return records+read(root/'batch.json')
def plans(r):
    k=r['k'];folder=out if k<1000 else root/'scores'
    rows=read(folder/f'v{k}.json')['rows'];closed=read(folder/f'closed{k}.json')['rows']
    tasks={}
    for q,cat in manifest['queries']:
        z=guard(rows,q,cat,closed)
        candidate=z[0] if z else None
        action={'before':candidate}
        if cat=='laptop' and candidate:
            action.update(test=candidate,idx=candidate['i'],box=candidate['box'])
        if q in ('bottle','water bottle','chair','backpack'):
            first=ranking(rows,q,cat,original=True)
            if first and not z:
                a=first[0];s=a['scores'][q]
                if a['static'] and a['support'] and a['iou']>=.7 and s['tight']>=.95 and s['specific']>=.65:
                    regions=read(folder/f'p{k}.json')
                    support=[(abs(pts[str(k)][int(j)]-a['t']),int(j),b)
                        for j,boxes in regions['boxes'].items() if int(j)%regions['step']==0
                        for c,conf,b in boxes if c==cat and overlap(a['box'],b)>=.65 and conf>=.25]
                    distant=[x for x in support if x[0]>=3]
                    if distant:
                        _,i,b=min(distant)
                        action.update(test=a,idx=i,box=b)
        tasks[q]=action
    return tasks
def infer():
    from src.fine_grained.d2_models import OfflineQwenVerifierAdapter
    cv2.setNumThreads(1)
    work.mkdir(exist_ok=True)
    model=OfflineQwenVerifierAdapter()
    data=load_data()
    freeze={str(f):digest(f) for f in [Path(__file__),root/'batch.json',root/'results.json',root/'review.csv',out/'guard.json',root/'times.json']}
    assert all(digest(f)==h for f,h in read(root/'freeze.json').items())
    if not (work/'freeze.json').exists():save(work/'freeze.json',freeze)
    assert read(work/'freeze.json')==freeze
    model.load()
    for r in data:
        k=r['k'];dest=work/f'e{k}.json'
        if dest.exists():continue
        start=time.perf_counter()
        verify(r);tasks=plans(r);cache={};scores={}
        for i in sorted({a['idx'] for a in tasks.values() if 'test' in a}):
            cap=cv2.VideoCapture(r['path'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
            try:
                cap.set(1,i);ok,bgr=cap.read()
                assert ok and abs(cap.get(0)/1000-pts[str(k)][i])<.001,(k,i)
            finally:cap.release()
            for q,cat in manifest['queries']:
                a=tasks[q]
                if a.get('idx')!=i:continue
                x,y,u,v=a['box'];dx,dy=(u-x)//8,(v-y)//8
                rgb=cv2.cvtColor(bgr[max(0,y-dy):v+dy,max(0,x-dx):u+dx],cv2.COLOR_BGR2RGB)
                key=(i,x,y,u,v,cat)
                if key not in cache:
                    cache[key]=[float(model.score(prompt,[rgb])[0]) for prompt in probe[cat]]
                    assert np.isfinite(cache[key]).all()
                scores[q]=dict(i=i,box=a['box'],pair=cache[key])
        save(dest,dict(k=k,scores=scores,seconds=time.perf_counter()-start))
        if scores or k%20==0:print(k,list(scores),round(time.perf_counter()-start,2),flush=True)
    model.unload()
