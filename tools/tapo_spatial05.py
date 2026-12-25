"""Read only offline recheck of deployed-in-research winners, never reads labels."""
from tools.tapo_probe04 import *
lab=Path("outputs/tapo_sequence05")
weights=Path("../../group8-visual-asset-retrieval/yolo11m.pt").resolve()
def targets():
    return {(k,q):a['combined'] for k,q,a in read(work/'decisions.json') if a['combined'] and q in ('chair','black plastic chair','laptop')}
def rect(fr):
    return fr[2:]
from tools.tapo_rules import cov
def decode(r,i):
    c=cv2.VideoCapture(r['path'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
    try:
        c.set(1,i);ok,img=c.read()
        assert ok and abs(c.get(0)/1000-pts[str(r['k'])][i])<.001
        return img
    finally:c.release()
def neighbors(k,fr,cat):
    i=fr[0];folder=out if k<1000 else root/'scores'
    boxes=read(folder/f'p{k}.json')['boxes']
    hits=[]
    for j,z in boxes.items():
        if abs(pts[str(k)][int(j)]-fr[1])<2:continue
        for c,s,b in z:
            if c!=cat or overlap(rect(fr),b)<.4:continue
            hits.append((int(j),b,s))
    if not hits:return []
    best=max(hits,key=lambda h:(h[1][3]-h[1][1])*h[2]**.5)
    return [best]
def run():
    from ultralytics import YOLO
    lab.mkdir(exist_ok=True)
    freeze={str(f):digest(f) for f in [Path(__file__),weights,work/'decisions.json',work/'paired.csv',root/'batch.json',root/'times.json',d/'manifest.json']}
    if not (lab/'freeze.json').exists():save(lab/'freeze.json',freeze)
    assert read(lab/'freeze.json')==freeze
    ds={r['k']:r for r in load_data()}
    model=YOLO(str(weights))
    for (k,q),fr in targets().items():
        dest=lab/f'y{k}_{q}.json'
        if dest.exists():continue
        r=ds[k];verify(r);start=time.perf_counter()
        rows=[]
        for i,b,s in [(fr[0],fr[2:],None)]+neighbors(k,fr,'laptop' if q=='laptop' else 'chair'):
            img=decode(r,i)
            z=model.predict(img,device=0,conf=.15,imgsz=960,verbose=False,save=False)[0]
            boxes=[[z.names[int(c)],round(float(sc),5),list(map(round,bb))] for *bb,sc,c in z.boxes.data.cpu().tolist() if z.names[int(c)] in ('person','chair','couch','laptop','tv','cell phone','book')]
            rows.append(dict(i=i,t=pts[str(k)][i],b=b,objects=boxes))
        save(dest,dict(k=k,q=q,frames=rows,seconds=time.perf_counter()-start))
        print(k,q,len(rows),flush=True)
if __name__=='__main__':run()
