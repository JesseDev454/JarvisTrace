"""Offline bottle conflict check for the frozen two-camera replay."""
from tools.tapo_spatial05 import *
from src.fine_grained.d2_models import OfflineQwenVerifierAdapter
folder=Path('outputs/tapo_sequence06')
prompts6=('a bottle with a rigid container body and a narrow neck or cap',
          'shiny crumpled fabric or a satin head covering with folds')
def infer():
    folder.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    files=[Path(__file__),lab/'paired.csv',lab/'choices.json',work/'decisions.json',out/'guard.json',root/'batch.json',root/'times.json',d/'manifest.json',d/'pts.json']
    freeze={str(f):digest(f) for f in files}
    if not (folder/'freeze.json').exists():save(folder/'freeze.json',freeze)
    assert read(folder/'freeze.json')==freeze
    for check in (lab,work):
        assert all(digest(f)==h for f,h in read(check/'freeze.json').items())
    ds={r['k']:r for r in load_data()}
    model=OfflineQwenVerifierAdapter();model.load()
    for k,q,z in read(work/'decisions.json'):
        fr=z['combined']
        if q not in ('water bottle','bottle') or not fr:continue
        i,t,x,y,u,v=fr
        dest=folder/f'p{k}-{i}-{x}-{y}-{u}-{v}.json'
        if dest.exists():continue
        start=time.perf_counter()
        r=ds[k];verify(r);img=decode(r,i)
        assert t==pts[str(k)][i]
        scores=[]
        for pad in (0,.5):
            dx,dy=int((u-x)*pad),int((v-y)*pad)
            rgb=cv2.cvtColor(img[max(0,y-dy):v+dy,max(0,x-dx):u+dx],cv2.COLOR_BGR2RGB)
            scores.append([float(model.score(p,[rgb])[0]) for p in prompts6])
        assert np.isfinite(scores).all()
        save(dest,dict(k=k,fr=fr,scores=scores,seconds=time.perf_counter()-start))
        print(k,t,scores,flush=True)
    model.unload()
