from tools.tapo_spatial05 import *
from src.fine_grained.d2_models import OfflineQwenVerifierAdapter
def infer():
    ds={r['k']:r for r in load_data()}
    cv2.setNumThreads(1)
    model=OfflineQwenVerifierAdapter();model.load()
    for (k,q),fr in targets().items():
        dest=lab/f'q{k}_{q}.json'
        if dest.exists():continue
        r=ds[k];verify(r);start=time.perf_counter()
        x,y,u,v=rect(fr)
        # Same tight box, no scene outside the highlighted area.
        rgb=cv2.cvtColor(decode(r,fr[0])[y:v,x:u],cv2.COLOR_BGR2RGB)
        prompts=('a laptop computer lid, keyboard or hinge','a human torso or shoulder') if q=='laptop' else ('a chair with a visible backrest or armrest','a close-up of a human torso or shoulder')
        pair=[float(model.score(p,[rgb])[0]) for p in prompts]
        assert np.isfinite(pair).all()
        save(dest,dict(k=k,q=q,fr=fr,pair=pair,seconds=time.perf_counter()-start))
        print(k,q,flush=True)
    model.unload()
