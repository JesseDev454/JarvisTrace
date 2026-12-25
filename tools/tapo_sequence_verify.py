from tools.tapo_sequence_proposals import *
import torch
# A second look includes enough surroundings to compare size and shape.
details={
 'laptop':('a full-sized laptop computer, open or closed, with a broad rigid rectangular lid or keyboard base','a handheld mobile phone or smartphone'),
 'water bottle':('a drinking water bottle with a recognizable bottle body and neck or cap','a cable or wall fixture'),
 'bottle':('a bottle with a recognizable bottle body and neck or cap','a cable or wall fixture'),
 'chair':('a freestanding chair with a seat and backrest','a padded sofa or upholstered armchair'),
 'black plastic chair':('a clearly black molded plastic chair with a seat and backrest','a padded sofa or upholstered armchair'),
 'backpack':('a backpack with visible fabric bag body and straps or zippered compartments','a piece of clothing or loose cables'),
 'acoustic guitar':('an acoustic guitar with strings and a neck',''),
 'red wheeled suitcase':('a red suitcase with wheels','')}
def infer():
    from src.fine_grained.d2_models import OfflineQwenVerifierAdapter
    cv2.setNumThreads(1)
    model=OfflineQwenVerifierAdapter()
    start=time.perf_counter();model.load()
    print('load',time.perf_counter()-start,flush=True)
    for r in records:
        k=r['k'];dest=out/f'v{k}.json'
        if dest.exists():continue
        start=time.perf_counter();verify(r)
        rows=read(out/f'd{k}.json')['rows']
        selected=[a for a in rows if max(a['iou'],a.get('single',0))>=.5]
        cache={}
        def score(query,img):
            key=(query,hashlib.sha256(img.tobytes()).hexdigest())
            if key not in cache:
                val=model.score(query,[img])[0]
                assert np.isfinite(val)
                cache[key]=float(val)
            return cache[key]
        for i,rgb in sample(r,{a['i'] for a in selected}):
            for a in selected:
                if i!=a['i']:continue
                x,y,u,v=a['box']; tight=rgb[y:v,x:u].copy()
                dx,dy=(u-x)//3,(v-y)//3
                wider=rgb[max(0,y-dy):v+dy,max(0,x-dx):u+dx].copy()
                a['scores']={}
                for query,cat in manifest['queries']:
                    if cat!=a['label']:continue
                    s=score(query,tight)
                    evidence={'tight':s}
                    if s>.50:
                        desc,other=details[query]
                        evidence['specific']=score(desc,wider)
                        if other:evidence['distractor']=score(other,wider)
                    a['scores'][query]=evidence
        write(dest,dict(k=k,rows=rows,calls=len(cache),seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20))
        print('verify',k,len(selected),len(cache),round(time.perf_counter()-start,1),flush=True)
    model.unload()
if __name__=='__main__':infer()
