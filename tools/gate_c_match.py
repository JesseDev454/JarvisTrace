"""Direct reference-to-crop choices on the original R6 hard pairs."""
from tools.gate_c_integrity import ROOT, load
from tools.rd_bench_instance_matching import HARD_DISTRACTOR_PAIRS, _load_gallery_and_refs
from src.eval_lab.adapters.matching_seg_track import LightGlueALIKEDMatcher,OpenCVLocalMatcher
from PIL import Image
import cv2
import numpy as np
import time,sys,json,torch


def matcher(name,device):
    if name=='sift':
        model=OpenCVLocalMatcher()
    elif name in ('lightglue','aliked'):
        model=LightGlueALIKEDMatcher(device=device)
        model.load()
        if name=='aliked':
            def descriptors(a,b):
                # Mutual nearest neighbour using ALIKED descriptors alone.
                a,b=[model._extractor.extract(model._to_tensor(x))['descriptors'][0] for x in (a,b)]
                if not len(a) or not len(b):
                    return 0.
                s=a@b.T
                best=s.argmax(1)
                mask=s.argmax(0)[best]==torch.arange(len(a),device=a.device)
                return float(s.max(1).values[mask].sum()/max(len(a),len(b)))
            return descriptors
    elif name=='roma':
        from romatch import roma_indoor
        model=roma_indoor(device=device,weights=load('roma_indoor.pth'),dinov2_weights=load('dino.pth'),
                          use_custom_corr=False,amp_dtype=torch.float16 if device=='cuda' else torch.float32)
        def dense(a,b):
            _,certainty=model.match(Image.fromarray(a),Image.fromarray(b),device=device)
            return float(certainty.float().mean())
        return dense
    else:
        raise ValueError(name)
    return lambda a,b:float(model.match(a,b).score)


@torch.inference_mode()
def run(name,device):
    torch.manual_seed(12)
    cv2.setNumThreads(2)
    refs,gallery=_load_gallery_and_refs()
    start=time.perf_counter()
    score=matcher(name,device)
    load_s=time.perf_counter()-start
    pairs=list(dict.fromkeys((a,k) for a,b in HARD_DISTRACTOR_PAIRS for k in (a,b)))
    times=[]
    values={}
    for a,b in pairs:
        start=time.perf_counter()
        value=score(refs[a],gallery[b]['rgb'])
        if not np.isfinite(value):
            raise ValueError('Invalid score')
        times.append(1000*(time.perf_counter()-start))
        values[a,b]=value
        print(a,b,value,flush=True)
    rows=[dict(source=a,distractor=b,correct=values[a,a],other=values[a,b],hit=values[a,a]>values[a,b])
          for a,b in HARD_DISTRACTOR_PAIRS]
    out=dict(model=name,device=device,load_s=load_s,hits=sum(x['hit'] for x in rows),
             peak_mib=torch.cuda.max_memory_allocated()/2**20,median_ms=float(np.median(times)),pairs_s=len(times)*1000/sum(times))
    print(out)
    (ROOT/f'{name}-{device}.match.json').write_text(json.dumps(dict(**out,rows=rows,ms=times),indent=2))


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
