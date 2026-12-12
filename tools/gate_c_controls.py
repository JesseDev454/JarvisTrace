"""Controlled 25-query crop-only stress test. Never credit an action from a still."""
import hashlib
import json
import sys
import time
import numpy as np
from PIL import Image
import torch
from tools.gate_c_compare import CTRL_MANIFEST, ROOT, model_for, _load_crops


def run(name):
    base=json.loads((ROOT/(name+'.scores.json')).read_bytes())
    if hashlib.sha256(CTRL_MANIFEST.read_bytes()).hexdigest()!=base['manifest']:
        raise ValueError('dataset changed')
    queries=json.loads(CTRL_MANIFEST.read_bytes())['queries']
    crops=_load_crops()
    ids=[x['object_id'] for x in crops]
    if len(queries)!=25 or len(set(ids))!=21:
        raise ValueError('incomplete')
    model=model_for(name)
    model.load()
    vectors=[]
    quality={}
    for x in crops:
        image=x['crop_rgb']
        key=x['object_id']
        if hashlib.sha256(image.tobytes()).hexdigest()!=base['crops'][key]:
            raise ValueError(key)
        quality[key]=dict(quality=x['quality'],condition=x['condition'],video=x['video_id'])
        vectors.append(model.encode_images([Image.fromarray(image)]))
    matrix=np.vstack(vectors)
    rows=[]
    for q in queries:
        allowed=[i for i,x in enumerate(crops) if 'scope_videos' not in q or x['video_id'] in q['scope_videos']]
        start=time.perf_counter()
        values=(model.encode_texts([q['query']])@matrix.T)[0]
        torch.cuda.synchronize()
        if not np.isfinite(values).all():
            raise ValueError(q)
        order=sorted(allowed,key=lambda i:-float(values[i]))
        ranks=[sum(values[j]>=values[i] for j in allowed) for i in allowed if ids[i] in q['target_object_ids']]
        if bool(ranks)!=q['present']:
            raise ValueError(q)
        rows.append(dict(query=q,rank=int(min(ranks)) if ranks else None,order=[ids[i] for i in order],
                         scores=[float(values[i]) for i in order],ms=1000*(time.perf_counter()-start)))
    (ROOT/(name+'.controls.json')).write_text(json.dumps(dict(quality=quality,rows=rows),indent=2))


if __name__=='__main__':
    run(sys.argv[1])
