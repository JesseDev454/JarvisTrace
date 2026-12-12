"""Extract identical detector proposals and object-bound evidence for all encoders."""
import hashlib
import json
import time
import sys
from pathlib import Path

import cv2
import torch
import numpy as np
from PIL import Image
from tools.gate_c_integrity import check
from tools.gate_c_compare import CTRL_MANIFEST, model_for
from tools.gate_c_strict import iou
from tools.gate_d_pipeline import ROOT
from src.eval_lab.quality import assess_observation_quality

PROMPTS = ['backpack','bag','laptop','book','notebook','textbook','phone','water bottle','earbud case',
           'power bank','charger','wallet','chair','suitcase','umbrella','person']


def manifest():
    pin=json.loads(Path('outputs/GateC/openclip.scores.json').read_bytes())['manifest']
    return json.loads(check(CTRL_MANIFEST,pin).read_bytes())


def write(name, data, start):
    torch.cuda.synchronize()
    with (ROOT/(name+'.json')).open('x') as f:
        json.dump(dict(rows=data,seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20),f,indent=1)
    print(name,len(data),flush=True)


def read(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())['rows']


def detector():
    from src.eval_lab.adapters.detectors import OmDetTurboDetectorAdapter
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,OmDetTurboConfig
    model=OmDetTurboDetectorAdapter()
    root=Path.home()/'.cache/huggingface/hub'/('models--'+model.repo_id.replace('/','--'))/'snapshots'/model.revision
    cfg=json.loads((root/'config.json').read_bytes())
    kwargs=cfg.pop('backbone_kwargs')
    config=OmDetTurboConfig.from_dict(cfg)
    if config.backbone_config.backbone!=cfg['backbone'] or any(getattr(config.backbone_config,k)!=v for k,v in kwargs.items()):
        raise ValueError('backbone settings')
    model._processor=AutoProcessor.from_pretrained(root,local_files_only=True)
    model._model=AutoModelForZeroShotObjectDetection.from_pretrained(root,config=config,local_files_only=True).cuda().eval()
    return model


def propose(expanded=False):
    start=time.perf_counter()
    model=detector()
    if expanded:
        from src.eval_lab.adapters.detectors import GroundingDINODetectorAdapter
        from tools.rd_bench_detectors import UNFAMILIAR_PORTABLE_PROMPTS
        dino=GroundingDINODetectorAdapter(local_files_only=True)
        dino.load()
    rows=[]
    for clip in manifest()['clips']:
        vid=clip['video_id']
        cap=cv2.VideoCapture(str(check(Path(clip['clip_path']),clip['source_sha256'])))
        try:
            for idx in range(48):
                ok,img=cap.read()
                if not ok:
                    raise ValueError(vid)
                if idx%16:
                    continue
                rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
                h,w=rgb.shape[:2]
                proposals=sorted(model.detect(rgb,PROMPTS,.18),key=lambda d:-d.confidence)
                if expanded:
                    # Keep all original proposals. Add specialist and open-vocabulary proposals in fixed order.
                    proposals.extend(sorted(model.detect(rgb,UNFAMILIAR_PORTABLE_PROMPTS,.18),key=lambda d:-d.confidence))
                    proposals.extend(sorted(dino.detect(rgb,PROMPTS,.18),key=lambda d:-d.confidence))
                accepted=[]
                for det in proposals:
                    x,y,r,b=[int(round(v)) for v in det.bbox_xyxy]
                    box=[max(x,0),max(y,0),min(w,r),min(h,b)]
                    if box[2]<=box[0] or box[3]<=box[1] or any(iou(box,o['box'])>.65 for o in accepted):
                        continue
                    item=dict(vid=vid,t=idx/clip['fps'],frame=idx,box=box,label=det.label,conf=float(det.confidence),
                              detector=det.source_model,id=len(rows),source=clip['source_sha256'])
                    rows.append(item)
                    accepted.append(item)
                    if len(accepted)==(24 if expanded else 12):
                        break
                Image.fromarray(rgb).save(ROOT/f'{vid}-{idx}.png')
                print(vid,idx,len(accepted),flush=True)
        finally:
            cap.release()
    write('proposals',rows,start)


def image(row,kind):
    with Image.open(ROOT/f"{row['id']}-{kind}.png") as src:
        im=src.convert('RGB')
    if hashlib.sha256(im.tobytes()).hexdigest()!=row['hashes'][kind]:
        raise ValueError(row['id'])
    return im


def isolate(rgb,box,mask,others):
    x,y,r,b=box
    keep=mask[y:b,x:r].copy().astype(bool)
    for l,t,u,v in others:
        if min(u,r)>max(l,x) and min(v,b)>max(t,y):
            keep[max(t-y,0):min(b,v)-y,max(l-x,0):min(u,r)-x]=False
    target=rgb[y:b,x:r].copy()
    target[~keep]=128
    return target,keep


def regions():
    from src.eval_lab.adapters.matching_seg_track import SAM2SegmentationAdapter
    start=time.perf_counter()
    model=SAM2SegmentationAdapter()
    model.load()
    rows=read('proposals')
    for o in rows:
        with Image.open(ROOT/f"{o['vid']}-{o['frame']}.png") as im:
            rgb=np.array(im)
        x,y,r,b=o['box']
        mask,score=model.segment_box(rgb,o['box'])
        others=[z['box'] for z in rows if z['vid']==o['vid'] and z['frame']==o['frame'] and z['id']!=o['id']]
        isolated,keep=isolate(rgb,o['box'],mask,others)
        area=float(keep.mean())
        roi=rgb[y:b,x:r]
        q=assess_observation_quality(roi).to_dict()
        margin=max(r-x,b-y)//2
        images={'tight':roi,'mask':isolated,'context':rgb[max(y-margin,0):b+margin,max(x-margin,0):r+margin]}
        o.update(sam=float(score),fraction=area,quality=q,hashes={})
        for key,value in images.items():
            im=Image.fromarray(value)
            im.save(ROOT/f"{o['id']}-{key}.png")
            o['hashes'][key]=hashlib.sha256(im.tobytes()).hexdigest()
        np.save(ROOT/f"{o['id']}-keep.npy",keep)
    write('regions',rows,start)


def encode(name):
    start=time.perf_counter()
    model=model_for(name)
    model.load()
    rows=read('regions')
    bank={}
    for kind in ('tight','mask','context'):
        bank[kind]=np.vstack([model.encode_images([image(x,kind)]) for x in rows])
    result=[]
    for q in manifest()['queries']:
        t=time.perf_counter()
        vector=model.encode_texts([q['query']])[0]
        scores={k:(m@vector).tolist() for k,m in bank.items()}
        if not np.isfinite(list(scores.values())).all():
            raise ValueError('invalid scores')
        result.append(dict(q=q['query_id'],scores=scores,ms=(time.perf_counter()-t)*1000))
    write(name+'-regions',result,start)


if __name__=='__main__':
    mode=sys.argv[1]
    if '--expanded' in sys.argv:
        ROOT=ROOT/'expanded'
        ROOT.mkdir(exist_ok=True)
    if mode=='propose':
        propose('--expanded' in sys.argv)
    elif mode=='regions':
        regions()
    elif mode in ('384','512','openclip'):
        encode(mode)
    else:
        raise ValueError(mode)
