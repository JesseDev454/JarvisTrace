"""Offline development diagnostics only. Do not accept arbitrary dataset paths."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from tools.rd_bench_attributes_ocr import _load_crops, CTRL_MANIFEST

ROOT = Path('outputs/GateC')
QUERIES = {
    'laptop_red_sticker': 'black laptop with a round red sticker',
    'laptop_nasa_sticker': 'black laptop with a NASA sticker',
    'plain_silver_laptop': 'plain silver laptop',
    'bottle_yellow_cap': 'blue bottle with a yellow cap',
    'notebook_sen403': 'blue spiral notebook with a torn corner',
    'green_notebook_bio101': 'green BIO 101 notebook',
    'backpack_stripes_redzip': 'black backpack with white stripes and a red zipper',
    'plain_black_backpack': 'plain black backpack',
    'textbook_algorithms': 'red textbook with a white illustration on the cover',
    'textbook_os': 'solid red Operating Systems textbook',
    'earbud_case_white': 'small white earbud case',
    'power_bank_black': 'black rectangular power bank',
    'wallet_brown': 'brown leather wallet',
    'charger_white': 'white charger',
}
RELATIONS = [('bottle_yellow_cap','laptop_nasa_sticker','blue bottle to the left of a laptop'),
             ('laptop_red_sticker','bottle_yellow_cap','blue bottle to the right of a laptop'),
             ('charger_white','wallet_brown','white charger to the left of a brown wallet'),
             ('notebook_sen403','phone_transparent','phone to the right of a blue notebook')]


def dataset():
    rows = _load_crops()
    if len(rows) < 20:
        raise ValueError('Incomplete development gallery')
    return {r['object_id']: Image.fromarray(r['crop_rgb']) for r in rows}


def paired(images):
    # Same source objects in opposing positions, no reflection of text.
    for i,(a,b,_) in enumerate(RELATIONS):
        for k,pair in enumerate(((a,b),(b,a))):
            canvas = Image.new('RGB',(600,300),'#dddddd')
            for j,key in enumerate(pair):
                im = images[key]
                canvas.paste(im,(150+300*j-im.width//2,150-im.height//2))
            images[f'pair{i}_{k}'] = canvas


def model_for(name):
    from src.eval_lab.adapters.embeddings import OpenCLIPAdapter, SigLIP2Adapter, Qwen3VLEmbeddingAdapter
    if name == 'openclip':
        return OpenCLIPAdapter()
    if name == 'fg':
        from tools.gate_c_fg import FG
        return FG()
    if name == 'qwen':
        return Qwen3VLEmbeddingAdapter(repo_id='Qwen/Qwen3-VL-Embedding-2B',revision='9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda')
    revisions = {'384':'f775b65a79762255128c981547af89addcfe0f88','512':'a89f5c5093f902bf39d3cd4d81d2c09867f0724b'}
    return SigLIP2Adapter('google/siglip2-base-patch16-'+name,revisions[name])


def run(name):
    gallery=dataset()
    keys=list(gallery)
    paired(gallery)
    model=model_for(name)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model.load()
    torch.cuda.synchronize()
    cold=time.perf_counter()-start
    images=list(gallery.values())
    model.encode_images(images[:1])
    model.encode_texts(['object'])
    torch.cuda.synchronize()
    start=time.perf_counter()
    vectors=np.vstack([model.encode_images([im]) for im in images])
    torch.cuda.synchronize()
    image_s=time.perf_counter()-start
    rows=[]
    for i,text in enumerate([*QUERIES.values(),*[r[2] for r in RELATIONS]]):
        start=time.perf_counter()
        scores=(model.encode_texts([text])@vectors.T)[0]
        torch.cuda.synchronize()
        elapsed=(time.perf_counter()-start)*1000
        if not np.isfinite(scores).all():
            raise ValueError('non-finite scores')
        if i<len(QUERIES):
            target=list(QUERIES)[i]
            subset=keys
        else:
            j=i-len(QUERIES)
            subset=[f'pair{j}_0',f'pair{j}_1']
            target=subset[0]
        ranked=sorted(subset,key=lambda k:-scores[list(gallery).index(k)])
        values=[float(scores[list(gallery).index(k)]) for k in ranked]
        rank=sum(v>=values[ranked.index(target)] for v in values)
        rows.append(dict(text=text,expected=target,rank=rank,order=ranked,scores=values,ms=elapsed))
    n=len(QUERIES)
    report=dict(model=name,manifest=hashlib.sha256(CTRL_MANIFEST.read_bytes()).hexdigest(),
                crops={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in gallery.items()},
                gallery=len(keys),load_s=cold,images_s=len(images)/image_s,median_query_ms=float(np.median([r['ms'] for r in rows])),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,top1=sum(r['rank']==1 for r in rows[:n]),
                top5=sum(r['rank']<=5 for r in rows[:n]),spatial=sum(r['rank']==1 for r in rows[n:]),rows=rows)
    (ROOT/(name+'.scores.json')).write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k not in ('rows','crops')})


if __name__=='__main__':
    run(sys.argv[1])
