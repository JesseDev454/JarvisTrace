"""Extract auditable evidence per observation. Context never contributes a feature."""
import hashlib
import sys
import time

import cv2
import numpy as np
import torch
from tools import gate_d_regions as g
from tools.gate_c_ocr import reader
from tools.gate_c_match import matcher
from tools.rd_bench_instance_matching import _load_gallery_and_refs,HARD_DISTRACTOR_PAIRS


def key(o):
    return [o['source'],o['frame'],o['id'],o['box'],o['hashes']['mask']]


def attributes(o):
    img=np.array(g.image(o,'mask'))
    keep=np.load(g.ROOT/f"{o['id']}-keep.npy",allow_pickle=False)
    if np.any(img[~keep]!=128):
        raise ValueError('mask mismatch')
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    red=((h<10)|(h>170))&(s>95)&(v>80)&keep
    black=(v<85)&keep
    white=(s<60)&(v>185)&keep
    blue=(h>=93)&(h<=130)&(s>70)&keep
    yellow=(h>=18)&(h<36)&(s>85)&keep
    n=max(int(keep.sum()),1)
    circle=False
    for c in cv2.findContours(red.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,b=cv2.boundingRect(c)
        area=cv2.contourArea(c)
        if (min(w,b)>=8 and 0.003<area/n<.25 and 4*np.pi*area/max(cv2.arcLength(c,True)**2,1)>.72
                and .8<w/b<1.25 and x>0 and y>0 and x+w<keep.shape[1] and y+b<keep.shape[0]):
            circle=True
    return dict(key=key(o),red_round_patch=circle,red=red.sum().item()/n,blue=blue.sum().item()/n,
                black=black.sum().item()/n,white=white.sum().item()/n,yellow_top=yellow[:len(yellow)//3].sum().item()/n)


def ocr():
    start=time.perf_counter()
    read=reader('small')
    rows=[]
    for o in g.read('regions'):
        result=attributes(o)
        for kind in ['tight','mask']:
            result[kind]=read(np.array(g.image(o,kind))).strip() if min(g.image(o,kind).size)>=24 else None
        rows.append(result)
        print(o['id'],flush=True)
    g.write('features',rows,start)


@torch.inference_mode()
def reference():
    start=time.perf_counter()
    refs,_=_load_gallery_and_refs()
    score=matcher('lightglue','cuda')
    rows=[]
    for o in g.read('regions'):
        if o['frame']!=16 or min(g.image(o,'tight').size)<32:
            continue
        crop=np.array(g.image(o,'tight'))
        for ref in sorted(set(a for a,b in HARD_DISTRACTOR_PAIRS)):
            value=score(refs[ref],crop)
            if not np.isfinite(value):
                raise ValueError(ref)
            rows.append(dict(key=key(o),ref=ref,value=float(value),hash=hashlib.sha256(refs[ref].tobytes()).hexdigest()))
    g.write('lightglue',rows,start)


if __name__=='__main__':
    if '--expanded' in sys.argv:
        g.ROOT=g.ROOT/'expanded'
    {'ocr':ocr,'reference':reference}[sys.argv[1]]()
