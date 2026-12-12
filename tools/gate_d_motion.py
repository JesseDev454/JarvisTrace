"""Short motion probes from recorded observation boxes. Never assign identities."""
import json
import math
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
from tools.gate_c_integrity import load,check
from tools.gate_c_real import LABELS
from tools.gate_d_regions import ROOT,write
from tools.gate_c_strict import iou


def motion_decision(box, person, obj, torso, discontinuity):
    """Conservative diagnostic using original-pixel displacements over 3 frames."""
    if discontinuity:
        return 'track_discontinuity'
    if len(obj)<2 or not all(math.isfinite(x) for v in obj for x in v):
        return 'unknown'
    if all(math.hypot(*v)<3 for v in obj):
        return 'low_motion'
    if not person or len(torso)!=len(obj) or iou(box,person)<=0:
        return 'unknown'
    for a,b in zip(obj,torso):
        if not all(math.isfinite(x) for x in b):
            return 'unknown'
        if min(math.hypot(*a),math.hypot(*b))<3 or math.dist(a,b)>0.4*max(math.hypot(*a),math.hypot(*b)):
            return 'unknown'
    return 'co_motion_only'


def vector(flow,box,exclude=None):
    h,w=flow.shape[:2]
    x,y,r,b=box
    dx,dy=.2*(r-x),.2*(b-y)
    valid=np.zeros((h,w),bool)
    valid[round(y+dy):round(b-dy),round(x+dx):round(r-dx)]=True
    if exclude:
        x,y,r,b=map(int,exclude)
        valid[y:b,x:r]=False
    if valid.sum()<100:
        raise ValueError('too few pixels')
    return np.median(flow[valid],axis=0).tolist()


@torch.inference_mode()
def run():
    start=time.perf_counter()
    net=raft_small(weights=None)
    net.load_state_dict(load('raft.pth'))
    net.eval().cuda()
    transform=Raft_Small_Weights.C_T_V2.transforms()
    db=sqlite3.connect('file:outputs/GateC/run-openclip/copy.db?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    rows=[]
    for idx,times in [(4,[0,2,12]),(5,[2,12,28])]:
        clip=json.loads(LABELS.read_bytes())['clips'][idx]
        cap=cv2.VideoCapture(str(check(Path(clip['clip_path']),clip['source_sha256'])))
        try:
            for t in times:
                hits=db.execute('SELECT * FROM fg_observations WHERE video_id=? AND source_sha256=? AND timestamp_s=?',
                                (clip['video_id'],clip['source_sha256'],t)).fetchall()
                boxes=[o for o in hits if o['category'] in ('handbag','backpack')]
                if not boxes:
                    continue
                frame=boxes[0]['frame_idx']
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                frames=[]
                for i in range(7):
                    ok,raw=cap.read()
                    if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=frame+i+1:
                        raise ValueError('decode')
                    if i in [0,3,6]:
                        h,w=raw.shape[:2]
                        im=cv2.resize(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),(960,536))
                        frames.append(torch.from_numpy(im).permute(2,0,1)[None].cuda())
                flows=[]
                for a,b in zip(frames,frames[1:]):
                    f=net(*transform(a,b))[-1][0].permute(1,2,0).cpu().numpy()
                    vx=cv2.resize(f,(w,h))*np.array([w/960,h/536],np.float32)
                    flows.append(vx-np.median(vx[::8,::8],axis=(0,1)))
                for o in boxes:
                    box=json.loads(o['bbox_json'])
                    persons=[json.loads(x['bbox_json']) for x in hits if x['category']=='person']
                    overlap=[b for b in persons if iou(box,b)>0]
                    person=overlap[0] if len(overlap)==1 else None
                    prev=db.execute('SELECT bbox_json FROM fg_observations WHERE video_id=? AND track_id=? AND timestamp_s=? AND category=?',
                                    (o['video_id'],o['track_id'],t-2,o['category'])).fetchone()
                    jump=bool(prev and iou(box,json.loads(prev[0]))==0)
                    obj=[vector(f,box) for f in flows]
                    torso=[vector(f,person,box) for f in flows] if person else []
                    rows.append(dict(vid=o['video_id'],t=t,track=o['track_id'],category=o['category'],box=box,
                        prev=json.loads(prev[0]) if prev else None,person=person,object_flow=obj,torso_flow=torso,
                        decision=motion_decision(box,person,obj,torso,jump)))
        finally:
            cap.release()
    db.close()
    write('motion',rows,start)


if __name__=='__main__':
    run()
