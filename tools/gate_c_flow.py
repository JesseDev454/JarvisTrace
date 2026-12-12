"""Motion evidence, never a carrying or identity classifier."""
import json,sys,time
import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_small,Raft_Small_Weights
from tools.gate_c_integrity import ROOT,load,check
from tools.gate_c_real import LABELS,DB
from tools.gate_c_compare import CTRL_MANIFEST
from pathlib import Path
import sqlite3


def pairs():
    clip=json.loads(CTRL_MANIFEST.read_bytes())['clips'][0]
    cap=cv2.VideoCapture(clip['clip_path'])
    try:
        for i in range(30):
            ok,b=cap.read()
            if not ok:
                raise ValueError('missing frame')
            if i in (5,10,15,17,20,23,26,29):
                targets=[]
                for j in (0,2):
                    obj=clip['frames_gt'][i-1]['objects'][j]
                    nxt=clip['frames_gt'][i]['objects'][j]
                    delta=np.subtract(nxt['bbox_xyxy'][:2],obj['bbox_xyxy'][:2])
                    targets.append((obj['object_id'],obj['bbox_xyxy'],delta.tolist()))
                yield 'controlled',i-1,a,b,targets
            a=b
    finally:
        cap.release()
    db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        for idx,category in [(0,'suitcase'),(4,'backpack'),(5,'handbag')]:
            clip=json.loads(LABELS.read_bytes())['clips'][idx]
            cap=cv2.VideoCapture(str(check(Path(clip['clip_path']),clip['source_sha256'])))
            try:
                rows=db.execute('SELECT frame_idx,bbox_json FROM fg_observations WHERE video_id=? AND category=? ORDER BY timestamp_s LIMIT 3',(clip['video_id'],category)).fetchall()
                for frame,box in rows:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                    ok,a=cap.read()
                    if not ok:
                        raise ValueError(frame)
                    for _ in range(3):
                        ok,b=cap.read()
                    if not ok:
                        raise ValueError(frame)
                    yield clip['video_id'],frame,a,b,[(category,json.loads(box),None)]
            finally:
                cap.release()
    finally:
        db.close()


@torch.inference_mode()
def run(device):
    cv2.setNumThreads(2)
    model=raft_small(weights=None)
    model.load_state_dict(load('raft.pth'),strict=True)
    model.eval().to(device)
    transform=Raft_Small_Weights.C_T_V2.transforms()
    rows=[]
    for vid,i,a,b,targets in pairs():
        h,w=a.shape[:2]
        scale=np.array([640/w,360/h])
        ims=[cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA) for im in (a,b)]
        for method in ('farneback','raft'):
            start=time.perf_counter()
            if method=='raft':
                tens=[torch.from_numpy(cv2.cvtColor(x,cv2.COLOR_BGR2RGB)).permute(2,0,1)[None].to(device) for x in ims]
                flow=model(*transform(*tens))[-1][0].permute(1,2,0).cpu().numpy()
            else:
                flow=cv2.calcOpticalFlowFarneback(*[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in ims],None,.5,3,15,3,5,1.2,0)
            ms=1000*(time.perf_counter()-start)
            for label,box,gt in targets:
                x,y,r,s=np.round(np.array(box)*np.tile(scale,2)).astype(int)
                dx,dy=(r-x)//5,(s-y)//5
                vec=np.median(flow[y+dy:s-dy,x+dx:r-dx],axis=(0,1))/scale
                if not np.isfinite(vec).all():
                    raise ValueError('flow')
                rows.append(dict(vid=vid,frame=i,method=method,ms=ms,label=label,expected=gt,
                                 measured=vec.tolist(),moving=bool(np.linalg.norm(vec)>3)))

        if device=='cpu' and i==4:
            # CPU smoke uses the same model on the first available pair.
            break
    (ROOT/f'flow-{device}.json').write_text(json.dumps(dict(peak_mib=torch.cuda.max_memory_allocated()/2**20,rows=rows),indent=2))


if __name__=='__main__':
    run(sys.argv[1])
