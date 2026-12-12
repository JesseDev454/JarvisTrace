"""One CPU forward per candidate on the same authorized development frame."""
import json
import numpy as np
from PIL import Image
import torch
from tools.gate_c_integrity import ROOT
from tools.gate_c_compare import model_for
from tools.gate_c_match import matcher


def run():
    im=Image.open('outputs/gateB/8f59989019/frame.png').convert('RGB')
    rows=[]
    for name in ('openclip','384','512'):
        model=model_for(name)
        model.device='cpu'
        if name!='openclip':
            model.dtype=torch.float32
        model.load()
        scores=model.encode_images([im])@model.encode_texts(['backpack']).T
        if not np.isfinite(scores).all():
            raise ValueError(name)
        rows.append([name,float(scores[0,0])])
        model.unload()
        print(rows[-1],flush=True)
    for name in ('aliked','lightglue'):
        fn=matcher(name,'cpu')
        with torch.inference_mode():
            score=fn(np.array(im),np.array(im))
        if not np.isfinite(score):
            raise ValueError(name)
        rows.append([name,score])
        print(rows[-1],flush=True)
    (ROOT/'cpu.json').write_text(json.dumps(rows))


if __name__=='__main__':
    run()
