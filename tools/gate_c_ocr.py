"""Use original RGB crops, with a common RapidOCR front end for both ONNX generations."""
import json, sys, time, hashlib
import cv2
import yaml
import numpy as np
import torch
from tools.gate_c_compare import ROOT, _load_crops


def reader(name):
    if name=='qwen':
        from src.eval_lab.adapters.attributes_ocr import Qwen3VLOCRAdapter
        model=Qwen3VLOCRAdapter()
        model._adapter.load()
        return lambda im:' '.join(s.text for s in model.recognize(im))
    from rapidocr_onnxruntime import RapidOCR
    options={}
    if name!='v4':
        for task in ['det','rec']:
            folder=ROOT/(name+'_'+task)
            receipt=json.loads(folder.with_suffix('.receipt.json').read_bytes())
            for f in ['inference.onnx','inference.yml']:
                if hashlib.sha256((folder/f).read_bytes()).hexdigest()!=receipt['files'][f]:
                    raise ValueError(f)
            options[task+'_model_path']=str((folder/'inference.onnx').resolve())
        dictionary=ROOT/(name+'-keys.txt')
        dictionary.write_text('\n'.join(yaml.safe_load((folder/'inference.yml').read_bytes())['PostProcess']['character_dict']),encoding='utf8')
        options['rec_keys_path']=str(dictionary.resolve())
        options.update(det_thresh=.2,det_box_thresh=.45,det_unclip_ratio=1.4)
    model=RapidOCR(intra_op_num_threads=3,inter_op_num_threads=1,**options)
    if options:
        rec=model.text_rec
        alphabet=yaml.safe_load((folder/'inference.yml').read_bytes())['PostProcess']['character_dict']
        chars=['blank']+alphabet+[' ']
        print(len(chars),rec.session.session.get_outputs()[0].shape,flush=True)
        width=rec.session.session.get_outputs()[0].shape[-1]
        if width==len(chars)-1:
            chars.pop()
        if width!=len(chars):
            raise ValueError('unexpected CTC alphabet')
        rec.postprocess_op.character=chars
        rec.postprocess_op.dict={c:i for i,c in enumerate(chars)}
    def run(im):
        res,_=model(cv2.cvtColor(im,cv2.COLOR_RGB2BGR),use_cls=False)
        return ' '.join(s[1] for s in (res or []))
    return run


if __name__=='__main__':
    name=sys.argv[1]
    items=_load_crops()
    start=time.perf_counter()
    read=reader(name)
    cold=time.perf_counter()-start
    read(items[1]['crop_rgb'])
    rows=[]
    for item in items:
        im=item['crop_rgb']
        start=time.perf_counter()
        pred=read(im).strip()
        ms=(time.perf_counter()-start)*1000
        gt=item['gt_ocr'].strip()
        rows.append(dict(id=item['object_id'],sha256=hashlib.sha256(im.tobytes()).hexdigest(),
                         expected=gt,read=pred,ms=ms,exact=gt.casefold()==pred.casefold()))
    out=dict(model=name,load_s=cold,positive=sum(bool(r['expected']) for r in rows),
             exact=sum(r['exact'] for r in rows if r['expected']),
             extra=sum(not r['exact'] for r in rows if not r['expected']),
             median_ms=float(np.median([r['ms'] for r in rows])),per_s=len(rows)*1000/sum(r['ms'] for r in rows),
             peak_mib=torch.cuda.max_memory_allocated()/2**20 if name=='qwen' else None)
    print(out)
    (ROOT/f'ocr-{name}.json').write_text(json.dumps(dict(**out,rows=rows),indent=2))
