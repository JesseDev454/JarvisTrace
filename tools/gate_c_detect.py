"""Independent replay of Gate B detector metrics on controlled frames only."""
from tools.rd_bench_detectors import _load_controlled_eval_frames,UNFAMILIAR_PORTABLE_PROMPTS,compute_detection_metrics
from tools.gate_c_integrity import ROOT
from src.eval_lab.adapters.detectors import GroundingDINODetectorAdapter,OWLv2DetectorAdapter,OmDetTurboDetectorAdapter
import json,sys,time,torch,numpy as np
from pathlib import Path


def run(name):
    frames,gt=_load_controlled_eval_frames()
    dest=ROOT.resolve()/f'{name}.detect.json'
    if name not in ('dino','owl','omdet'):
        import os
        from tools.gate_b_prompted import MODELS,DEPENDENCIES
        from tools.gate_c_integrity import check
        from tools.rd_bench_detectors import _build_candidates
        os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false")
        if name in DEPENDENCIES:
            file,sha=DEPENDENCIES[name]
            check(MODELS/file,sha)
        import ultralytics.utils as utils
        from ultralytics.nn import text_model
        utils.WEIGHTS_DIR=text_model.WEIGHTS_DIR=MODELS
        adapter=next(a for key,a,_ in _build_candidates() if key==name)
        os.chdir(MODELS)
    else:
        adapter={'dino':GroundingDINODetectorAdapter,'owl':OWLv2DetectorAdapter,'omdet':OmDetTurboDetectorAdapter}[name]()
    start=time.perf_counter()
    if name=='omdet':
        from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,OmDetTurboConfig
        root=Path.home()/'.cache/huggingface/hub'/('models--'+adapter.repo_id.replace('/','--'))/'snapshots'/adapter.revision
        cfg=json.loads((root/'config.json').read_bytes())
        kwargs=cfg.pop('backbone_kwargs')
        config=OmDetTurboConfig.from_dict(cfg)
        if config.backbone_config.backbone!=cfg['backbone'] or any(getattr(config.backbone_config,k)!=v for k,v in kwargs.items()):
            raise ValueError('backbone settings')
        adapter._processor=AutoProcessor.from_pretrained(root,local_files_only=True)
        adapter._model=AutoModelForZeroShotObjectDetection.from_pretrained(root,config=config,local_files_only=True).cuda().eval()
    else:
        getattr(adapter,"base",adapter).load()
    load_s=time.perf_counter()-start
    prompts=UNFAMILIAR_PORTABLE_PROMPTS
    adapter.detect(frames[0][2],prompts,.18)
    preds=[]
    ms=[]
    for vid,_,rgb in frames:
        start=time.perf_counter()
        for det in adapter.detect(rgb,prompts,.18):
            preds.append(dict(image_id=vid,label=det.label,confidence=det.confidence,bbox_xyxy=list(det.bbox_xyxy)))
        torch.cuda.synchronize()
        ms.append(1000*(time.perf_counter()-start))
    metrics=compute_detection_metrics(preds,[x for x in gt if x['label'] in prompts],iou_threshold=.4,match_labels=True)
    result=dict(metrics=vars(metrics) if hasattr(metrics,'__dict__') else metrics,
                ms=ms,peak_mib=torch.cuda.max_memory_allocated()/2**20,load_s=load_s,
                fps=4000/sum(ms))
    print(result)
    dest.write_text(json.dumps(dict(**result,preds=preds),indent=2,default=str))


if __name__=='__main__':
    run(sys.argv[1])
