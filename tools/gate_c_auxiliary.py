"""Test SAM masked-crop retrieval and Florence OCR with no retraining."""
from pathlib import Path
import time,json
import torch
import numpy as np
from PIL import Image
from tools.gate_c_compare import ROOT,CTRL_MANIFEST,QUERIES,model_for,_load_crops
from tools.gate_c_integrity import check


@torch.inference_mode()
def florence():
    from tools.gate_b_florence import (REVISION,SHA,native_weights,load_file,AutoImageProcessor,AutoTokenizer,
                                       Florence2Config,Florence2ForConditionalGeneration)
    path=Path.home()/'.cache/huggingface/hub/models--microsoft--Florence-2-base/snapshots'/REVISION
    start=time.perf_counter()
    model=Florence2ForConditionalGeneration(Florence2Config.from_pretrained(path,local_files_only=True))
    model.load_state_dict(native_weights(load_file(check(path/'model.safetensors',SHA))),strict=True)
    model.eval().cuda()
    processor=AutoImageProcessor.from_pretrained(path,local_files_only=True)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    load_s=time.perf_counter()-start
    rows=[]
    for item in _load_crops():
        start=time.perf_counter()
        pixels=processor(images=Image.fromarray(item['crop_rgb']),return_tensors='pt').pixel_values.cuda()
        visual=model.get_image_features(pixels).pooler_output
        text=model.get_input_embeddings()(tok('What is the text in the image?',return_tensors='pt').input_ids.cuda())
        encoded=model.model.language_model.encoder(inputs_embeds=torch.cat((visual,text),dim=1),return_dict=True)
        result=model.generate(encoder_outputs=encoded,max_new_tokens=64,do_sample=False)
        output=tok.decode(result[0],skip_special_tokens=True).strip()
        gt=item['gt_ocr'].strip()
        rows.append(dict(id=item['object_id'],read=output,expected=gt,exact=gt.casefold()==output.casefold(),
                         ms=1000*(time.perf_counter()-start)))
    (ROOT/'florence.json').write_text(json.dumps(dict(rows=rows,peak_mib=torch.cuda.max_memory_allocated()/2**20,load_s=load_s),indent=2))


@torch.inference_mode()
def masks():
    from src.eval_lab.adapters.matching_seg_track import SAM2SegmentationAdapter
    model=SAM2SegmentationAdapter()
    model.load()
    start=time.perf_counter()
    gallery={}
    for clip in json.loads(CTRL_MANIFEST.read_bytes())['clips']:
        with Image.open(clip['still_path']) as im:
            rgb=np.asarray(im.convert('RGB'))
        frame=16 if 'study_books' in clip['video_id'] else 0
        for item in clip['frames_gt'][frame]['objects']:
            if item['label']=='chair':
                continue
            box=item['bbox_xyxy']
            mask,_=model.segment_box(rgb,box)
            x,y,r,s=map(int,box)
            roi=rgb[y:s,x:r].copy()
            roi[~mask[y:s,x:r]]=128
            gallery[item['object_id']]=Image.fromarray(roi)
    elapsed=time.perf_counter()-start
    model.unload()
    emb=model_for('384')
    vec=np.vstack([emb.encode_images([im]) for im in gallery.values()])
    rows=[]
    for k,text in QUERIES.items():
        scores=(emb.encode_texts([text])@vec.T)[0]
        rows.append(dict(expected=k,order=[list(gallery)[j] for j in np.argsort(-scores)]))
    (ROOT/'masks.json').write_text(json.dumps(dict(mask_s=elapsed,rows=rows,peak_mib=torch.cuda.max_memory_allocated()/2**20),indent=2))


if __name__=='__main__':
    import sys
    {'masks':masks,'florence':florence}[sys.argv[1]]()
