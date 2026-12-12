"""Independent candidate reranking with a fixed binary decision, not calibration."""
import json,time,sys
import torch
import numpy as np
from PIL import Image
from tools.gate_c_real import ROOT,inputs
from src.eval_lab.adapters.embeddings import Qwen3VLRerankerAdapter


@torch.inference_mode()
def score(model,q,image):
    # Official Qwen3-VL-Reranker-2B prompt structure and yes-minus-no head.
    # Processor handles single-image resizing locally, not qwen_vl_utils.
    proc=model._processor
    image=image.copy()
    image.thumbnail((512,512),Image.Resampling.LANCZOS)
    def txt(value):
        return {'type':'text','text':value}
    chat=[{'role':'system','content':[txt('Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".')]},
          {'role':'user','content':[txt('<Instruct>: Given a search query, retrieve relevant candidates that answer the query.'),
                                    txt('<Query>:'),txt(q),txt('\n<Document>:'),{'type':'image'}]}]
    prompt=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
    args=proc(text=[prompt],images=[image],return_tensors='pt').to(model.device)
    logits=model._model(**args,logits_to_keep=1).logits[0,-1].float()
    return float(torch.sigmoid(logits[model._yes_id]-logits[model._no_id]))


def run(name):
    paths,qs=inputs()
    model=Qwen3VLRerankerAdapter(**({'repo_id':'Qwen/Qwen3-VL-2B-Instruct','revision':'89644892e4d85e24eaac8bacfd4f463576704203'} if name=='instruct' else {}))
    start=time.perf_counter()
    model.load()
    torch.cuda.synchronize()
    load_s=time.perf_counter()-start
    rows=[]
    for profile in ['openclip','384','512','qwen','fg']:
        data=json.loads((ROOT/f'{profile}.real.json').read_bytes())
        for row in data['rows'][::2]:
            q=next(q for q in qs if q['query_id']==row['q'])
            assert row['positive']==q['present']
            chosen=row['results']['rrf']
            start=time.perf_counter()
            for candidate in chosen:
                idx=candidate['i']
                vid,t,k,p=paths[idx]
                if vid not in q['scope_video_ids'] or (vid,t)!=(candidate['vid'],candidate['time']):
                    raise ValueError('scope mismatch')
                with Image.open(p) as src:
                    im=src.convert('RGB')
                value=score(model,q['query'],im) if name=='reranker' else model.score(q['query'],[im])[0]
                if not np.isfinite(value):
                    raise ValueError('invalid output')
                candidate.update(value=value,kind=k)
            elapsed=(time.perf_counter()-start)*1000
            accepted=sorted([x for x in chosen if x['value']>.5],key=lambda x:-x['value'])
            rows.append(dict(profile=profile,q=row['q'],positive=row['positive'],ms=elapsed,
                             top1=bool(accepted and accepted[0]['hit']),top5=any(x['hit'] for x in accepted),
                             accepted=len(accepted),candidates=chosen))
        print(profile,[(r['q'],r['top1'],r['accepted']) for r in rows[-5:]],flush=True)
    out=dict(model=name,load_s=load_s,peak_mib=torch.cuda.max_memory_allocated()/2**20,rows=rows)
    (ROOT/f'{name}.verified.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    run(sys.argv[1])
