"""Small preselected public sample only. Ties are failures."""
from tools.gate_c_compare import ROOT, model_for, sys, time, torch, json, Image, hashlib, np


def run(name):
    cases=json.loads((ROOT/'slice.json').read_bytes())
    if len(cases)!=28:
        raise ValueError('Missing paired examples')
    model=model_for(name)
    model.load()
    rows=[]
    for item in cases:
        source=ROOT/item['filename']
        if hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError(source.name)
        with Image.open(source) as im:
            rgb=im.convert('RGB')
        torch.cuda.synchronize()
        start=time.perf_counter()
        image=model.encode_images([rgb])
        captions=np.vstack([model.encode_texts([item[key]]) for key in ('caption','negative_caption')])
        scores=(captions@image.T).reshape(-1)
        torch.cuda.synchronize()
        if not np.isfinite(scores).all():
            raise ValueError('nonfinite')
        rows.append(dict(task=item['task'],index=item['index'],scores=scores.tolist(),
                         hit=bool(scores[0]>scores[1]),ms=(time.perf_counter()-start)*1000))
    report=dict(model=name,hits=sum(r['hit'] for r in rows),median_ms=float(np.median([r['ms'] for r in rows])),
                pairs_s=1000*len(rows)/sum(r['ms'] for r in rows),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    print(report)
    (ROOT/f'{name}.sugar.json').write_text(json.dumps(dict(**report,rows=rows),indent=2))


if __name__=='__main__':
    run(sys.argv[1])
