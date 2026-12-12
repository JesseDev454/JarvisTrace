"""Post-hoc audit of the inherited detector's substring label rule."""
import json
from tools.gate_c_integrity import ROOT
from tools.rd_bench_detectors import _load_controlled_eval_frames, UNFAMILIAR_PORTABLE_PROMPTS


def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=sum((r-l)*(d-u) for l,u,r,d in (a,b))
    return x*y/(area-x*y) if area>x*y else 0


def strict(predictions,targets):
    """Exact normalized label or explicit alias. Keep unrelated labels out of this slice."""
    vocab={a.casefold() for g in targets for a in [g['label'],*g['aliases']]}
    pool=list(range(len(targets)))
    matches=[]
    prec=[]
    for p in sorted(predictions,key=lambda x:-x['confidence']):
        label=p['label'].strip().casefold()
        if label not in vocab:
            continue
        candidates=[(iou(p['bbox_xyxy'],targets[i]['bbox_xyxy']),i) for i in pool
                    if p['image_id']==targets[i]['image_id'] and
                    label in [a.casefold() for a in [targets[i]['label'],*targets[i]['aliases']]]]
        overlap,k=max(candidates,default=(0,None))
        if overlap>=.5:
            matches.append(k)
            pool.remove(k)
        prec.append((overlap>=.5,len(matches)/(1+len(prec))))
    ap=sum(max(v for _,v in prec[i:]) for i,(hit,_) in enumerate(prec) if hit)/len(targets)
    return dict(matched=matches,missed=pool,unmatched=len(prec)-len(matches),ignored=len(predictions)-len(prec),pooled_ap50=ap)


if __name__=='__main__':
    _,gt=_load_controlled_eval_frames()
    targets=[x for x in gt if x['label'] in UNFAMILIAR_PORTABLE_PROMPTS]
    result={p.name.split('.')[0]:strict(json.loads(p.read_bytes())['preds'],targets) for p in ROOT.glob('*.detect.json')}
    (ROOT/'strict.json').write_text(json.dumps(dict(targets=targets,models=result),indent=2))
