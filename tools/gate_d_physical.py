"""Pure scoring of already released paired rows. No automatic access to sealed files."""
from fractions import Fraction
from tools.gate_d_joint import joint, localize
from tools.gate_d_intake import require, validate


def evaluate(clip, annotations, predictions, spec):
    """One source and one predeclared query. Empty lists of predictions mean abstention."""
    require(bool(annotations),'missing reviews')
    for row in annotations:
        validate(row,clip)
    require(len({(x['sha256'],x['query_id'],x['state'],x['description']) for x in annotations})==1,'mixed labels')
    first=annotations[0]
    require(first['sha256']==clip['sha256'],'wrong source')
    require(all(spec[k]==first[k] for k in ['sha256','query_id','description']),'query mismatch')
    required=set(spec['required_attributes'])
    for p in predictions:
        require(p['sha256']==first['sha256'] and p['query_id']==first['query_id'],'outside query scope')
        require(type(p['frame'])==int and 0<=p['frame']<clip['duration']*float(Fraction(clip['rate'])),'invalid PTS')
    if first['state']=='absent':
        return dict(state='absent',rejected=not predictions,false_returns=len(predictions))
    if first['state']!='visible':
        return dict(state='unresolved',excluded=True)
    output=[]
    for p in predictions:
        t=float(p['frame']/Fraction(clip['rate']))
        window=[x for x in annotations if x['start_s']<=t<x['end_s']]
        at=[x for x in window if x['frame']==p['frame']]
        oid,iou=localize(p.get('box'),[dict(object_id=x['object_id'],bbox_xyxy=x['box']) for x in at])
        target=next((x for x in at if x['object_id']==oid),None)
        category=bool(target and p['category'].casefold()==target['category'].casefold())
        attrs=act=None
        if required:
            given=p.get('attributes',{})
            attrs=bool(target and required<=given.keys() and all(target['attributes'].get(k)==v and v for k,v in given.items()))
        if spec['required_action']:
            act=bool(target and target['action']==spec['required_action'] and p.get('action')==target['action']
                     and target['movement_start_s']<=t<target['movement_end_s'])
        extra=bool(p.get('attributes') and attrs is None or p.get('action') and act is None)
        output.append(dict(video=True,time=bool(window),sampled=bool(at),object_id=oid,iou=iou,
            localized=bool(oid),attribute=attrs,action=act,category=category,
            joint=joint(True,bool(window),bool(oid),attrs,act,category=category) and not extra))
    return dict(state='visible',rows=output,first=bool(output and output[0]['joint']),
                top5=any(x['joint'] for x in output[:5]))
