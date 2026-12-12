"""Independent scoring of saved development predictions. No model training."""
import json
import statistics
from pathlib import Path
from tools.gate_d_joint import localize, joint, multi_scores, evidence
from src.fine_grained.query_parser import parse_query

BASE=Path('outputs/GateD')
M=Path('datasets_rd/controlled_fine_grained/controlled_manifest.json')
NAMES=['openclip','384','512']


def read(path):
    return json.loads(path.read_bytes())


def assess(q,p,clips):
    vid=p['vid']
    c=clips[vid]
    if vid not in q.get('scope_videos',clips) or p['source']!=c['source_sha256']:
        raise ValueError('out of scope')
    frame=c['frames_gt'][p['frame']]
    if frame['timestamp_s']!=p['t']:
        raise ValueError('off-frame')
    video=vid in q['target_videos']
    intervals=q.get('relevant_intervals',[])
    temporal=video and (not intervals or any(z['video_id']==vid and z['start_seconds']<=p['t']<z['end_seconds'] for z in intervals))
    oid,score=localize(p['box'],frame['objects'])
    loc=oid in q['target_object_ids']
    category=False
    if oid:
        gt=next(o for o in frame['objects'] if o['object_id']==oid)
        category=p['label'] in [gt['label'],*gt.get('aliases',[])]
    cap=q['capability']
    attr=action=relation=None
    if cap in ('attribute','distinctive_feature','ocr'):
        attr=bool(loc and p.get('verified_attribute') and cap=='ocr' and
                  p['verified_attribute']==gt['ocr_text'].casefold() and not parse_query(q['query']).markings)
        if p.get('visual_confirmation') and loc:
            # The controlled query target set explicitly designates attribute-bearing objects.
            attr=bool(gt.get('attributes')) if cap!='ocr' else p.get('verified_attribute')==gt['ocr_text'].casefold()
    if cap=='temporal':
        action=bool(loc and any(x['object_id']==oid and x['event']==p.get('action') and
                    x['start_seconds']<=p['t']<x['end_seconds'] for x in c['movement_events']))
    if cap=='spatial':
        relation=False
    return dict(video=video,time=temporal,localized=loc,iou=round(score,4),object_id=oid,category=category,
        attribute=attr,action=action,relation=relation,joint=joint(video,temporal,loc,attr,action,relation,category),
        observation=p['id'],vid=vid,t=p['t'],box=p['box'],label=p['label'])


def aggregate(rows):
    pos=[x for x in rows if x['positive']]
    neg=[x for x in rows if not x['positive']]
    if len(pos)!=19 or len(neg)!=6:
        raise ValueError('panel')
    summary={}
    for field in ['video','time','localized','category','attribute','action','relation','joint']:
        for k in [1,5]:
            summary[field+str(k)]=sum(any(c[field] for c in x['pred'][:k]) for x in pos)
    summary['negative_rejected']=sum(not x['pred'] for x in neg)
    summary['abstain_positive']=sum(not x['pred'] for x in pos)
    summary['time_wrong_object']=sum(bool(x['pred']) and x['pred'][0]['time'] and not x['pred'][0]['localized'] for x in pos)
    return summary


def allowed(parsed,o,claims):
    # Only direct, quality-gated evidence from this observation may qualify.
    if not o['quality']['can_resolve_category'] or o['fraction']<.5 or o['sam']<.5:
        return False
    if o['label'] not in parsed.category_aliases or not parsed.target_category:
        return False
    if parsed.complexity=='category':
        return True
    if parsed.complexity=='ocr' and not parsed.markings and len(parsed.ocr_terms)==1:
        return claims.get('text')==parsed.ocr_terms[0].casefold()
    return False


def run():
    m=read(M)
    clips={x['video_id']:x for x in m['clips']}
    qs={q['query_id']:q for q in m['queries']}
    tables={}
    traces={}
    costs={}
    def save(method,rows):
        if set(qs)!={x['query'] for x in rows}:
            raise ValueError(method)
        tables[method]=aggregate(rows)
        traces[method]=rows
    for name in NAMES:
        src=read(BASE/(name+'.json'))
        for flag in (False,True):
            rows=[]
            ms=[]
            for x in src['rows']:
                if x['rerank']!=flag:
                    continue
                ms.append(x['ms'])
                q=qs[x['q']]
                pred=[]
                for h in x['candidates']:
                    if not h['accepted']:
                        continue
                    c=clips[h['video_id']]
                    obs=dict(vid=h['video_id'],t=h['time'],id=h['observation_id'],source=c['source_sha256'],
                        frame=int(h['time']*c['fps']),label=h['category'],
                        box=h['bbox_xyxy'] if h['source_channel']=='object_observation' else None)
                    pred.append(assess(q,obs,clips))
                rows.append(dict(query=x['q'],positive=q['present'],pred=pred))
            arm=name+('/rerank' if flag else '/base')
            save(arm,rows)
            costs[arm]=dict(index_s=sum(z['elapsed_seconds'] for z in src['index']),
                ms=statistics.median(ms[1:]),first_ms=ms[0],peak_mib=src['peak_mib'])
    for directory in (BASE,BASE/'expanded'):
        obs=read(directory/'regions.json')['rows']
        expanded=directory!=BASE
        prefix='expanded' if expanded else 'single'
        if expanded:
            feats=read(directory/'features.json')['rows']
            verifier={(r['q'],r['id']):r for r in read(directory/'isolated.json')['rows']}
            claims=[evidence(o,f) for o,f in zip(obs,feats,strict=True)]
        for name in NAMES:
            data=read(directory/(name+'-regions.json'))
            costs[prefix+'/'+name]=dict(seconds=data['seconds'],peak_mib=data['peak_mib'],
                                   median_query_ms=statistics.median(x['ms'] for x in data['rows']))
            for mode in ['tight','context','mask','multi']+(['bound','verified'] if expanded else []):
                rows=[]
                for r in data['rows']:
                    q=qs[r['q']]
                    parsed=parse_query(q['query'])
                    values=r['scores'][mode if mode in ('tight','context','mask') else 'tight']
                    if mode=='multi':
                        values=multi_scores(obs,values)
                    order=sorted(range(len(obs)),key=lambda j:-values[j])
                    pred=[]
                    for j in order:
                        o=obs[j]
                        if o['vid'] not in q.get('scope_videos',clips):
                            continue
                        if mode=='bound':
                            if not allowed(parsed,o,claims[j]):
                                continue
                            o=dict(o,verified_attribute=claims[j].get('text'))
                        if mode=='verified':
                            v=verifier.get((r['q'],j))
                            if v is None or name not in v['profiles']:
                                continue
                            if v['key']!=feats[j]['key'] or q['query']!=v['query'] or parsed.target_category!=v['category']:
                                raise ValueError('verifier provenance')
                            if min(v['mask'],v['tight'])<=.5:
                                continue
                            o=dict(o,label=v['category'],verified_attribute=claims[j].get('text'),visual_confirmation=True)
                        pred.append(assess(q,o,clips))
                        if len(pred)==5:
                            break
                    rows.append(dict(query=r['q'],positive=q['present'],pred=pred))
                save(prefix+'/'+name+'/'+mode,rows)
        # Ceiling is diagnostic only and never enters the ranked arms.
        ceiling=[]
        for q in qs.values():
            valid=[assess(q,o,clips) for o in obs if o['vid'] in q.get('scope_videos',clips)]
            ceiling.append(q['query_id']) if any(x['localized'] and x['time'] for x in valid) else None
        costs[prefix+'-reachable']=ceiling
    attrs=[]
    for o,f,c in zip(obs,feats,claims,strict=True):
        frame=clips[o['vid']]['frames_gt'][o['frame']]
        oid,_=localize(o['box'],frame['objects'])
        gt=next((z for z in frame['objects'] if z['object_id']==oid),{})
        truth=gt.get('attributes',{})
        attrs.append(dict(id=o['id'],oid=oid,color=truth.get('color'),text=gt.get('ocr_text','').casefold(),
                          raw=(f['tight'] or '').casefold(),claims=c,marking=truth.get('marking')))
    refs={}
    for z in read(BASE/'expanded/lightglue.json')['rows']:
        j=z['key'][2]
        if z['key']!=feats[j]['key']:
            raise ValueError('misbound reference')
        refs.setdefault(z['ref'],[]).append((z['value'],attrs[j]['oid'],j))
    reference={}
    for rid,vals in refs.items():
        best=sorted(vals,key=lambda v:-v[0])
        unique=best[0][0]>best[1][0] and best[0][0]>0
        reference[rid]=dict(top=best[:2],detected=any(v[1]==rid for v in vals),hit=unique and best[0][1]==rid)
    out=dict(metrics=tables,costs=costs,attributes=attrs,references=reference,traces=traces)
    (BASE/'benchmark.json').write_text(json.dumps(out,indent=1))


if __name__=='__main__':
    run()
