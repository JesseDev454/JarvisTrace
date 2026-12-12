"""Independent development review. Standard library only. Never read private recordings."""
import json
import hashlib
import math
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def check(condition):
    if not condition:
        raise ValueError('Gate D trace mismatch')


def box_score(a,b):
    wh=[max(0,min(a[k+2],b[k+2])-max(a[k],b[k])) for k in (0,1)]
    inter=math.prod(wh)
    return inter/(sum(math.prod(rect[k+2]-rect[k] for k in (0,1)) for rect in (a,b))-inter)


def audit(root,manifest):
    m=read(manifest)
    clips={c['video_id']:c for c in m['clips']}
    queries={q['query_id']:q for q in m['queries']}
    bench=read(root/'benchmark.json')
    first=read(root/'expanded/isolated.json')['rows']
    replay=read(root/'expanded/replay.json')['rows']
    check(len(first)==len(replay)==95)
    for a,b in zip(first,reversed(replay)):
        check(all(a[k]==b[k] for k in ['key','q','category','mask','tight','profiles']))
    regions=read(root/'expanded/regions.json')['rows']
    features=read(root/'expanded/features.json')['rows']
    for r,f in zip(regions,features,strict=True):
        check([r['source'],r['frame'],r['id'],r['box'],r['hashes']['mask']]==f['key'])
        check(r['source']==clips[r['vid']]['source_sha256'])
    total=0
    summary=[]
    for name,rows in bench['traces'].items():
        check(len(rows)==25 and set(x['query'] for x in rows)==set(queries))
        points=0
        wrong=0
        errors=0
        matched=0
        for row in rows:
            q=queries[row['query']]
            check(row['positive']==q['present'])
            if name.endswith('/verified'):
                profile=name.split('/')[1]
                scores=next(x for x in read(root/'expanded'/(profile+'-regions.json'))['rows'] if x['q']==row['query'])['scores']['tight']
                qualified=[x['id'] for x in replay if x['q']==row['query'] and profile in x['profiles'] and x['mask']>.5 and x['tight']>.5]
                check(sorted(qualified,key=lambda i:(-scores[i],i))==[z['observation'] for z in row['pred']])
            for i,z in enumerate(row['pred']):
                total+=1
                vid=z['vid']
                check(vid in q.get('scope_videos',clips))
                f=next(x for x in clips[vid]['frames_gt'] if x['timestamp_s']==z['t'])
                matches=[o for o in f['objects'] if z['box'] and box_score(o['bbox_xyxy'],z['box'])>=.5]
                o=matches[0] if len(matches)==1 else None
                check(z['object_id']==(o['object_id'] if o else None))
                valid=bool(o and o['object_id'] in q['target_object_ids'])
                check(valid==z['localized'])
                time=vid in q['target_videos'] and (not q.get('relevant_intervals') or any(
                    v['video_id']==vid and v['start_seconds']<=z['t']<v['end_seconds'] for v in q['relevant_intervals']))
                check(z['time']==time)
                category=bool(o and z['label'] in [o['label'],*o.get('aliases',[])])
                cap=q['capability']
                evidence=cap.startswith('category')
                if cap=='ocr' and name.endswith(('/bound','/verified')) and valid:
                    item=features[z['observation']]
                    evidence=bool(o['ocr_text'] and o['ocr_text'].casefold()==(item['mask'] or '').casefold()==(item['tight'] or '').casefold())
                if cap in ('attribute','distinctive_feature') and name.endswith('/verified'):
                    evidence=bool(valid and o.get('attributes'))
                ok=valid and time and category and evidence
                check(ok==z['joint'])
                if i==0:
                    points+=ok
                    wrong+=bool(time and not valid)
                errors+=not ok
                matched+=ok
        check(points==bench['metrics'][name]['joint1'] and wrong==bench['metrics'][name]['time_wrong_object'])
        summary.append(dict(arm=name,joint_first=points,all_joint=matched,all_incomplete=errors))
    return dict(candidates=total,arms=len(summary),replayed=len(first),summary=summary)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/GateD')
    m=Path(sys.argv[2]) if len(sys.argv)>2 else Path('datasets_rd/controlled_fine_grained/controlled_manifest.json')
    print(json.dumps(audit(root,m),indent=2))
