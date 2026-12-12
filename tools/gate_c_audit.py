"""Read-only independent score reconstruction for local or archived JSON traces."""
from pathlib import Path
import json
import math
import sys
from statistics import median

PROFILES = ['openclip', '384', '512', 'qwen', 'fg']


def audit(root):
    def get(name):
        return json.loads((root / (name+'.json')).read_bytes())

    def require(condition, msg):
        if not condition:
            raise ValueError(msg)

    def table(name, headers, rows):
        def fmt(v):
            return str(round(v, 2)) if isinstance(v, float) else str(v)
        text.extend(['', '## '+name, '', '| '+' | '.join(headers)+' |',
                     '|'+'---|'*len(headers)])
        for row in rows:
            text.append('| '+' | '.join(map(fmt, row))+' |')

    text = ['# Gate C measured results', '', 'Local development data only. See GATE_C_REPORT.md for protocols and limits. Timing is in milliseconds unless marked. Memory is peak allocated PyTorch MiB.']
    base = get('openclip.scores')
    real = get('openclip.real')
    enc, ranks, pipeline, verify, ocr, motion, matching, det = [], [], [], [], [], [], [], []
    for p in PROFILES:
        d = get(p+'.scores')
        require(d['manifest']==base['manifest'] and d['crops']==base['crops'], p)
        rr = []
        for x, ref in zip(d['rows'],base['rows'],strict=True):
            require(x['text']==ref['text'] and x['expected']==ref['expected'],p)
            score = x['scores'][x['order'].index(x['expected'])]
            rank = sum(v >= score for v in x['scores'])
            require(rank==x['rank'] and sorted(x['scores'],reverse=True)==x['scores'], p)
            rr.append(rank)
        s = get(p+'.sugar')
        wins = sum(x['scores'][0]>x['scores'][1] for x in s['rows'])
        require(len(s['rows'])==28 and wins==s['hits'] and len(rr)==18, p)
        vals = [rr[:14].count(1),sum(i<=5 for i in rr[:14]),rr[14:].count(1)]
        require(vals==[d['top1'],d['top5'],d['spatial']],p)
        enc.append([p,*vals,wins,d['images_s'],d['median_query_ms'],d['peak_mib']])
        d = get(p+'.real')
        require(all(d[k]==real[k] for k in ('digest','labels')),p)
        r = [x for x in d['rows'] if x['repeat']]
        require(len(r)==5 and sum(x['positive'] for x in r)==2,p)
        rankrow = []
        for mode in ('frame','crop','rrf'):
            hits = [sum(any(y['hit'] for y in x['results'][mode][:n]) for x in r if x['positive']) for n in (1,5)]
            rankrow.append('/'.join(map(str,hits)))
            require(sum(bool(x['results'][mode]) for x in r if not x['positive'])==3,p)
        ranks.append([p,*rankrow,d['load_s'],d['items_s'],d['warm_ms'],d['peak_mib']])
        for name in ('reranker','instruct','context'):
            v = get(name if name=='context' else name+'.verified')
            rows = [x for x in v['rows'] if x['profile']==p]
            if not rows:
                continue
            require(len(rows)==5,p)
            key = 'context_score' if name=='context' else 'value'
            groups = [sorted([c for c in x['candidates'] if c[key]>.5],key=lambda c:-c[key]) for x in rows]
            verify.append([p,name,sum(bool(g) and g[0]['hit'] for g in groups),
                           sum(any(c['hit'] for c in g) for g in groups),
                           sum(bool(g) for g,x in zip(groups,rows) if not x['positive']),
                           median(x['context_ms' if name=='context' else 'ms'] for x in rows),v['peak_mib']])
        d = get(p+'.pipeline')
        ref = get('openclip.pipeline')
        require(len(d['index'])==6 and all({k:v for k,v in i.items() if k!='elapsed_seconds'}==
                {k:v for k,v in j.items() if k!='elapsed_seconds'} for i,j in zip(d['index'],ref['index'])),p)
        duration = sum(x['elapsed_seconds'] for x in d['index'])
        trials = get(p+'.recheck')['rows']
        require(len(trials)==15,p)
        for flag in (False,True):
            rows = [x for x in d['rows'] if x['rerank']==flag and x['repeat']==1]
            if flag:
                for x in rows:
                    hits = [r['hits'] for r in trials if r['q']==x['q']]
                    require(len(hits)==3 and hits[0]==hits[1]==hits[2],p+' unstable')
                    for h,w in zip(hits[0],x['results'],strict=True):
                        require(h['vid']==w['vid'] and w['start']<=h['time']<w['end'],p+' offset')
                    if hits[0] and x['positive']:
                        require(hits[0][0]['interval_hit']==x['results'][0]['overlap'],p+' point vs interval')
            pipeline.append([p,flag,sum(bool(x['results']) and x['results'][0]['overlap'] for x in rows),
                             sum(bool(x['results']) for x in rows if not x['positive']),duration,90/duration,
                             median(x['ms'] for x in rows),trials[0]['ms'] if flag else '—',
                             median(x['ms'] for x in trials[5:]) if flag else '—',d['peak_mib']])
    table('Controlled crops and SugarCrepe', ['Encoder','First /14','Top five /14','Spatial /4','Pairs /28','Images/s','Median text','MiB'],enc)
    table('Target ranks by object', ['Target',*PROFILES],[[x['expected'],*[get(p+'.scores')['rows'][i]['rank'] for p in PROFILES]] for i,x in enumerate(base['rows'][:14])])
    pairs=get('roma-cuda.match')['rows']
    challenge=[]
    for p in PROFILES:
        by_id={x['expected']:dict(zip(x['order'],x['scores'])) for x in get(p+'.scores')['rows']}
        wins=sum(by_id[x['source']][x['source']]>by_id[x['source']][x['distractor']] for x in pairs)
        ss=get(p+'.sugar')['rows']
        require([(x['task'],x['index']) for x in ss]==[(x['task'],x['index']) for x in get('openclip.sugar')['rows']],p)
        challenge.append([p,wins,*[sum(x['scores'][0]>x['scores'][1] for x in ss if x['task']==task)
                                  for task in sorted(set(x['task'] for x in ss))]])
    table('Forced choices using text alone, each SugarCrepe column out of four',
          ['Encoder','R6 pairs /7',*sorted(set(x['task'] for x in ss))],challenge)
    controls=[]
    for p in PROFILES:
        rows=get(p+'.controls')['rows']
        require(len(rows)==25 and [r['query'] for r in rows]==[r['query'] for r in get('openclip.controls')['rows']],p)
        for x in rows:
            q=x['query']
            allowed=q.get('scope_videos')
            if allowed:
                require(all(get(p+'.controls')['quality'][i]['video'] in allowed for i in x['order']),p)
        static=[x['rank'] for x in rows if x['query']['present'] and x['query']['capability']!='temporal']
        motion_ranks=[x['rank'] for x in rows if x['query']['capability']=='temporal']
        controls.append([p,static.count(1),sum(i<=5 for i in static),sum(1/i for i in static)/len(static),
                         *motion_ranks,sum(bool(x['order']) for x in rows if not x['query']['present'])])
    table('25 controlled prompts, object localization only', ['Encoder','First /17','Top five /17','MRR','Bottle rank','Bag rank','Raw returns /6'],controls)
    table('G507 ranking only, first / top five counts out of two', ['Encoder','Frame','Crop','Fusion','Load s','Items/s','Warm','MiB'],ranks)
    table('Five fusion candidates, diagnostic score above 0.5', ['Encoder','Check','First /2','Top five /2','False returns /3','Median check','MiB'],verify)
    table('Raw recording through accepted search', ['Encoder','Rerank','First /2','False returns /3','Index s','Sampled fps','Warm','Replay first','Replay warm','MiB'],pipeline)
    for name in ('ocr-v4','ocr-small','ocr-medium','ocr-qwen','florence'):
        d = get(name)
        rows = d['rows']
        require(len(rows)==21 and sum(bool(x['expected']) for x in rows)==8,name)
        if name!='florence':
            require(all(x['sha256']==base['crops'][x['id']] for x in rows),name)
        ocr.append([name,sum(x['expected'].casefold()==x['read'].casefold() for x in rows if x['expected']),
                    sum(bool(x['read']) for x in rows if not x['expected']),median(x['ms'] for x in rows),
                    21000/sum(x['ms'] for x in rows),d['peak_mib'] or 'CPU'])
    table('Original crop transcription', ['Reader','Exact /8','Extra /13','Median','Crops/s','MiB'],ocr)
    for name in ('sift-cpu','aliked-cuda','lightglue-cuda','roma-cpu','roma-cuda'):
        d=get(name+'.match')
        require(sum(x['correct']>x['other'] for x in d['rows'])==d['hits'],name)
        matching.append([name,d['hits'],d['median_ms'],d['pairs_s'],d['peak_mib'] or 'CPU'])
    table('Reference matching', ['Method','Wins /7','Median','Pairs/s','MiB'],matching)
    for name in ('dino','owl','omdet','grounding-dino-tiny+sahi_640','yoloe-11s-seg','yoloe-26s-seg','yolov8s-worldv2','yolo11s-960','yolo11s+sahi_512','yolo11n-640','yolo11m-640'):
        d=get(name+'.detect')
        det.append([name,d['metrics']['tp'],d['metrics']['fp'],median(d['ms']),d['fps'],d['peak_mib']])
    table('Unfamiliar objects', ['Detector','Matched /10','Unmatched','Median','Frames/s','MiB'],det)
    strict=get('strict')
    detail=[]
    for name,*_ in det:
        v=strict['models'][name]
        ids=v['matched']
        require(sorted(ids+v['missed'])==list(range(10)),name)
        detail.append([name,len(ids),v['unmatched'],v['ignored'],v['pooled_ap50'],
                       ', '.join(str(i) for i in ids) or 'none'])
    table('Exact explicit aliases at IoU 0.50', ['Model','Matched /10','Unmatched','Outside vocabulary','Pooled AP','Matched target IDs'],detail)
    text.extend(['','Target IDs in strict.json. Dimensions in source pixels.',''])
    for i,g in enumerate(strict['targets']):
        x,y,r,b=g['bbox_xyxy']
        text.append(f"- {i} {g['label']} {r-x} × {b-y} ({g['condition']})")
    replay=[]
    for p in PROFILES:
        v=get(p+'.recheck')
        rows=v['rows'][5:]
        timing=sorted(r['ms'] for r in rows)
        replay.append([p,median(timing),timing[-1],v['peak_mib'],get(p+'.pipeline')['evictions'],
                       sum(r['hits'][0]['interval_hit'] for r in rows[:5] if r['hits']),
                       sum(any(h['interval_hit'] for h in r['hits']) for r in rows[:5])])
    table('Independent replay, ten warm searches', ['Encoder','Median','Nearest-rank p95','Replay MiB','Initial evictions','Time first /2','Time top five /2'],replay)
    d=get('flow-cuda')
    for name in ('farneback','raft'):
        rows=[r for r in d['rows'] if r['method']==name]
        timed={(r['vid'],r['frame']):r['ms'] for r in rows}
        labels=[r for r in rows if r['expected'] is not None]
        motion.append([name,sum(r['moving'] for r in labels if any(r['expected'])),
                      sum(r['moving'] for r in labels if not any(r['expected'])),
                      sum(math.dist(r['measured'],r['expected']) for r in labels)/len(labels),
                      median(timed.values()),1000*len(timed)/sum(timed.values()),d['peak_mib'] if name=='raft' else 'CPU'])
    table('Motion', ['Method','Detected /4','False /12','Mean error px','Median','Pairs/s','MiB'],motion)
    masks=get('masks')
    text.extend(['', 'SAM mask plus SigLIP 384 first hits out of 14 = '+str(sum(x['order'][0]==x['expected'] for x in masks['rows']))+'.'])
    return '\n'.join(text)+'\n'


if __name__=='__main__':
    report=audit(Path(sys.argv[1] if len(sys.argv)>1 else 'outputs/GateC'))
    Path(sys.argv[2] if len(sys.argv)>2 else 'docs/rd/GATE_C_RESULTS.md').write_text(report,encoding='utf-8')
