"""Offline custody checks for the 21-take object evaluation. No model or production imports."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from fractions import Fraction
from zoneinfo import ZoneInfo

from tools.gate_b_seal import inventory, CLIPS


TAKES=[(f'S{i:02}',light,take) for i in range(1,7) for light in ('standard','dim','backlit')
       for take in (('case','bag') if i==6 else ('main',))]
REVIEWS=['review-a.jsonl','review-b.jsonl','reconciled.jsonl']
FIELDS='sha256 query_id description state object_id category frame start_s end_s box attributes action movement_start_s movement_end_s feature_px distance_m ruler_px reviewer full_review'.split()


def require(test,reason):
    if not test:
        raise ValueError(reason)


def init(root):
    root.mkdir(exist_ok=False,parents=True)
    with (root/'clips.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(CLIPS)
        for protocol,lighting,take in TAKES:
            writer.writerow(['',protocol,'','','sealed',lighting,take,''])
    for path in REVIEWS+['queries.jsonl']:
        (root/path).touch(exist_ok=False)
    (root/'schema.json').write_text(json.dumps(dict(fields=FIELDS,query_fields=['sha256','query_id','description','required_attributes','required_action'],
        states=['visible','absent','uncertain','unreadable','obscured'],box='xyxy original pixels',
        frame='zero-based integer',times='recording-local seconds, exclusive end',attributes='visible key/value strings only'),indent=2))


def scalar(v):
    return type(v) in (float,int) and math.isfinite(v)


def text(v):
    return type(v)==str and bool(v.strip()) and v==v.strip()


def validate(row,c):
    require(set(row)==set(FIELDS),'unexpected annotation schema')
    require(all(text(row[k]) for k in ['reviewer','query_id','description']) and row['full_review'] is True,'full review required')
    state=row['state']
    require(state in ('visible','absent','uncertain','unreadable','obscured'),'invalid state')
    if state!='visible':
        require(all(row[k] is None for k in FIELDS[4:-2]),'unresolved or absent cannot carry positive evidence')
        return
    require(text(row['object_id']) and text(row['category']),'physical ID and category required')
    require(type(row['frame'])==int and row['frame']>=0,'invalid frame')
    t=float(row['frame']/Fraction(c['rate']))
    a,b=row['start_s'],row['end_s']
    require(scalar(a) and scalar(b) and 0<=a<=t<b<=c['duration'],'invalid observation time')
    box=row['box']
    require(type(box)==list and len(box)==4 and all(map(scalar,box)) and
            0<=box[0]<box[2]<=c['width'] and 0<=box[1]<box[3]<=c['height'],'bad box')
    require(type(row['attributes'])==dict and all(text(k) and text(v) for k,v in row['attributes'].items()),'attributes')
    f,d,r=(row[k] for k in ['feature_px','distance_m','ruler_px'])
    require(all(map(scalar,(f,d,r))) and 0<=f<=box[2]-box[0] and 0<d<100 and 0<r<=c['width'],'invalid scale')
    if row['attributes']:
        require(f>0,'feature must be measurable')
    lo,hi=row['movement_start_s'],row['movement_end_s']
    if row['action'] is None:
        require(lo is None and hi is None,'unbound event')
    else:
        require(text(row['action']) and scalar(lo) and scalar(hi) and a<=lo<=t<hi<=b,'event outside visible time')


ALLOWED_FRAME_RATES = (15, 20, 24, 25, 30)


def validate_set(clips):
    sealed=[v for v in clips.values() if v['split']=='sealed']
    require(len(sealed)==21 and {(v['protocol'],v['lighting'],v['take']) for v in sealed}==set(TAKES),'need 21 distinct takes')
    require(len({v['session'].casefold() for v in sealed})==6,'need six sessions')
    for v in sealed:
        ZoneInfo(v['timezone'])
        require(Fraction(v['rate']) in ALLOWED_FRAME_RATES,'shoot sheet requires constant 15, 20, 24, 25, or 30 fps (Tapo C200 native)')


def read(file):
    return [json.loads(line) for line in file.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def compare(clips,queries,sets):
    validate_set(clips)
    keys={(x['sha256'],x['query_id'],x['description']) for x in queries}
    require(len(keys)==len(queries)==len({k[:2] for k in keys}) and {k[0] for k in keys}==set(clips),'query coverage')
    specs={(x['sha256'],x['query_id']):x for x in queries}
    for q in queries:
        attrs=q['required_attributes']
        require(type(attrs)==list and all(text(k) for k in attrs),'required attributes')
        require(q['required_action'] is None or text(q['required_action']),'required action')
    reviewers=[]
    all_splits={}
    for rows in sets:
        require({(x['sha256'],x['query_id'],x['description']) for x in rows}==keys,'unreviewed queries')
        people={x['reviewer'].strip().casefold() for x in rows}
        require(len(people)==1,'one reviewer per sheet')
        reviewers.append(people.pop())
        decisions={}
        seen=set()
        samples={}
        for x in rows:
            c=clips[x['sha256']]
            validate(x,c)
            key=(x['sha256'],x['query_id'])
            require(decisions.setdefault(key,x['state'])==x['state'],'conflicting labels')
            sample=key+(x['frame'],x['object_id'])
            require(sample not in seen,'duplicate sample')
            seen.add(sample)
            if x['state']=='visible':
                spec=specs[key]
                require(set(spec['required_attributes'])<=set(x['attributes']),'missing requested attribute')
                require(spec['required_action']==x['action'],'wrong action')
                oid=x['object_id'].casefold()
                require(all_splits.setdefault(oid,c['split'])==c['split'],'physical item leakage')
                ident=(x['sha256'],x['frame'],oid)
                facts=(x['box'],x['category'],x['attributes'])
                require(samples.setdefault(ident,facts)==facts,'contradictory object evidence')
    require(len(reviewers)==3 and reviewers[0]!=reviewers[1],'reviewers must be independent')
    def signature(rows):
        return sorted(json.dumps({k:v for k,v in x.items() if k!='reviewer'},sort_keys=True) for x in rows)
    # Original decisions are preserved. Any differences require explicit dual signoff.
    return not (signature(sets[0])==signature(sets[1])==signature(sets[2]))


def seal(root):
    clips=inventory(root)
    names=['clips.csv','queries.jsonl',*REVIEWS]
    files={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}
    sets=[read(root/p) for p in REVIEWS]
    different=compare(clips,read(root/'queries.jsonl'),sets)
    record=dict(version='D1',clips=clips,sheets=files,disagreement=different)
    for i in (0,1):
        attestation=json.loads((root/f'approval-{i+1}.json').read_bytes())
        require(attestation==dict(reviewer=sets[i][0]['reviewer'],approved_sha256=files[REVIEWS[2]],
                                  independently_reviewed=True,disagreements_resolved=True),'reviewer signoff missing')
        record[f'approval{i+1}']=attestation
    for n,h in files.items():
        require(hashlib.sha256((root/n).read_bytes()).hexdigest()==h,'sheet changed')
    payload=json.dumps(record,sort_keys=True,indent=2).encode()
    with (root/'object-seal.json').open('xb') as f:
        f.write(payload)
    print(hashlib.sha256(payload).hexdigest())


if __name__=='__main__':
    mode,path=sys.argv[1:]
    root=Path(path)
    if mode=='inventory':
        clips=inventory(root)
        validate_set(clips)
        print(json.dumps(clips,indent=2))
    else:
        {'init':init,'seal':seal}[mode](root)
