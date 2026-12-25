"""Local comparison with the frozen tapo_dev01 development observations."""
from pathlib import Path
import json, statistics, sys, math
from collections import Counter

# Reference locations from independent source review in tapo_dev01/agreement.py.
targets={(13,1):(48,[1630,710,1697,855]),(35,1):(1.02,[1260,35,1510,710]),(34,4):(None,[1420,580,2190,990])}
negatives={(k,j) for k in [13,35,12,34] for j in [2,3]}|{(12,1),(34,1)}
def iou(a,b):
    def area(t):return max(0,t[2]-t[0])*max(0,t[3]-t[1])
    ab=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return ab/(area(a)+area(b)-ab)

def score(root):
    report=json.loads((root/'timings.json').read_text())
    old=json.loads(Path('outputs/tapo_dev01/agreement.json').read_text())
    prev={(a['k'],a['j']):a for a in old}
    assert len(prev)==24 and len(report['index'])==8
    out={}
    for dense in [True,False]:
        rows=[r for r in report['index'] if r['dense']==dense]
        out['dense_index' if dense else 'fast_index']=dict(times={x['k']:x['seconds'] for x in rows},
            total=sum(x['seconds'] for x in rows),calls=sum(x['secondary'] for x in rows),
            bytes=sum(x['crop_bytes'] for x in rows))
    def signature(a):
        return (a['accept'],a['t'] if a['accept'] else None,a['box'] if a['accept'] else None)
    base={}
    for mode in ['dense','fast','warm','repeat']:
        rows=[x for x in report['runs'] if x['mode']==mode]
        expected=1 if mode in ('dense','fast') else 2
        assert Counter((x['k'],x['j']) for x in rows)==Counter({p:expected for p in prev})
        values=sorted(r['seconds']*1000 for r in rows)
        stats=dict(total=sum(values)/1000,median_ms=statistics.median(values),p95_ms=values[math.ceil(.95*len(values))-1],
                   calls=sum(x['called'] for x in rows),cache_hits=sum(x['cached'] for x in rows),
                   changes=[],prior_changes=[],positive=[],negative=[],challenge=[],accepted=[])
        for a in rows:
            key=a['k'],a['j']
            ref=prev[key]
            if mode=='dense':base[key]=a
            if signature(a)!=signature(base[key]):stats['changes'].append(key)
            if a['accept']!=ref['keep'] or a['accept'] and (a['t']!=ref['t'] or iou(a['box'],ref['box'])<.5):
                stats['prior_changes'].append(key)
            if a['accept']:
                stats['accepted'].append(key)
                if key in targets:
                    t,b=targets[key]
                    if (t is None or abs(t-a['t'])<.05) and iou(a['box'],b)>=.5:
                        stats['positive'].append([key,a['t'],round(iou(a['box'],b),3)])
                if key in negatives: stats['negative'].append(key)
                if key==(35,4):stats['challenge'].append(key)
        out[mode]=stats
    (root/'analysis.json').write_text(json.dumps(out,indent=2))
    for key,v in out.items():
        print(key,{k:x for k,x in v.items() if k!='accepted'})

if __name__=='__main__':score(Path(sys.argv[1]))
