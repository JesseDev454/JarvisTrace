import csv
from datetime import datetime,timedelta
from tools.tapo_sequence_proposals import *
index=read(d/'index.json')
arms=read(out/'arms.json')
old={(str(r['k']),a['query']):(a['t'],a['box']) for r in read(d/'fresh.json') for a in r['rows'] if a['accept']}
def first(clips):
    return {(k,q):(aa[0]['t'],aa[0]['box']) for k,c in clips.items() for q,aa in c.items() if aa}
print('replay equals baseline',first(arms['replay'])==old)
with (out/'winners.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['variant','clip','camera','filename','query','seconds','WAT','frame','left','top','right','bottom','mode','candidates'])
    for arm,clips in arms.items():
        print(arm,' '.join(k+q[0]+str(t) for (k,q),(t,b) in first(clips).items() if q!='bottle'))
        for k,c in clips.items():
            r=index[int(k)]
            for q,aa in c.items():
                base=[arm,k,r['camera_id'],r['filename'],q]
                if not aa:w.writerow(base+['']*8+[0]);continue
                a=aa[0];t=a['t']
                wat=datetime.fromisoformat(r['capture_start_utc'])+timedelta(hours=1,seconds=t)
                w.writerow(base+[t,wat.strftime('%H:%M:%S.%f')[:-3],pts[k].index(t),*a['box'],a['mode'],len(aa)])
for x in 'pdv':
    data=[read(out/f"{x}{r['k']}.json") for r in records]
    print(x,round(sum(a['seconds'] for a in data),2),sum(len(a.get('boxes',[])) or a.get('calls',a.get('frames',0)) for a in data),sum(a.get('extra',0) for a in data))
