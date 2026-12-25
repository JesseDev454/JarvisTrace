from tools.tapo_recovery04 import *
import csv
from collections import Counter
from datetime import datetime,timedelta

def evaluate():
    labels={}
    for row in csv.DictReader((root/'review.csv').open()):
        for prefix in ('old_','new_'):
            if row[prefix+'review']=='none':continue
            k=int(row['clip']);q=row['query']
            ix=tuple(int(row[prefix+x]) for x in ['frame','left','top','right','bottom'])
            labels[(k,q,ix)]=row[prefix+'review']
    events={(16,'water bottle'):15,(17,'water bottle'):13.26,(16,'laptop'):50,(17,'laptop'):46.92,(18,'backpack'):25,(19,'chair'):18.36,(21,'backpack'):46.92}
    data={r['k']:r for r in load_data()}
    decisions=read(work/'decisions.json')
    with (work/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['k','camera','file','query','policy','review','time_WAT','seconds','frame','left','top','right','bottom'])
        for arm in arms:
            totals=Counter();changes=Counter();other=[];correct=0
            for k,q,sel in decisions:
                r=data[k];a=sel[arm]
                if k<1000:
                    if (k,q) in events:
                        correct+=int(a is not None and a[1]==events[k,q] and a==sel['before'])
                    if a!=sel['before']:print(arm,'demo diff',k,q,a)
                    continue
                def grade(v):
                    if not v:return 'none'
                    return labels.get((k,q,(v[0],*v[2:])), 'ungraded')
                g=grade(a);totals[g]+=1
                if a!=sel['before']:
                    changes[grade(sel['before']),g]+=1
                if g=='ungraded':other.append([k,q,a])
                if a:
                    assert a[1]==pts[str(k)][a[0]]
                    stamp=(datetime.fromisoformat(r['start'])+timedelta(hours=1,seconds=a[1])).strftime('%H:%M:%S.%f')[:-3]
                    tail=[stamp,a[1],a[0],*a[2:]]
                else:tail=['']*7
                w.writerow([k,r['camera'],r['filename'],q,arm,g,*tail])
            print(arm,correct,dict(totals),dict(changes),other[:3])
if __name__=='__main__':evaluate()
