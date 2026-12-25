from tools.tapo_gate05 import *
import csv
from collections import Counter
def audit():
    data=load_data()
    choices={(a['k'],a['q']):a['arms'] for a in read(lab/'choices.json')}
    before={(k,q):arms['combined'] for k,q,arms in read(work/'decisions.json')}
    assert len(choices)==len(targets()) and len(before)==340*8
    grades={(int(r['k']),r['query']):r for r in csv.DictReader((work/'paired.csv').open()) if r['policy']=='combined'}
    assert len(grades)==331*8
    verified=read(out/'guard.json')['closed']
    for arm in ['person','contrast','geometry','combined']:
        def reason(key):return choices.get(key,{}).get(arm,'keep')
        def result(key):return before[key] if reason(key)=='keep' else None
        seven=[(16,'water bottle'),(16,'laptop'),(17,'water bottle'),(17,'laptop'),(18,'backpack'),(19,'chair'),(21,'backpack')]
        hits=sum(result((k,q))==[a['i'],a['t'],*a['box']] for k,q in seven for a in [verified[str(k)][q][0]])
        print(arm,hits,Counter(r['review'] for key,r in grades.items() if result(key)))
    with (lab/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['clip','camera','file','query','prior_grade','route','reason','WAT','seconds','frame','left','top','right','bottom'])
        for key,r in grades.items():
            a=before[key]
            if a:assert [int(r['frame']),float(r['seconds']),*[int(r[x]) for x in ('left','top','right','bottom')]]==a
            else:assert r['review']=='none'
            if r['review']=='supported':assert result(key)==a
            w.writerow([*map(r.get,['k','camera','file','query','review']),('primary' if result(key) else 'review' if a else 'empty'),reason(key) if a else '',*map(r.get,['time_WAT','seconds','frame','left','top','right','bottom'])])
    print(Counter((reason(key),r['review']) for key,r in grades.items() if before[key] and not result(key)))
    print(Counter((r['camera'],r['review']) for key,r in grades.items() if result(key)))
    print([(key,r['seconds']) for key,r in grades.items() if result(key) and r['review']!='supported'])
    print('demo changes',[key for key in before if key[0]<1000 and before[key]!=result(key)])
    for prefix in ['y','q']:
        items=[read(lab/f'{prefix}{k}_{q}.json') for k,q in choices]
        print(prefix,len(items),sum(len(v.get('frames',[])) for v in items),sum(v['seconds'] for v in items))
if __name__=='__main__':audit()
