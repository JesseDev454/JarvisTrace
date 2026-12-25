from tools.tapo_fabric06 import *
from collections import Counter
import csv
def audit():
    items=read(folder/'routes.json')
    prev={(int(r['clip']),r['query']):r for r in csv.DictReader((lab/'paired.csv').open())}
    original=read(out/'guard.json')['closed']
    events=[(16,'water bottle'),(16,'laptop'),(17,'water bottle'),(17,'laptop'),(18,'backpack'),(19,'chair'),(21,'backpack')]
    assert len(prev)==2648 and len(items)==len({(k,q) for k,q,_,_ in items})==2720
    ds={r['k']:r for r in load_data()}
    byarm=Counter();changes=[];bottles=[];confirmed=set()
    for k,q,a,routes in items:
        if k<1000:
            assert routes['prior']==routes['both']
            if (k,q) in events:
                b=original[str(k)][q][0]
                assert a==[b['i'],b['t'],*b['box']] and routes['both']=='primary'
                confirmed.add((k,q))
            continue
        r=prev[k,q]
        assert routes['prior']==r['route']
        if a:
            assert a==[int(r['frame']),float(r['seconds']),*[int(r[h]) for h in ('left','top','right','bottom')]]
            assert pts[str(k)][a[0]]==a[1]
        if r['prior_grade']=='supported':assert routes['both']=='primary'
        for arm,route in routes.items():
            byarm[arm,r['prior_grade'] if route=='primary' else route]+=1
        if routes['both']!=routes['prior']:changes.append((k,q,r['prior_grade'],a))
        if q in ('water bottle','bottle') and a:bottles.append((k,q,r['prior_grade']))
        r['new_route']=routes['both']
    assert len(confirmed)==7
    with (folder/'paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=next(iter(prev.values())).keys());w.writeheader();w.writerows(prev.values())
    scores=[read(p) for p in folder.glob('p*.json')]
    print(len(confirmed),changes,Counter(g for k,q,g in bottles),len(scores),sum(z['seconds'] for z in scores))
    print(byarm)
    print(Counter((r['camera'],r['prior_grade']) for r in prev.values() if r['new_route']=='primary'))
    print(sum(q in ('bottle','water bottle') and a is not None for k,q,a,z in items))
if __name__=='__main__':audit()
