from tools.tapo_batch03 import *
from tools.tapo_sequence_compare import ranking
from tools.tapo_sequence_guard import guard
from collections import Counter
import csv
def pairs(folder,k):
    rows=read(folder/f'v{k}.json')['rows']
    closed=read(folder/f'closed{k}.json')['rows']
    for q,label in manifest['queries']:
        old=ranking(rows,q,label,original=True)
        new=guard(rows,q,label,closed)
        def key(a):return [a[0]['i'],a[0]['t'],*a[0]['box']] if a else None
        yield q,key(old),key(new)
def check():
    frozen=read(out/'guard.json')['closed']
    baseline=read(out/'arms.json')['replay']
    hits={}
    for r in records:
        k=str(r['k'])
        for q,old,new in pairs(out,r['k']):
            for v,f in [(old,baseline),(new,frozen)]:
                target=f[k][q]
                assert (v[1:] if v else [])==([target[0]['t'],*target[0]['box']] if target else [])
            if new:hits[(int(k),q)]=new[1]
    for k,q,t in [(16,'water bottle',15),(16,'laptop',50),(17,'water bottle',13.26),(17,'laptop',46.92),(18,'backpack',25),(19,'chair',18.36),(21,'backpack',46.92)]:
        assert hits[k,q]==t
    print('Score replay identical on 72 comparisons, all seven events retained.')
def build():
    check()
    ts=read(root/'times.json')
    counts=Counter();results=[]
    for r in read(root/'batch.json'):
        k=r['k']
        if not (root/f'scores/closed{k}.json').exists():continue
        for q,old,new in pairs(root/'scores',k):
            for a in (old,new):
                if a:assert ts[str(k)][a[0]]==a[1] and 0<=a[2]<a[4]<=2304 and 0<=a[3]<a[5]<=1296
            counts[r['camera'],q,'same' if new==old and old else 'changed' if new and old else 'added' if new else 'removed' if old else 'none']+=1
            results.append([k,q,old,new])
    save(root/'results.json',results)
    print(len(results),Counter({c:sum(v for (n,q,t),v in counts.items() if t==c) for c in ['same','added','removed','changed','none']}))
    for cam in ['CAM-01','CAM-02']:
        for q,_ in manifest['queries']:print(cam,q,*[counts[cam,q,t] for t in ['same','added','removed','changed']])
if __name__=='__main__':build()
