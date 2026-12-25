from tools.tapo_batch_review import *
from tools.tapo_batch_compare import check,pairs
from collections import Counter
import csv
from datetime import datetime,timedelta
keys=entries()
assert len(keys)==318
# Source crop review IDs only, no inputs to either search policy.
def label(j,q):
    if q=='backpack':
        assert j<=55
        if j in (5,26):return 'uncertain'
        if j in (23,24,28):return 'wrong'
        if j==18:return 'uncertain'
        return 'supported'
    if 'bottle' in q:
        assert 99<=j<=133 or j==317
        if j in (117,121):return 'uncertain'
        if j in [102,103,104,*range(108,117),120,122,123,*range(127,133)]:return 'supported'
        return 'wrong'
    if q=='laptop':
        assert 220<=j<=316
        if j==298:return 'wrong'
        if j in (261,276,281) or j>=284:return 'uncertain'
        return 'wrong'
    if q=='black plastic chair':
        assert 56<=j<=98
        return 'supported' if 86<=j<=88 else 'uncertain' if j==66 else 'wrong'
    assert q=='chair' and (56<=j<=98 or 134<=j<=219)
    if j in (66,134,136,143,144,186,187,198,200,202,204,206,207) or 77<=j<=88 or 90<=j<=98 or 152<=j<=166 or 169<=j<=183 or 188<=j<=190:return 'supported'
    if j in (149,151,167,168,185,217):return 'uncertain'
    return 'wrong'
def report():
    check()
    docs=read(root/'batch.json')
    assert len(docs)==331
    assert all(digest(f)==h for f,h in read(root/'freeze.json').items())
    rows=read(root/'results.json')
    assert rows==[[r['k'],*v] for r in docs for v in pairs(root/'scores',r['k'])]
    assert len(rows)==2648
    data={r['k']:r for r in docs}
    report=[]
    for k,q,a,b in rows:
        r=data[k]
        def item(x):
            if not x:return ['none']+['']*8
            j=keys.index((k,*x))
            wat=datetime.fromisoformat(r['start'])+timedelta(hours=1,seconds=x[1])
            return [label(j,q),j,wat.strftime('%H:%M:%S.%f')[:-3],*x]
        report.append([k,r['camera'],r['filename'],q,*item(a),*item(b)])
    with (root/'review.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['clip','camera','file','query']+[v+'_'+h for v in ['old','new'] for h in ['review','region','wat','frame','seconds','left','top','right','bottom']])
        w.writerows(report)
    for g in ['all','CAM-01','CAM-02','other325',*[q for q,l in manifest['queries']]]:
        group=[r for r in report if g=='all' or g in (r[1],r[3]) or g=='other325' and r[0] not in [1182,1183,1305,1307,1312,1314]]
        print(g,len(group),*[tuple(sum(r[i]==s for r in group) for s in ['supported','wrong','uncertain']) for i in (4,13)])
    print(Counter((r[4],r[13]) for r in report))
    print('new errors',[(r[0],r[3],r[14],r[17],r[15]) for r in report if r[13]=='wrong' and r[5]!=r[14]])
    for x in ['p','d','v','closed']:
        ds=[read(root/f"scores/{x}{k}.json") for k in data]
        print(x,len(ds),round(sum(a['seconds'] for a in ds),1))
if __name__=='__main__':report()
