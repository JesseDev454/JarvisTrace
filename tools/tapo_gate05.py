"""Offline selection, no access to review grades."""
from tools.tapo_spatial05 import *
from tools.tapo_rules import decision, evidence
def run():
    assert all(digest(f)==h for f,h in read(lab/'freeze.json').items())
    data=load_data();plan=targets()
    output=[]
    for (k,q),a in plan.items():
        y,t,l=[read(lab/f'{s}{k}_{q}.json') for s in ['y','q','light']]
        frames=y['frames']
        assert t['fr']==l['fr']==a==[frames[0]['i'],frames[0]['t'],*frames[0]['b']]
        assert all(pts[str(k)][f['i']]==f['t'] for f in frames)
        output.append(dict(k=k,q=q,a=a,median=l['median'],geometry=[evidence(q,f) for f in frames],pair=t['pair'],
            arms={p:decision(q,frames,l,t['pair'],p) for p in ['person','contrast','geometry','combined']}))
    save(lab/'choices.json',output)
if __name__=='__main__':run()
