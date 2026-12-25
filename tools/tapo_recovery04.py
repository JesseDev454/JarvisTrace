"""Frozen development arms. Does not use review labels to score or select."""
from tools.tapo_probe04 import *
from tools.tapo_rules import select, device_ok, additional_ok
arms=['before','no_penalty','devices','recurring','stationary','combined']
def key(a):return [a['i'],a['t'],*a['box']] if a else None
def run():
    assert all(digest(f)==h for f,h in read(work/'freeze.json').items())
    data=load_data()
    batch={(k,q):b for k,q,a,b in read(root/'results.json')}
    demo=read(out/'guard.json')['closed']
    output=[]
    for r in data:
        k=r['k'];folder=out if k<1000 else root/'scores'
        rows=read(folder/f'v{k}.json')['rows']
        tasks=plans(r)
        scores=read(work/f'e{k}.json')['scores']
        for q,cat in manifest['queries']:
            t=tasks[q]
            if 'test' in t:
                assert t['idx']==scores[q]['i'] and t['box']==scores[q]['box']
            if cat in ('water bottle','backpack','laptop'):
                # Only remove persistence penalty. Preserve support, contrast and fallback.
                z=guard([dict(a,static=False) for a in rows],q,cat)
                if z:t['plain']=z[0]
            choices={a:key(select(q,t,scores,a)) for a in arms}
            if k<1000:
                vs=demo[str(k)][q]
                assert choices['before']==key(vs[0] if vs else None)
            else:assert choices['before']==batch[k,q]
            output.append([k,q,choices])
    assert len(output)==340*8
    save(work/'decisions.json',output)
if __name__=='__main__':run()
