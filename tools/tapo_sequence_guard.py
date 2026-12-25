"""Offline conservative selection, no reviewed labels used by the selector."""
from tools.tapo_sequence_compare import ranking

def second(a):
    def vote(v):
        return v[1]>.5 and v[1]-v[2]>.10
    votes=a['context']
    return any(v[0]==a['i'] and vote(v) for v in votes) and sum(map(vote,votes))>=2

def guard(rows,q,label,additional=()):
    ranked=ranking(rows,q,label,event=True,contrast=True,specialist=True)
    eligible=[a for a in ranked if a['scores'][q]['specific']-a['scores'][q].get('distractor',0)>.10]
    if eligible or label!='laptop':return eligible
    return sorted([a for a in additional if a['base'] and max(a['iou'],a.get('single',0))>=.5 and second(a)],key=lambda a:-a['conf'])

def run():
    from tools.tapo_sequence_proposals import records,manifest,out,read,write
    results={}
    for name in ('guard','context','closed'):
        results[name]={}
        for r in records:
            k=r['k']
            rows=read(out/f'v{k}.json')['rows']
            extra=read(out/f'{name}{k}.json')['rows'] if name!='guard' else []
            results[name][k]={q:[{key:a[key] for key in ('t','box','i','mode')} for a in guard(rows,q,label,extra)] for q,label in manifest['queries']}
    write(out/'guard.json',results)
if __name__=='__main__':run()
