"""Read-only diagnostic arms. No ground-truth inputs are used for ranking."""


def ranking(rows,q,label,*,adaptive=False,event=False,contrast=False,specialist=False,original=False):
    options=[]
    for a in rows:
        if a['label']!=label or (original and a['mode']!='original'):continue
        if not adaptive and not a['base']:continue
        if a['iou']<.5 and not (specialist and a.get('single',0)>=.5):continue
        s=a['scores'][q]
        if s['tight']<=.5:continue
        if contrast and (s['specific']<=.5 or s.get('distractor',0)>=s['specific']):continue
        # Prefer an appearance over a persistent background box for portable objects.
        bonus=.10*int(a['support']) if event else 0.
        if event and label in {'water bottle','laptop','backpack'} and a['static']:bonus-=.55
        options.append((a['conf']+bonus,a))
    return [a for _,a in sorted(options,key=lambda v:-v[0])]

def compare():
    from tools.tapo_sequence_proposals import records, read, write, out, manifest
    arms={'replay':dict(original=True),'diverse':{},'event':dict(event=True),
          'adaptive':dict(event=True,adaptive=True),
          'contrast':dict(event=True,adaptive=True,contrast=True),
          'specialist':dict(event=True,adaptive=True,contrast=True,specialist=True)}
    allout={}
    for name,kw in arms.items():
        allout[name]={}
        for r in records:
            k=r['k'];rows=read(out/f'v{k}.json')['rows']
            allout[name][k]={q:[{f:a[f] for f in ['t','box','mode','conf','support','static']} for a in ranking(rows,q,label,**kw)] for q,label in manifest['queries']}
    write(out/'arms.json',allout)
if __name__=='__main__':compare()
