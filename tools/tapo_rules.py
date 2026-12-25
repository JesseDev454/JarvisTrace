"""Pure Tapo replay decisions. Safe to import without local camera data."""
from tools.tapo_light_agreement import overlap

def cov(a,b):
    l,t,r,d=a;x,y,u,v=b
    return max(0,min(r,u)-max(l,x))*max(0,min(d,v)-max(t,y))/max(1,(r-l)*(d-t))
def evidence(q,f):
    b=f['b']
    match=('laptop',) if q=='laptop' else ('chair','couch') if q=='chair' else ('chair',)
    person=max([cov(b,B) for c,s,B in f['objects'] if c=='person' and s>=.5]+[0.])
    obj=max([overlap(b,B) for c,s,B in f['objects'] if c in match and s>=.15]+[0.])
    return person,obj
def decision(q,frames,light,pair,policy):
    person,obj=evidence(q,frames[0])
    if policy=='contrast':
        return 'crop conflict' if pair[1]>=.5 and pair[1]>=pair[0] else 'keep'
    if policy=='person':
        return 'person overlap' if person>=.9 else 'keep'
    if person>=.9 and obj<.5:return 'unsupported person region'
    if policy=='geometry':return 'keep'
    x,y,u,v=frames[0]['b']
    if q=='laptop':
        clipped=(y<=2 or v>=light['height']-2) and (u-x)>=3*(v-y)
        if clipped:
            corroboration=sum(evidence(q,f)[1]>=.5 for f in frames)
            return 'partial screen, two votes' if corroboration>=2 else 'partial screen'
    elif light['median']<16 and (len(frames)<2 or evidence(q,frames[1])[1]<.5):
        return 'dark, uncorroborated seat'
    return 'keep'
def device_ok(pair):
    target,tablet=pair
    return tablet<.5 or target>tablet+.10

def additional_ok(q,pair):
    target,distractor=pair
    return target>=.85 and target-distractor>.10

def select(q,t,probe_scores,arm):
    before=t['before']
    if arm=='no_penalty':
        return t.get('plain',before)
    if q=='laptop' and before and arm in ('devices','combined'):
        return before if device_ok(probe_scores[q]['pair']) else None
    if not before and 'test' in t and arm in ('stationary','combined','recurring'):
        if arm=='recurring' or additional_ok(q,probe_scores[q]['pair']):return t['test']
    return before
