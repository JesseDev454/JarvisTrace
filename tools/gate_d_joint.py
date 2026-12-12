"""Gate D evidence contract. Never use query targets to choose the winning box."""
import math


def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    ab=sum((r-l)*(d-u) for l,u,r,d in (a,b))
    return x*y/(ab-x*y) if ab>x*y else 0.


def localize(box, objects):
    if not box:
        return None,0.
    if len(box)!=4 or not all(math.isfinite(x) and x>=0 for x in box) or box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError('Invalid prediction geometry')
    matches=sorted(((overlap(box,x['bbox_xyxy']),x['object_id']) for x in objects),reverse=True)
    if not matches:
        return None,0.
    score,key=matches[0]
    if score<.5 or (len(matches)>1 and matches[1][0]>=.5):
        return None,score
    return key,score


def joint(video, time_ok, localized, attribute=None, action=None, relation=None, category=True):
    return all((video,time_ok,localized,category)) and all(x is None or x is True for x in (attribute,action,relation))


def same_sample(a,b):
    return (a['vid']==b['vid'] and a['source']==b['source'] and a['frame']==b['frame']
            and a['id']==b['id'] and a['box']==b['box'] and a['hashes']['mask']==b['hashes']['mask'])


def multi_scores(rows,scores):
    """Support ranking only with unambiguous overlapping neighboring samples. No claim transfer."""
    if len(rows)!=len(scores):
        raise ValueError('misaligned')
    result=[]
    for i,x in enumerate(rows):
        support=[scores[i]]
        for delta in (-16,16):
            choices=[j for j,y in enumerate(rows) if x['source']==y['source'] and x['vid']==y['vid']
                     and y['frame']==x['frame']+delta and y['label']==x['label'] and overlap(x['box'],y['box'])>=.7]
            if len(choices)==1:
                y=rows[choices[0]]
                reverse=[z for z in rows if z['source']==x['source'] and z['vid']==x['vid'] and z['frame']==x['frame']
                         and z['label']==y['label'] and overlap(y['box'],z['box'])>=.7]
                if len(reverse)==1:
                    support.append(scores[choices[0]])
        result.append(sum(support)/len(support))
    return result


def evidence(o,f):
    if f['key']!=[o['source'],o['frame'],o['id'],o['box'],o['hashes']['mask']]:
        raise ValueError('cross-observation evidence')
    q=o['quality']
    if o['fraction']<.5 or o['sam']<.5 or not q['can_resolve_category']:
        return {}
    claims={}
    if q['can_resolve_color']:
        for k in ('blue','black','red'):
            if f[k]>.5:
                claims['color']=k
    if q['can_resolve_small_marking']:
        if f['red_round_patch']:
            claims['patch']='red circular'
        if f['yellow_top']>.05:
            claims['highlight']='yellow upper region'
    if q['can_resolve_text'] and f['mask'] and f['mask'].casefold()==(f['tight'] or '').casefold():
        claims['text']=f['mask'].casefold()
    return claims
