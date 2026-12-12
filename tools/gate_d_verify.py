"""Post-hoc targeted verifier, strictly isolated masks. Never read answers during selection."""
import sys
import time
import math
from tools import gate_d_regions as g
from tools.gate_d_joint import evidence
from src.fine_grained.query_parser import parse_query
from src.eval_lab.adapters.embeddings import Qwen3VLRerankerAdapter


def plan():
    obs=g.read('regions')
    feats=g.read('features')
    pairs={}
    queries=g.manifest()['queries']
    for profile in ('openclip','384','512'):
        ranks=g.read(profile+'-regions')
        for q,r in zip(queries,ranks,strict=True):
            if q['query_id']!=r['q']:
                raise ValueError('misaligned query')
            parsed=parse_query(q['query'])
            if not parsed.target_category or parsed.complexity in ('spatial','temporal'):
                continue
            candidates=[]
            for j in sorted(range(len(obs)),key=lambda j:-r['scores']['tight'][j]):
                o=obs[j]
                if o['vid'] not in q.get('scope_videos',[o['vid']]):
                    continue
                quality=o['quality']
                if not quality['can_resolve_category'] or o['sam']<.5 or o['fraction']<.5:
                    continue
                if parsed.requires_fine_detail and not quality['can_resolve_small_marking']:
                    continue
                claims=evidence(o,feats[j])
                if parsed.requires_ocr and not all(claims.get('text')==x.casefold() for x in parsed.ocr_terms):
                    continue
                if parsed.primary_colors and claims.get('color') not in parsed.primary_colors:
                    continue
                candidates.append(j)
                if len(candidates)==4:
                    break
            for j in candidates:
                key=(r['q'],j)
                if key not in pairs:
                    pairs[key]=dict(q=r['q'],query=q['query'],category=parsed.target_category,
                                    id=j,key=feats[j]['key'],profiles=[])
                pairs[key]['profiles'].append(profile)
    return list(pairs.values())


def run():
    start=time.perf_counter()
    obs=g.read('regions')
    rows=plan()
    replay='--replay' in sys.argv
    if replay:
        rows.reverse()
    model=Qwen3VLRerankerAdapter(repo_id='Qwen/Qwen3-VL-2B-Instruct',revision='89644892e4d85e24eaac8bacfd4f463576704203')
    model.load()
    print(len(rows),flush=True)
    for i,x in enumerate(rows):
        o=obs[x['id']]
        now=time.perf_counter()
        score=model.score(x['query'],[g.image(o,k) for k in ('mask','tight')])
        if len(score)!=2 or not all(math.isfinite(s) for s in score):
            raise ValueError(i)
        x.update(mask=score[0],tight=score[1],ms=1000*(time.perf_counter()-now))
        if i%20==0:
            print(i,flush=True)
    g.write('replay' if replay else 'isolated',rows,start)


if __name__=='__main__':
    g.ROOT=g.ROOT/'expanded'
    run()
