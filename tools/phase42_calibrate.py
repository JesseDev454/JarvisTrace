"""Fit and evaluate frozen Phase 4.2 cosine floors from Phase 4.1 candidate records."""
import argparse
from collections import defaultdict

import json
from pathlib import Path
import statistics

SOURCES = ('frame','object','context','track')


def cosine_values(query):
    for window in query['windows']:
        for channel, evidence in window['channels'].items():
            yield channel, evidence['similarity']


def rank(query, floors):
    candidates = defaultdict(list)
    for ordinal, window in enumerate(query['windows']):
        for channel, evidence in window['channels'].items():
            if evidence['similarity'] >= floors.get(channel,-1):
                candidates[channel].append((evidence['rank'],ordinal))
    scores = defaultdict(float)
    for channel in sorted(candidates):
        for i, (_, ordinal) in enumerate(sorted(candidates[channel]),1):
            scores[ordinal] += 1/(60+i)
    return [query['windows'][i] for i in sorted(scores, key=lambda i:
        (-scores[i],query['windows'][i].get('camera_id',''),query['windows'][i]['video_id'],query['windows'][i].get('source_sha256',''),
         query['windows'][i]['start']))]


def metrics(queries, floors):
    rows=[]
    for query in queries:
        ranked=rank(query,floors)
        hits=[i for i,w in enumerate(ranked,1) if w['relevant']]
        rows.append(dict(query=query['query'],present=query['present'],returned=len(ranked),
                         rank=hits[0] if hits else None, top5=sum(i<=5 for i in hits),
                         expected=query['relevant_windows']))
    positives=[r for r in rows if r['present']]
    negatives=[r for r in rows if not r['present']]
    return dict(queries=rows, precision5=statistics.mean(r['top5']/5 for r in positives),
        recall5=statistics.mean(r['top5']/r['expected'] for r in positives),
        hit5=sum(r['top5']>0 for r in positives),
        mrr=statistics.mean(1/r['rank'] if r['rank'] else 0 for r in positives),
        false_reject=sum(r['returned']==0 for r in positives)/len(positives),
        absent_reject=sum(r['returned']==0 for r in negatives)/len(negatives),
        false_accept=sum(r['returned']>0 for r in negatives)/len(negatives))


def fit(queries, options):
    baseline={r['query'] for r in metrics(queries,{})['queries'] if r['top5']}
    best=None
    for floors in options:
        m=metrics(queries,floors)
        if not baseline <= {r['query'] for r in m['queries'] if r['top5']}:
            continue
        key=(m['absent_reject'],m['hit5'],-sum(floors.values()))
        if best is None or key>best[0]:
            best=(key,floors)
    return best[1] if best else {}


def distribution(queries):
    values=defaultdict(list)
    maxima={}
    for q in queries:
        if not q['present']:
            maxima[q['query']] = max((value for _,value in cosine_values(q)),default=None)
        for w in q['windows']:
            for channel,e in w['channels'].items():
                key=(channel,'overlap' if w['relevant'] else 'nonoverlap',e['category'] or 'unclassified')
                values[key].append(e['similarity'])
    return dict(absent_maxima=maxima,groups={'/'.join(key):dict(n=len(a),min=min(a),
        median=statistics.median(a),max=max(a)) for key,a in sorted(values.items())})


def calibrate(report):
    profiles={k:v for k,v in report['profiles'].items() if k!='legacy-frame'}
    thresholds=[-.01,.18,.20,.22,.24,.26,.28,.30,.32,.34,.36,.38,.40]
    fixed=fit(profiles['context'], ({'context': v} for v in thresholds)).get('context',-1)
    frozen={}
    for name,queries in profiles.items():
        by_channel=defaultdict(list)
        for query in queries:
            for channel, score in cosine_values(query):
                by_channel[channel].append(score)
        common=({c:v for c in by_channel} for v in thresholds)
        means={c:(statistics.mean(a),statistics.pstdev(a)) for c,a in by_channel.items()}
        normalized=({c:mean+z*spread for c,(mean,spread) in means.items()}
                    for z in [-10,-1,0,1,2,3])
        frozen[name]=dict(baseline={}, fixed_context_floor={c:fixed for c in by_channel},
                          profile_floor=fit(queries,common),
                          normalized_floor=fit(queries,normalized))
    return frozen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidates',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--frozen',type=Path)
    args=parser.parse_args()
    report=json.loads(args.candidates.read_text())
    if args.frozen:
        policy=json.loads(args.frozen.read_text())['policies']
    else:
        policy=calibrate(report)
    results={name:{kind:metrics(report['profiles'][name], floors)
                   for kind,floors in options.items()} for name,options in policy.items()}
    args.output.write_text(json.dumps(dict(annotations_sha256=report['annotations_sha256'],
        version='cosine-floor-v1',policies=policy,results=results,
        distributions={k:distribution(v) for k,v in report['profiles'].items()}),indent=2))


if __name__=='__main__':
    main()
