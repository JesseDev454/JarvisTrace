from pathlib import Path
import statistics,json,sys
base=Path("outputs/gateB")
results={}
keys=None
if not __debug__ or len(sys.argv)!=4 or not all(x.isalnum() for x in sys.argv[1:3]):
    raise SystemExit("Run with assertions enabled and supply forward ID, reverse ID, new output JSON")
a, b, target=sys.argv[1:]
assert a!=b
for run in (a+"768",a+"256",b+"256",b+"768"):
    directory=base/run
    data=json.loads((directory/"summary.json").read_text())
    rows=data["rows"]
    assert len(rows)==13
    pattern=[]
    scored=0
    for r in rows:
        raw=json.loads((directory/(r["id"]+".json")).read_text())
        assert len(raw["accepted_results"])==r["n"] and r["reranker"]=="cuda:0"
        scores=[c["channels"]["vlm_rerank_score"] for c in raw["all_candidates"] if c["channels"]["vlm_rerank_score"] is not None]
        assert len(scores)==5
        scored+=len(scores)
        pattern.append((r["id"],[(x["video_id"],x["start_seconds"],x["end_seconds"]) for x in raw["accepted_results"]]))
    sample=json.loads((base/run[:-3]/(run[-3:]+".json")).read_text())
    assert len(sample)==10 and min(x['free_mib'] for x in sample)>=5868
    assert max(x['busy_pct'] for x in sample)<=10 and data['headroom']==int(run[-3:])
    assert len({r['id'] for r in rows})==13
    ms=[r["ms"] for r in rows[1:]]
    results[run]=dict(queries=len(rows),scored=scored,matching_order=keys is None or keys==pattern,
        first_hits=sum(r["positive"] and r["ranks"][:1]==[1] for r in rows),
        negatives_returned=sum(not r["positive"] and r["n"]>0 for r in rows),
        cold=rows[0]["ms"],warm_median=statistics.median(ms),warm_max=max(ms),
        utilization=[min(s["busy_pct"] for s in sample),max(s["busy_pct"] for s in sample)],
        gpu=data["gpu"])
    if keys is None:keys=pattern
    print(run, {k:v for k,v in results[run].items() if k!='gpu'})
with open(target,"x") as out: out.write(json.dumps(results,indent=2)+"\n")
