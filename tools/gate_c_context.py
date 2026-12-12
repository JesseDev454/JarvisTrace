"""Post-hoc context audit. Never certify a carrying action from a single frame."""
import json,sqlite3,time,torch
from PIL import Image
from tools.gate_c_real import inputs,ROOT,DB
from src.eval_lab.adapters.embeddings import Qwen3VLRerankerAdapter


def bounds(box,width,height):
    x,y,r,s=box
    margin=max(r-x,s-y)*2
    return [int(max(x-margin,0)),int(max(y-margin,0)),int(min(r+margin,width)),int(min(s+margin,height))]


def run():
    paths,queries=inputs()
    db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True)
    frames={(vid,t):p for vid,t,k,p in paths if k=='frame'}
    model=Qwen3VLRerankerAdapter(repo_id='Qwen/Qwen3-VL-2B-Instruct',revision='89644892e4d85e24eaac8bacfd4f463576704203')
    model.load()
    rows=json.loads((ROOT/'instruct.verified.json').read_bytes())['rows']
    for row in rows:
        q=next(q for q in queries if q['query_id']==row['q'])
        start=time.perf_counter()
        for cand in row['candidates']:
            vid,t,kind,p=paths[cand['i']]
            if vid not in q['scope_video_ids']:
                raise ValueError(vid)
            with Image.open(frames[vid,t]) as src:
                image=src.convert('RGB')
            if kind=='crop':
                result=db.execute('SELECT bbox_json FROM fg_observations WHERE video_id=? AND timestamp_s=? AND crop_path=?',(vid,t,str(p))).fetchone()
                box=json.loads(result[0])
                cand['bbox']=box
                cand['region']=bounds(box,*image.size)
                image=image.crop(cand['region'])
            cand['context_score']=model.score(q['query'],[image])[0]
        row['context_ms']=1000*(time.perf_counter()-start)
        print(row['profile'],row['q'],[round(c['context_score'],3) for c in row['candidates']],flush=True)
    db.close()
    (ROOT/'context.json').write_text(json.dumps(dict(rows=rows,peak_mib=torch.cuda.max_memory_allocated()/2**20),indent=2))


if __name__=='__main__':
    run()
