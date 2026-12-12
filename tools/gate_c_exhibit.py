"""Private offline evidence sheet. Reuse the exact files seen by the evaluator."""
from pathlib import Path
import hashlib
import html
import json
import shutil
from PIL import Image
from tools.gate_c_real import inputs, ROOT, LABELS
from tools.rd_bench_instance_matching import _load_gallery_and_refs


def get(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())


def build():
    out=ROOT/'review'
    media=out/'media'
    media.mkdir(parents=True,exist_ok=True)
    paths,qs=inputs()
    digest=hashlib.sha256(b''.join(hashlib.sha256(p.read_bytes()).digest() for *_,p in paths)).hexdigest()
    if digest!=get('384.real')['digest'] or hashlib.sha256(LABELS.read_bytes()).hexdigest()!=get('384.real')['labels']:
        raise ValueError('Evidence changed')
    frames={(v,t):p for v,t,k,p in paths if k=='frame'}
    cases=[]
    for row in get('context')['rows']:
        if row['profile']!='384' or not row['positive']:
            continue
        for c in row['candidates']:
            i=c['i']
            if i not in (150,159,173,174):
                continue
            v,t,k,p=paths[i]
            if (v,t,k)!=(c['vid'],c['time'],'crop'):
                raise ValueError(i)
            src=frames[v,t]
            with Image.open(src) as im:
                w,h=im.size
            shutil.copyfile(src,media/src.name)
            shutil.copyfile(p,media/(str(i)+p.suffix))
            cases.append(dict(q=next(q['query'] for q in qs if q['query_id']==row['q']),
                        label=row['q']+' / '+str(int(t))+' s',w=w,h=h,src=src.name,
                        crop=str(i)+p.suffix,box=c['bbox'],v=v,score=c['value'],wide=c['context_score']))
    if len(cases)!=4:
        raise ValueError('Missing samples')
    cases.sort(key=lambda x:(x['label'][:3],int(x['label'].split()[2])))
    clips=[]
    for name,question,title in [('openclip','q01','Carrying query · OpenCLIP'),('fg','q02','Bench query · FG-CLIP2'),('qwen','q07','Absent red suitcase · Qwen')]:
        r=next(x for x in get(name+'.recheck')['rows'] if x['trial']==0 and x['q']==question)
        hit=r['hits'][0]
        src=frames[hit['vid'],hit['time']]
        dst=name+'-'+src.name
        shutil.copyfile(src,media/dst)
        with Image.open(src) as im:
            w,h=im.size
        x,y,right,bottom=hit['bbox']
        clips.append(f'<figure><svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}"><image href="media/{dst}" width="{w}" height="{h}"/><rect x="{x}" y="{y}" width="{right-x}" height="{bottom-y}" fill="none" stroke="#ffdf58" stroke-width="6"/></svg><figcaption>{title} <br>Clip {hit["vid"].split("_")[2]} · {hit["time"]} s</figcaption></figure>')
    refs,gallery=_load_gallery_and_refs()
    imgs=[]
    for key,array,title in [('ref',refs['notebook_sen403'],'Reference'),
                             ('notebook_sen403',gallery['notebook_sen403']['rgb'],'Correct book'),
                             ('green_notebook_bio101',gallery['green_notebook_bio101']['rgb'],'Distractor')]:
        Image.fromarray(array).save(media/(key+'.png'))
        imgs.append(f'<figure><img alt="{key}" src="media/{key}.png"><figcaption>{title}</figcaption></figure>')
    lines=[]
    for row in get('ocr-small')['rows']:
        if not row['expected']:
            continue
        vals=[row['expected']]+[next(x['read'] for x in get('ocr-'+n)['rows'] if x['id']==row['id']) for n in ('v4','small','medium','qwen')]
        lines.append('<tr>'+''.join('<td>'+html.escape(v or '—')+'</td>' for v in vals)+'</tr>')
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>JarvisTrace / Gate C evidence</title>
<style>
body{margin:3vw auto;padding:0 4vw;max-width:1160px;font:16px/1.5 system-ui;color:#122c39;background:#f7fafb}
h1,h2{letter-spacing:-.03em;line-height:1.16}h1{font-size:clamp(26px,3vw,42px);margin:14px 0}
a,b,small{color:#00597e}a{margin-right:18px}p{max-width:78ch}small{letter-spacing:.1em;font-weight:bold}
button{min-height:44px;font:inherit;border:0;background:#e1ecf2;color:#193541;padding:8px 17px;cursor:pointer;margin:2px}
[aria-pressed=true]{background:#00597e;color:white}button:focus-visible{outline:3px solid #cc5100}
section{display:grid;grid-template-columns:3fr 1fr;gap:24px;margin:14px 0}svg{width:100%;background:#13232d}aside img{max-width:100%;height:100px;object-fit:contain}aside{overflow-wrap:anywhere}
article{display:flex;gap:12px}figure{margin:0;flex:1;text-align:center}figure img{width:100%;height:180px;object-fit:contain;background:white}
table{border-collapse:collapse;width:100%;text-align:left}td,th{padding:8px;border-bottom:1px solid #cad9dd}
h2{border-top:1px solid #b6c7cc;padding-top:22px;margin-top:28px}
@media(max-width:780px){section{display:block}figure img{height:100px}article{display:block}figure{margin-bottom:1rem}}
</style><main>
<small>JARVISTRACE &nbsp; / &nbsp; GATE C &nbsp; / &nbsp; PRIVATE DEVELOPMENT REVIEW</small>
<h1>A correct timestamp can show the wrong object</h1>
<p>These G507 samples show a bag resting on a bench. Compare the two queries at 28 seconds. They point to almost the same pixels. A matching interval alone cannot establish carrying.</p>
<nav aria-label="Recorded examples"></nav>
<section><svg role="img" aria-label="Recorded frame with stored detector box"><image id="scene"/><rect fill="none" stroke="#ffdf58" stroke-width="4"/></svg>
<aside aria-live="polite"><small>DETECTOR CROP</small><p><img id="detail" alt="Recorded bag"></p><b id="query"></b><p id="scores"></p><p id="clip"></p></aside></section>
<p>SigLIP 2 384 with Qwen Instruct. The diagnostic cutoff is above 0.5. Scores are model outputs, not probabilities. Wider context still accepts the carrying query at two seconds.</p>
<h2>First results from the reindexed recordings</h2><article>CLIPS_HERE</article>
<p>The bench result falls outside the frozen labels, yet the frame appears to show another dark bag. Flag it for independent review. In the last frame the system returned a strong match for a red suitcase on a verified negative query. The yellow rectangle there is a fallback tile, not an object detection.</p>
<h2>Similar books / controlled synthetic images</h2><article>IMAGES_HERE</article>
<p>RoMa mean certainty favored the green book (0.125) over the blue one (0.117). ALIKED and ALIKED with LightGlue selected the blue book. This pair tests discrimination, not identity.</p>
<h2>Text from the original crops</h2><div style="overflow:auto"><table><thead><tr><th>Expected</th><th>RapidOCR v4</th><th>v6 Small</th><th>v6 Medium</th><th>Qwen</th></tr></thead><tbody>OCR_HERE</tbody></table></div>
<p>Blank predictions appear as a dash. On the other thirteen crops with no annotated text, the readers produced 0, 4, 2 and 1 extra outputs respectively.</p>
<h2>Review files</h2><a href="GATE_C_REPORT.md">Decision and limitations</a><a href="GATE_C_RESULTS.md">Full tables</a><a href="CCTV_SHOOT_SHEET.md">Recording directions</a><a href="GATE_C_MODELS.md">Model record</a>
</main><script>
const cases=DATA_HERE, el=s=>document.querySelector(s);
function select(i){
 const c=cases[i], [x,y,r,b]=c.box;
 document.querySelectorAll('button').forEach((btn,j)=>btn.setAttribute('aria-pressed',String(i===j)));
 el('svg').setAttribute('viewBox',[0,0,c.w,c.h].join(' '));
 for(const [k,v] of Object.entries({x,y,width:r-x,height:b-y}))el('rect').setAttribute(k,v);
 for(const [k,v] of Object.entries({width:c.w,height:c.h,href:'media/'+c.src}))el('#scene').setAttribute(k,v);
 el('#query').textContent=c.q;el('#detail').src='media/'+c.crop;
 el('#scores').textContent='Crop '+c.score.toFixed(3)+'  /  Wider view '+c.wide.toFixed(3);
 el('#clip').textContent=c.v+' · '+c.label;
}
cases.forEach((c,i)=>{const btn=document.createElement('button');btn.textContent=c.label;btn.onclick=()=>select(i);el('nav').append(btn)});select(2);
</script></html>"""
    (out/'index.html').write_text(page.replace('CLIPS_HERE',''.join(clips)).replace('IMAGES_HERE',''.join(imgs)).replace('OCR_HERE',''.join(lines)).replace('DATA_HERE',json.dumps(cases)),encoding='utf8')
    (out/'queries.json').write_text(json.dumps(qs,indent=2),encoding='utf8')


if __name__=='__main__':
    build()
