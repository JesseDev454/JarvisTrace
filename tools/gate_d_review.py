"""Generate the Gate D private review and portable independent score audit."""
from pathlib import Path
import json
import hashlib
import shutil
import subprocess
import zipfile
import sys
from tools.gate_d_audit import audit, read

ROOT=Path('outputs/GateD')
DOCS=Path('docs/rd')
OUT=ROOT/'review'
RAW=OUT/'raw'


def build():
    report=read(ROOT/'benchmark.json')
    manifest=read(Path('datasets_rd/controlled_fine_grained/controlled_manifest.json'))
    lines=['# Gate D object-level benchmark','',
           'Development fixtures only. Each entry counts first results out of 19 positive prompts, including abstentions in the denominator. Attribute /9, action /2, relation /3 and rejection /6 use their own denominators. Joint @5 requires a single qualifying result. Wrong box counts time hits without the requested localized object.','',
           '| Method | Video | Time | Target IoU | Attribute | Action | Relation | Joint | Joint @5 | Wrong box | Positive abstentions | Negatives rejected |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for arm,x in report['metrics'].items():
        lines.append('| '+arm+' | '+' | '.join(str(x[k]) for k in ('video1','time1','localized1','attribute1','action1','relation1','joint1','joint5','time_wrong_object','abstain_positive','negative_rejected'))+' |')
    lines+=['','## Verified arm outcomes by first result','',
            '| Query | OpenCLIP | SigLIP 384 | SigLIP 512 |','|---|---|---|---|']
    for i,q in enumerate(manifest['queries']):
        values=[]
        for p in ['openclip','384','512']:
            row=report['traces']['expanded/'+p+'/verified'][i]
            if row['query']!=q['query_id']:
                raise ValueError('query order')
            top=row['pred'][:1]
            values.append(('joint' if top[0]['joint'] else 'incomplete') if top else ('abstain' if row['positive'] else 'rejected'))
        lines.append('| '+q['query_id']+' · '+q['query']+' | '+' | '.join(values)+' |')
    lines+=['','## Processing times','',
            'Each process includes loading. Peak allocated PyTorch MiB excludes non-PyTorch and other processes. Medians for the standard engine exclude the first query. Reranking uses the same index. Region times measure embedding and scoring only.','',
            '| Stage | Seconds | Peak MiB | Median search ms |','|---|---|---|---|']
    for name,x in report['costs'].items():
        if isinstance(x,dict):
            lines.append(f"| {name} | {x.get('index_s',x.get('seconds')):.2f} | {x['peak_mib']:.1f} | {x.get('ms',x.get('median_query_ms')):.2f} |")
    for n in ['proposals','regions','expanded/proposals','expanded/regions','expanded/features','expanded/lightglue','expanded/isolated','expanded/replay','motion']:
        x=read(ROOT/(n+'.json'))
        lines.append(f"| {n} | {x['seconds']:.2f} | {x['peak_mib']:.1f} | — |")
    (DOCS/'GATE_D_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    RAW.mkdir(parents=True,exist_ok=True)
    (RAW/'expanded').mkdir(exist_ok=True)
    for c in manifest['clips']:
        for k in ('clip_path','still_path'):
            del c[k]
    manifest.pop('reference_photos',None)
    target=RAW/'fixture.json'
    target.write_text(json.dumps(manifest),encoding='utf8')
    for folder in [ROOT,ROOT/'expanded']:
        for file in folder.glob('*.json'):
            shutil.copyfile(file,RAW/file.relative_to(ROOT))
    if audit(RAW,target)!=read(ROOT/'audit.json'):
        raise ValueError('review audit')
    for file in [ROOT/'tests.log',ROOT/'postgres.log']:
        shutil.copyfile(file,RAW/file.name)
    for file in list(DOCS.glob('GATE_D*'))+[DOCS/'CCTV_SHOOT_SHEET.md',DOCS/'CCTV_RECORDING_PROTOCOL.md']:
        shutil.copyfile(file,OUT/file.name)
    for file in list(Path('tools').glob('gate_d_*.py'))+[Path('tests/test_gate_d.py'),Path('tools/gate_b_seal.py')]:
        (OUT/file.parent).mkdir(exist_ok=True)
        shutil.copyfile(file,OUT/file)
    shutil.copytree(ROOT/'recording-kit',OUT/'recording-kit',dirs_exist_ok=True)
    shutil.copyfile(Path('outputs/B4/recording-kit/notes.csv'),OUT/'recording-kit/notes.csv')
    media=OUT/'media'
    media.mkdir(exist_ok=True)
    cases=[]
    for i,caption in [(27,'Correct illustrated textbook'),(38,'Wrong book accepted at rank four'),
                      (8,'NASA text lost when the separate sticker box is excluded'),(41,'Power bank initially called a charger')]:
        imgs=[]
        for k in ('context','tight','mask'):
            name=f'{i}-{k}.png'
            shutil.copyfile(ROOT/'expanded'/name,media/name)
            imgs.append(f'<figure><img alt="{caption}, {k}" src="media/{name}"><figcaption>{k}</figcaption></figure>')
        cases.append(f'<h2>{caption}</h2><section>'+''.join(imgs)+'</section>')
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gate D | Object-level review</title><style>body{font:16px/1.5 system-ui;max-width:980px;margin:3% auto;padding:0 4%;color:#122c39}a{color:#00597e;margin-right:20px}
section{display:flex;gap:10px}figure{flex:1;margin:0;background:#f2f6f8;text-align:center;padding:8px}img{object-fit:contain;width:100%;height:180px}h2{font-size:20px;margin-top:32px}@media(max-width:550px){section{display:block}}</style>
<main><small>JARVISTRACE / GATE D / DEVELOPMENT ONLY</small><h1>Which object did the result actually select?</h1>
<p>On controlled drawings, both SigLIP sizes returned a fully supported first result for 7 of 19 positives. The remaining 12 were withheld. These are real model outputs on synthetic scenes. None is a physical camera validation.</p>
<a href="GATE_D_REPORT.md">Decision</a><a href="GATE_D_RESULTS.md">36 comparisons</a><a href="GATE_D_VERIFICATION.md">Audit</a><a href="GATE_D_INTAKE.md">Recording kit</a>
<p>Compare the surrounding scene with the detected rectangle and the remaining pixels after overlap suppression. Gray pixels were withheld from the verifier.</p>CASES</main></html>"""
    (OUT/'index.html').write_text(page.replace('CASES',''.join(cases)),encoding='utf8')


def package():
    dest=ROOT/'JarvisTrace-Gate-D-Review.zip'
    (OUT/'checkpoint.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],text=True))
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts)
    hashes=OUT/'SHA256SUMS.txt'
    hashes.write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(OUT).as_posix()+'\n' for f in files))
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files+[hashes]:
            z.write(f,f.relative_to(OUT).as_posix())
    with zipfile.ZipFile(dest) as z:
        if z.testzip():
            raise ValueError('CRC')
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            digest,name=line.split('  ',1)
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:
                raise ValueError(name)
        print(len(z.namelist()),dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=='__main__':
    package() if '--package' in sys.argv else build()
