"""Assemble only the allowlisted evidence. Do not export caches, databases or videos."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import zipfile
from tools.gate_c_audit import audit, PROFILES
from tools.gate_c_integrity import ROOT


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    out=ROOT/'review'
    raw=out/'raw'
    raw.mkdir(exist_ok=True)
    docs=Path('docs/rd')
    archive=ROOT/'JarvisTrace-Gate-C-Review.zip'
    if archive.exists():
        raise FileExistsError(archive)
    selected=list(docs.glob('GATE_C_*'))+[docs/x for x in ['CCTV_RECORDING_PROTOCOL.md','CCTV_SHOOT_SHEET.md','GATE_B_B9.md']]
    selected.extend([Path('outputs/B4/JarvisTrace-Recording-Kit.zip'),out/'index.html',out/'evidence.png',out/'queries.json'])
    selected.extend(x for x in (out/'media').iterdir() if x.suffix in ('.jpg','.png'))
    sources=list(Path('tools').glob('gate_c_*.py'))+[Path('tests/test_gate_c.py')]
    logs=['checks.log','checks-vector.log','checks-final.log','fg-cpu.log','checks-pg.log','fg.pipeline.log',
          'fg.resume.log','qwen.recheck.log','qwen.retry.log','yolo11s+sahi_512.detect.log',
          'grounding-dino-tiny+sahi_640.detect.log','browser.log']
    traces=['cpu','context','masks','florence','flow-cuda','flow-cpu','strict','b-cache','reranker.verified','instruct.verified']
    traces+=['ocr-'+n for n in ('v4','small','medium','qwen')]
    traces+=[p+'.'+suffix for p in PROFILES for suffix in ['controls','pipeline','recheck','real','scores','sugar']]
    files=[ROOT/(name+'.json') for name in traces]+list(ROOT.glob('*.detect.json'))+list(ROOT.glob('*.match.json'))+list((ROOT/'future').glob('*.json'))
    for f in files:
        shutil.copyfile(f,raw/f.name)
    if audit(raw)!=(docs/'GATE_C_RESULTS.md').read_text(encoding='utf8'):
        raise ValueError('audit mismatch')
    for name in logs:
        content=(ROOT/name).read_text(encoding='utf-8-sig',errors='replace')
        if any(s in content.lower() for s in ('postgresql://','password=', 'bearer ', 'hf_token=')):
            raise ValueError(name)
        (raw/name).write_text(content.replace(str(Path.home()),'%USERPROFILE%'),encoding='utf8')
    paths=[]
    for f in [*selected,*sources,*[raw/f.name for f in files],*[raw/n for n in logs]]:
        dest=out/f.relative_to(out) if out in f.parents else (out/f if f in sources else out/f.name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if f!=dest:
            shutil.copyfile(f,dest)
        paths.append(dest)
    checkpoint=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for f in [*sources,*docs.glob('GATE_C_*')]:
        if subprocess.check_output(['git','show',f'HEAD:{f.as_posix()}']).replace(b'\r\n',b'\n')!=f.read_bytes().replace(b'\r\n',b'\n'):
            raise ValueError('uncommitted '+str(f))
    (out/'checkpoint.txt').write_text(checkpoint+'\n',encoding='utf8')
    paths.append(out/'checkpoint.txt')
    hashes=out/'SHA256SUMS.txt'
    hashes.write_text(''.join(f'{digest(p)}  {p.relative_to(out).as_posix()}\n' for p in sorted(paths)),encoding='utf8')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in [*paths,hashes]:
            z.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() or len(z.namelist())!=len(set(z.namelist())):
            raise ValueError('zip checks failed')
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            pin,name=line.split('  ',1)
            if hashlib.sha256(z.read(name)).hexdigest()!=pin:
                raise ValueError(name)
        print(len(z.namelist()),archive.stat().st_size,digest(archive))


if __name__=='__main__':
    build()
