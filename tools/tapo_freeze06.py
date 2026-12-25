"""Local private Tapo 06 snapshot. Run from the isolated R&D root."""
from pathlib import Path
import sys, platform,json,hashlib,subprocess,zipfile,importlib.metadata as md
from unittest.mock import patch
from collections import Counter
from tools import tapo_recovery04 as a,tapo_gate05 as b,tapo_bottle06 as c,tapo_fabric06 as d
from src.fine_grained import d2_models as models
base=Path('outputs/tapo_freeze06')
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replay():
    # Recompute the exact selected outputs, comparing writes rather than replacing files.
    for mod,saver,target in [(a,a,a.work/'decisions.json'),(b,b,b.lab/'choices.json'),(c,d,d.folder/'routes.json')]:
        with patch.object(saver,'save') as writer:
            mod.run()
            writer.assert_called_once()
            p,value=writer.call_args.args
            assert p==target and json.loads(json.dumps(value,allow_nan=False))==a.read(target),p
    import csv
    decisions={(k,q):(fr,r['both']) for k,q,fr,r in value}
    assert len(decisions)==2720
    counts=Counter()
    for r in csv.DictReader((d.folder/'paired.csv').open()):
        fr,route=decisions[int(r['clip']),r['query']]
        assert route==r['new_route']
        if fr:assert fr==[int(r['frame']),float(r['seconds']),*[int(r[x]) for x in ['left','top','right','bottom']]]
        counts[r['prior_grade'] if route=='primary' else route]+=1
    assert counts==Counter(supported=138,uncertain=3,empty=2464,review=43)
    events=[(16,'water bottle'),(16,'laptop'),(17,'water bottle'),(17,'laptop'),(18,'backpack'),(19,'chair'),(21,'backpack')]
    for k,q in events:
        x=a.read(a.out/'guard.json')['closed'][str(k)][q][0]
        assert decisions[k,q]==([x['i'],x['t'],*x['box']],'primary')
    print('Replay OK',counts,'7/7')
    return counts
def snapshot():
    assert __debug__
    counts=replay()
    checkpoints={}
    for n in ['OMDET','GDINO','QWEN_VL']:
        repo=getattr(models,n+'_REPO');rev=getattr(models,n+'_REV')
        folder=models.resolve_hf_snapshot(repo,rev)
        files={f.relative_to(folder).as_posix():digest(f) for f in folder.rglob('*') if f.is_file()}
        assert any(f.endswith('.safetensors') for f in files)
        checkpoints[repo]=dict(revision=rev,files=files)
        print(repo,rev,len(files),flush=True)
    checkpoints['yolo11m.pt']=digest(b.weights)
    files=[*Path('tools').glob('tapo_*.py'),*Path('tests').glob('test_tapo*.py'),Path('src/fine_grained/d2_models.py'),Path('src/eval_lab/adapters/embeddings.py'),Path('docs/rd/TAPO_FRESH_CHALLENGE_01.md')]
    for i in range(1,7):
        files.extend(p for p in Path(f'outputs/tapo_sequence0{i}').rglob('*') if p.suffix in ('.json','.csv','.md','.txt'))
    manifest=dict(name='Tapo-06-Frozen-01',base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=platform.python_version(),packages={n:md.version(n) for n in ('torch','torchvision','transformers','numpy','ultralytics','accelerate','pillow')},opencv=a.cv2.__version__,models=checkpoints,queries=a.manifest['queries'],prompts=a.manifest['prompts'],arms=['combined','combined','both'],replayed=dict(counts,events=7),files={p.as_posix():digest(p) for p in sorted(files)})
    base.mkdir(exist_ok=True)
    z=base/'Tapo-06-Frozen-01.zip'
    with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as f:
        f.writestr('manifest.json',json.dumps(manifest,indent=2))
        for p in files:f.write(p,p.as_posix())
    with zipfile.ZipFile(z) as f:
        assert json.loads(f.read('manifest.json'))==manifest
        assert all(hashlib.sha256(f.read(p)).hexdigest()==h for p,h in manifest['files'].items())
    (base/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (base/'SHA256.txt').write_text(digest(z)+'  '+z.name+'\n')
    print('verified',len(files),digest(z))
if __name__=='__main__':snapshot()
