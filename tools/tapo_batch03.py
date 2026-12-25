from tools import tapo_sequence_proposals as p
from tools.tapo_sequence_proposals import *
import subprocess
root=Path('outputs/tapo_sequence03')
root.mkdir(exist_ok=True)
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,obj):
    tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)
def setup():
    original={r['video']:r for r in records}
    docs=[read(Path(f'outputs/tapo_inventory03_{n}.json')) for n in (1,2)]
    rows=[a for pair in zip(*docs,strict=True) for a in pair]
    assert len(rows)==len(set(r['video_id'] for r in rows))==340 and set(original)<=set(r['video_id'] for r in rows)
    freeze={str(f):digest(f) for f in [*Path('tools').glob('tapo_sequence_*.py'),Path('tools/tapo_light_agreement.py'),d/'manifest.json',out/'guard.json',out/'verified.csv']}
    save(root/'freeze.json',freeze)
    batch=[];times={}
    for k,r in enumerate(rows,1000):
        src=r['local_video_path']
        sha=digest(src)
        if r['video_id'] in original:
            assert sha==original[r['video_id']]['sha']
            continue
        assert r['status']=='ready'
        vals=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','packet=pts_time','-of','csv=p=0',src])
        ts=sorted(map(float,vals.splitlines()))
        assert ts[0]==0 and len(ts)>1 and np.max(np.abs(np.arange(len(ts))*ts[1]-ts))<.001,(k,ts[:4],ts[-1])
        times[str(k)]=ts
        batch.append(dict(k=k,video=r['video_id'],camera=r['camera_id'],path=src,sha=sha,start=r['capture_start_utc'],filename=r['filename']))
        if len(batch)%50==0:print(len(batch),flush=True)
    save(root/'times.json',times)
    save(root/'batch.json',batch)
def run(stage):
    assert all(digest(f)==h for f,h in read(root/'freeze.json').items())
    p.out=root
    p.records=read(root/'batch.json')
    p.pts.update(read(root/'times.json'))
    p.write=save
    if stage=='p':
        # The inner runner also verifies the baseline input files.
        p.out=root/'scores';p.out.mkdir(exist_ok=True)
        p.proposals()
        return
    p.out=root/'scores'
    if stage=='d':
        from tools.tapo_sequence_regions import corroborate
        corroborate()
    if stage in ('v','closed'):
        from unittest.mock import patch
        from transformers import AutoModelForImageTextToText as Loader
        if stage=='v':from tools.tapo_sequence_verify import infer
        else:from tools.tapo_sequence_closed import infer
        load=Loader.from_pretrained
        with patch.object(Loader,'from_pretrained',lambda *a,**kw:load(*a,**kw,device_map={'':'cuda:0'})):infer()
if __name__=='__main__':
    if sys.argv[1]=='setup':setup()
    else:run(sys.argv[1])
