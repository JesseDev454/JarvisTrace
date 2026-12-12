"""Recheck the local tournament inputs against recovered pins, record provenance."""
from pathlib import Path
import hashlib
import importlib.metadata as md
import json
from tools.gate_c_integrity import PINS, REV, ROOT, check
from tools.gate_b_prompted import DEPENDENCIES, MODELS


def record():
    def read(name):
        return json.loads((ROOT/(name+'.json')).read_bytes())
    original=json.loads(Path('docs/rd/MODEL_REGISTRY.json').read_bytes())
    verified={}
    for item in original['models']:
        if item.get('offline_ready') and item.get('checkpoint_hashes'):
            path=Path(item['download_location'])
            for name,pin in item['checkpoint_hashes'].items():
                check(path/name if path.is_dir() else path,pin)
            verified[item['model_id']]=item['checkpoint_hashes']
    for name,pin in DEPENDENCIES.values():
        check(MODELS/name,pin)
        verified[name]=pin
    b=read('b-cache')
    if b['verified']!=8:
        raise ValueError('Missing Gate B checks')
    wheels={}
    for wheel in ROOT.glob('*.whl'):
        with wheel.open('rb') as f:
            wheels[wheel.name]=hashlib.file_digest(f,'sha256').hexdigest()
    for lock in ['tokenizers-lock','loguru','setctime']:
        for row in read(lock)['install']:
            wheels[row['metadata']['name']+'=='+row['metadata']['version']]=row['download_info']['archive_info']['hashes']['sha256']
    packages={x:md.version(x) for x in ['torch','torchvision','transformers','open_clip_torch',
              'opencv-python','onnxruntime','rapidocr-onnxruntime','ultralytics','scikit-learn','romatch','lightglue']}
    out=dict(baseline='7e0f638',packages=packages,isolated_wheels=wheels,previous_pins=verified,
             gate_b=b,additional={k:read(k+'.receipt') for k in REV},local_sha256=PINS,
             sugar_revision=read('sugar-tree')['sha'],sugar_sample=[{k:x[k] for k in ['task','index','sha256']} for x in read('slice')])
    Path('docs/rd/GATE_C_LOCK.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    record()
