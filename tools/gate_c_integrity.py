"""Fail closed on unpinned Gate C local assets."""
import hashlib, json
from pathlib import Path

ROOT=Path('outputs/GateC')
PINS={'raft.pth':'01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27',
      'roma_indoor.pth':'4d3dca889ae1ef245123dc62aab914475c7bbf41f2c8002606450fb6cf2d91e6',
      'dino.pth':'d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'}
REV={'fg':'430fbc8a912c86fd4de601381b6245a0edab22f0',
     'small_rec':'b8f84f0b80c529de40b4fbb3544b84fa7233a513',
     'medium_rec':'50c7eacafc52fa7bcf4194e8cd08e46f8558504b',
     'small_det':'28fe5895c24fd108c19eb3e8479f4ab385fbfc62',
     'medium_det':'61323801669c338b7891481ec7bac61ce31b576a'}


def check(file,digest):
    with file.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise ValueError(str(file))
    return file


def load(name):
    import torch
    return torch.load(check(ROOT/name,PINS[name]),map_location='cpu',weights_only=True)


if __name__=='__main__':
    for k,v in PINS.items():
        check(ROOT/k,v)
    for k,v in REV.items():
        receipt=json.loads((ROOT/(k+'.receipt.json')).read_bytes())
        meta=json.loads((ROOT/(k+'.json')).read_bytes())
        if receipt['revision']!=v or meta['sha']!=v:
            raise ValueError(k)
        for name,h in receipt['files'].items():
            f=check(ROOT/k/name,h)
            entry=next(x for x in meta['siblings'] if x['rfilename']==name)
            if entry.get('lfs') and h!=entry['lfs']['sha256']:
                raise ValueError(name)
    tree=json.loads((ROOT/'sugar-tree.json').read_bytes())
    if tree['sha']!='0047054b243992f0fad63d6f64f7544862daf846':
        raise ValueError('SugarCrepe revision')
    for row in json.loads((ROOT/'slice.json').read_bytes()):
        name=row['task']+'.json'
        raw=(ROOT/name).read_bytes()
        expected=next(x['sha'] for x in tree['tree'] if x['path']=='data/'+name)
        if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=expected:
            raise ValueError(name)
        source=json.loads(raw)[str(row['index'])]
        if any(row[k]!=v for k,v in source.items()):
            raise ValueError(row['filename'])
        check(ROOT/row['filename'],row['sha256'])
    print('Gate C pins and SugarCrepe example bindings passed')
