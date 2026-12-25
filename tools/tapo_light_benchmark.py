"""Run from the R&D root with the local development manifest as the first argument."""
import json, sys, time, gc
from pathlib import Path
import torch
from tools.tapo_light_agreement import index, Verifier
from src.fine_grained.d2_models import OfflineOmDetTurboAdapter, OfflineGroundingDINOAdapter, OfflineQwenVerifierAdapter

def run(manifest, out):
    out.mkdir(exist_ok=False, parents=True)
    data=json.loads(manifest.read_text())
    def write():
        (out/'timings.json').write_text(json.dumps(report,indent=2))
    report=dict(index=[],runs=[],load={},models=[],gpu=torch.cuda.get_device_name())
    clips={}
    allowed=set()
    def load(cls):
        m=cls()
        start=time.perf_counter()
        m.load()
        torch.cuda.synchronize()
        report['load'][m.model_id]=time.perf_counter()-start
        report['models'].append(m.model_id)
        return m
    torch.cuda.reset_peak_memory_stats()
    first=load(OfflineOmDetTurboAdapter)
    second=load(OfflineGroundingDINOAdapter)
    write()
    for i,r in enumerate(data['clips']):
        allowed.add((r['camera'],r['video']))
        for dense in ([False,True] if i%2==0 else [True,False]):
            start=time.perf_counter()
            clip=index(r['path'],r['camera'],r['video'],r['sha'],data['prompts'],first,second,dense=dense)
            torch.cuda.synchronize()
            row=dict(k=r['k'],dense=dense,seconds=time.perf_counter()-start,**clip.stats)
            print(row,flush=True)
            report['index'].append(row)
            clips[r['k'],dense]=clip
            write()
    report['index_mib']=torch.cuda.max_memory_allocated()/2**20
    first.unload()
    second.unload()
    del first,second
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m=load(OfflineQwenVerifierAdapter)
    v=Verifier(m)
    for repeat in range(3):
        for i,r in enumerate(data['clips']):
            k=r['k']
            for j,(q,cat) in enumerate(data['queries']):
                modes=['fast','dense'] if repeat==0 else ['warm','repeat']
                if (i+j+repeat)%2:modes.reverse()
                for mode in modes:
                    dense=mode=='dense'
                    a=v.check(clips[k,dense],cat,q,allowed=allowed,dense=dense,reuse=mode in ('fast','repeat'))
                    report['runs'].append(dict(k=k,j=j,q=q,mode=mode,rep=repeat,**a))
        print('pass',repeat,flush=True)
        write()
    report['query_mib']=torch.cuda.max_memory_allocated()/2**20
    write()
    m.unload()

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
