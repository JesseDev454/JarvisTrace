import csv, subprocess
from datetime import datetime,timedelta
from tools.tapo_sequence_proposals import *
index=read(d/'index.json')
final=read(out/'guard.json')['closed']
checks=[]
for r in records:
    verify(r)
    k=r['k']
    meta=index[k]
    assert meta['video_id']==r['video'] and meta['camera_id']==r['camera']
    ts=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',r['path']]))['frames']
    for q,v in final[str(k)].items():
        if not v:continue
        a=v[0]
        t=float(ts[a['i']]['best_effort_timestamp_time'])
        assert abs(a['t']-t)<.001
        x,y,u,b=a['box']
        assert 0<=x<u<=2304 and 0<=y<b<=1296
        wat=datetime.fromisoformat(meta['capture_start_utc'])+timedelta(hours=1,seconds=t)
        checks.append([k,r['camera'],meta['filename'],q,t,wat.strftime('%H:%M:%S.%f')[:-3],a['i'],x,y,u,b])
assert not any(final[str(k)][q] for k in range(14,23) for q in ['red wheeled suitcase','acoustic guitar'])
print(len(checks),'hits',len({(row[0],row[4],*row[-4:]) for row in checks}),'distinct regions')
with (out/'verified.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['clip','camera','file','query','seconds','WAT','frame_zero_based','x1','y1','x2','y2'])
    w.writerows(checks)
