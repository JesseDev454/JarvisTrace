import pathlib,subprocess as sp,time,sys,json
root=pathlib.Path.cwd()
if len(sys.argv)!=2:
    raise SystemExit('Usage: python tools/phase31_isolated_run.py NEW_OUTPUT_DIRECTORY')
out=pathlib.Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=False)
exe=pathlib.Path.home()/'Downloads/mediamtx_v1.21.3_windows_amd64/mediamtx.exe'
fixture=root/'outputs/phase2-rollout/authorized-test01-1080p.mp4'
assert fixture.is_file()
cfg=out/'relay.yml'
cfg.write_text(f"""rtspAddress: 127.0.0.1:18554
rtspTransports: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
moq: no
pathDefaults:
  record: yes
  recordPath: {out.as_posix()}/segments/%path/%s-%f
  recordSegmentDuration: 60s
paths:
  all_others: {{}}
""")
children=[]
child_logs=[]
with (out/'relay.log').open('w') as log:
    relay=sp.Popen([exe,cfg],stdout=log,stderr=sp.STDOUT)
    try:
        time.sleep(1.5)
        if relay.poll() is not None:raise RuntimeError('Isolated relay failed to start')
        for path in ['portable-a','portable-b']:
            child_logs.append((out/(path+'.log')).open('w'))
            children.append(sp.Popen(['ffmpeg','-nostdin','-v','error','-re','-stream_loop','-1','-i',str(fixture),'-t','125','-an','-c:v','copy','-f','rtsp','-rtsp_transport','tcp',f'rtsp://127.0.0.1:18554/{path}'],stderr=child_logs[-1]))
        time.sleep(65)
        for path in ['portable-a','portable-b']:
            first=sorted((out/'segments'/path).glob('*.mp4'))[0]
            sp.run([sys.executable,'-m','src.phase3_tracking',str(first),str(out/f'tracks-{path}'),'--camera',path,'--recording',first.stem,'--seconds','60','--device','0'],timeout=50,check=True)
            print('Other publishers still active:',[p.poll() is None for p in children],flush=True)
        for child in children:
            assert child.wait(timeout=140)==0
        time.sleep(1)
    finally:
        for child in children:
            if child.poll() is None:child.terminate();child.wait(timeout=5)
        relay.terminate();relay.wait(timeout=5)
        for f in child_logs:f.close()
summary={}
for path in ['portable-a','portable-b']:
    files=sorted((out/'segments'/path).glob('*.mp4'))
    summary[path]=[float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(f)],text=True)) for f in files]
print(summary)
(out/'isolated-results.json').write_text(json.dumps(summary,indent=2))
