// Disposable two-path Stage 6 database only. No request bodies, cookies or images in metrics.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {writeFileSync}=require('node:fs');
const env=process.env, url=env.ECHO_TEST_URL, mode=env.ECHO_MODE;
assert(env.ECHO_DISPOSABLE==='yes' && env.ECHO_TEST_PASSWORD && /^http:\/\/127\.0\.0\.1:\d{4,5}$/.test(url));
assert(['legacy','echo'].includes(mode));
const count=Number(env.ECHO_SAMPLES||30);
const summary=rows=>{
  const percentile=(a,q)=>a.sort((x,y)=>x-y)[Math.ceil(a.length*q)-1];
  return Object.fromEntries(Object.keys(rows[0]).map(k=>[k,[.5,.95].map(q=>percentile(rows.map(r=>r[k]),q))]));
};
(async()=>{
 const b=await chromium.launch({executablePath:env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,args:['--enable-precise-memory-info']});
 try{
  const p=await b.newPage({viewport:{width:1440,height:900}});
  const login=await p.request.post(url+'/api/login',{headers:{Origin:url},data:{email:'review@example.test',password:env.ECHO_TEST_PASSWORD}});
  assert.equal(login.status(),200);
  const data=(await (await p.request.get(url+'/api/recordings')).json()).recordings;
  assert(data.every(r=>['LAB-A','LAB-B'].includes(r.camera_id)));
  const row=data.find(r=>r.camera_id==='LAB-A'&&r.duration_seconds>10);
  assert(row?.indexed);
  const samples=[];
  let requests=0;
  p.on('request',()=>requests++);
  await p.addInitScript(()=>{
    const observer=new MutationObserver(()=>{
      if(!window.usable && document.querySelector('select[aria-label=Camera] option[value="LAB-A"]'))window.usable=performance.now();
      if(!window.visible && document.querySelector('.result-select'))requestAnimationFrame(()=>{window.visible??=performance.now()});
    });
    observer.observe(document,{subtree:true,childList:true});
    document.addEventListener('loadstart',e=>{
      if(e.target.matches?.('video.recording-player')){
        window.opening=performance.now();
        e.target.requestVideoFrameCallback((t,meta)=>{window.frame=t;window.pts=meta.mediaTime});
      }
    },true);
  });
  for(let i=0;i<=count;i++){
    requests=0;
    if(!i)await p.goto(url+'/#/search');else await p.reload();
    await p.locator('select[aria-label=Camera]').selectOption(row.camera_id);
    await p.locator('select[aria-label=Recording]').selectOption(row.video_id);
    assert.equal(await p.locator('.echo').count(),mode==='echo'?1:0);
    const q=p.getByLabel('Describe what you are looking for');
    await q.fill('backpack');
    const pending=p.waitForResponse(r=>r.url()===url+'/api/search',{timeout:90000});
    await q.press('Enter');
    const response=await pending;assert.equal(response.status(),200);
    const first=(await response.json()).results[0];
    assert.equal(first.video_id,row.video_id);
    if(mode==='legacy')await p.locator('.result-select').first().click();
    await p.waitForFunction(()=>window.frame&&window.visible);
    const metrics=await p.evaluate(async key=>{
      const api=performance.getEntriesByName(location.origin+'/api/search').at(-1);
      const started=performance.now();
      const r=await fetch('/media/'+key+'/timeline-preview?at_ms=2000');
      if(!r.ok)throw Error('preview '+r.status);
      await r.arrayBuffer();
      return {usable:window.usable,api:api.responseEnd-api.startTime,render:window.visible-api.responseEnd,
        frame:window.frame-window.opening,preview:performance.now()-started,pts:window.pts,
        heap:performance.memory.usedJSHeapSize};
    },row.media_id);
    assert(Math.abs(metrics.pts-first.start_seconds)<=.5);
    samples.push({...metrics,requests});
    console.log(i,JSON.stringify(samples.at(-1)));
    writeFileSync(env.ECHO_METRICS,JSON.stringify({mode,cold:samples[0],warm:samples.slice(1),summary:i?summary(samples.slice(1)):null},null,2));
  }
  await p.goto(url+'/#/account');
  await p.getByRole('heading',{name:'Your account'}).waitFor();
  assert.equal(await p.locator('video').count(),0);
 }finally{await b.close()}
})().catch(e=>{console.error(e.message.split('\n')[0]);process.exitCode=1});
