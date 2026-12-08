// Authenticated production browser load for the Stage 8.4 lab.
import {createRequire} from 'node:module';
import {access,appendFile,readFile,writeFile,mkdir} from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
const require = createRequire(new URL('../frontend/package.json',import.meta.url));
const {chromium} = require('playwright');
const [run, accountFile] = process.argv.slice(2);
const cameras = (process.env.JARVISTRACE_BENCH_CAMERAS || 'stage84-a,stage84-b').split(',');
const user = JSON.parse(await readFile(accountFile,'utf8')).investigator;
const binary = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE;
const browser = await chromium.launch(binary ? {executablePath:binary} : {});
const context = await browser.newContext({baseURL:'http://127.0.0.1:18897',viewport:{width:1440,height:900}});
const wait = ms => new Promise(resolve=>setTimeout(resolve,ms));
const log = data => appendFile(path.join(run,'browser.jsonl'),JSON.stringify({at:new Date().toISOString(),...data})+'\n');
context.on('response', response => {
  if (new URL(response.url()).pathname !== '/api/search') return;
  void (async () => {
    const detail = response.status() === 503 ? (await response.json().catch(() => ({}))).detail : undefined;
    await log({kind:'browser_search', status:response.status(), request_id:response.headers()['x-jarvistrace-request-id'], detail});
  })().catch(() => {});
});
const stop = async () => {try{await access(path.join(run,'stop-browser'));return true}catch{return false}};
const frameDirectory = path.join(run,'walkthrough-frames');
await mkdir(frameDirectory,{recursive:true});
async function presented(page) {
  return page.evaluate(() => {
    const time=document.querySelector('.jt-tl-clock')?.getAttribute('data-presentation');
    return Number(time);
  });
}
try {
  const signed=await context.request.post('/api/login',{data:user});
  assert.equal(signed.status(),200);
  const live=await context.newPage();
  const page=await context.newPage();
  for(const current of [live,page]) current.setDefaultTimeout(8000);
  // Retain a short sequence of actual compositor frames for the walkthrough.
  const cdp=await context.newCDPSession(page);
  const captures=[];
  cdp.on('Page.screencastFrame',e=>{
    if(captures.length<360) captures.push({data:e.data,time:e.metadata.timestamp});
    void cdp.send('Page.screencastFrameAck',{sessionId:e.sessionId}).catch(()=>{});
  });
  const targets={};
  for(let bounded=0;bounded<20;bounded++){
    const recordings=(await (await context.request.get('/api/recordings')).json()).recordings;
    for(const camera of cameras){
      const item=recordings.find(r=>r.camera_id===camera && r.status==='ready' && r.media_id);
      if(item) targets[camera]=item;
    }
    if(Object.keys(targets).length===cameras.length)break;
    await wait(1500);
  }
  assert.equal(Object.keys(targets).length,cameras.length);
  await cdp.send('Page.startScreencast',{format:'jpeg',quality:80,maxWidth:1440,maxHeight:900,everyNthFrame:2});
  let readyVideo;
  for(let iteration=0;!await stop();iteration++){
    const camera=cameras[iteration%cameras.length];
    const target=targets[camera];
    const route='/#/camera/'+camera+'?recording='+target.video_id;
    try {
      if(iteration%4<2){
        await live.goto('/#/camera/'+camera+'?view=live',{waitUntil:'domcontentloaded'});
        await live.waitForFunction(()=>{
          const video=[...document.querySelectorAll('video')].find(v=>v.readyState>=2);
          return video&&video.currentTime>0;
        },undefined,{timeout:20000});
        await log({kind:'live',camera,iteration,success:true});
        if(iteration<2) await live.screenshot({path:path.join(run,'live-'+camera+'.png')});
      }
      await page.goto(route,{waitUntil:'domcontentloaded'});
      const plot=page.getByRole('slider',{name:'Browse camera timeline'});
      await plot.waitFor();
      await page.waitForFunction(()=>document.querySelector('video')?.readyState>=2);
      await plot.focus();
      await plot.press('Escape');
      await plot.press('Home');
      await wait(30);
      if(iteration%2===0){
        await plot.scrollIntoViewIfNeeded();
        const box=await plot.boundingBox();
        for(const ratio of [.25,.63,.32,.65,.22]){
          await page.mouse.move(box.x+box.width*ratio,box.y+10);
          await wait(30);
        }
        await page.mouse.move(0,0);
        await plot.focus();
        await plot.press('Home');
      }
      const started=performance.now();
      await plot.press('Shift+ArrowRight');
      const image=page.getByAltText('Verified frame from the indicated recording');
      await image.waitFor();
      await image.evaluate(el=>el.decode());
      await log({kind:'visible_preview',camera,iteration,ms:performance.now()-started,success:true});
      const start=Number(await plot.getAttribute('data-start'));
      const requested=start+1000*Number(await plot.getAttribute('aria-valuenow'));
      const seekStarted=performance.now();
      await plot.press('Enter');
      await page.waitForFunction(at=>{
        const t=Number(document.querySelector('.jt-tl-clock')?.getAttribute('data-presentation'));
        return t!==0 && Math.abs(t-at)<=500;
      },requested,{timeout:6500});
      await log({kind:'historical_seek',camera,iteration,ms:performance.now()-seekStarted,
                 error_ms:Math.abs(await presented(page)-requested),success:true});
      if(iteration%4===0){
        await page.getByRole('button',{name:'Analyze footage',exact:true}).click();
        await page.getByText('Jump to a recorded observation',{exact:true}).click();
        const button=page.locator('.jt-observation-jumps').getByRole('button').first();
        await button.click();
        await page.getByRole('button',{name:'View selected appearances'}).click();
        const crop=page.getByAltText(/Representative crop at/);
        await crop.waitFor();
        await crop.evaluate(el=>el.decode());
        await log({kind:'optical_appearance',camera,iteration,success:true});
        if(!readyVideo){
          readyVideo=true;
          await page.screenshot({path:path.join(run,'production-investigation.png')});
          await wait(1000);
          await cdp.send('Page.stopScreencast');
          const concat=['ffconcat version 1.0'];
          for(const [i,f] of captures.entries()){
            await writeFile(path.join(frameDirectory,'f'+i+'.jpg'),Buffer.from(f.data,'base64'));
            const duration=i+1<captures.length&&f.time ? captures[i+1].time-f.time : .1;
            concat.push("file 'f"+i+".jpg'",'duration '+Math.max(.0417,Math.min(duration,1)).toFixed(4));
          }
          if(captures.length)concat.push("file 'f"+(captures.length-1)+".jpg'");
          await writeFile(path.join(frameDirectory,'sequence.txt'),concat.join('\n')+'\n');
        }
      }
    }catch(error){
      await log({kind:'browser_cycle_failure',camera,iteration,error:String(error.message).split('\n')[0]});
    }
    for(let seconds=0;seconds<20&&!await stop();seconds++)await wait(1000);
  }
}finally{
  await Promise.race([browser.close(),wait(4000)]);
}
process.exit(0);
