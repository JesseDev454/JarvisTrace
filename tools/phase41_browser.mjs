import { chromium } from '@playwright/test';
import { writeFileSync } from 'node:fs';
const base=process.env.PHASE41_BASE;
const browser=await chromium.launch({executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE||
    'C:/Program Files/Google/Chrome/Application/chrome.exe'});
try {
    const context=await browser.newContext();
    await context.addCookies([{name:'jarvistrace_session',value:process.env.PHASE41_COOKIE,url:base}]);
    const page=await context.newPage();
    await page.goto(base+'/');
    writeFileSync(process.env.PHASE41_MARKER,'ready');
    const start=Date.now();
    const search=await context.request.post(base+'/api/search',{data:{
        query:'A person carrying a dark backpack.',camera_id:'G507',semantic_sources:['frame','object','context','track']
    }});
    if (!search.ok()||!(await search.json()).results.length) throw Error('Search failed');
    const searchMs=Date.now()-start;
    const result=await page.evaluate(async ({url,target})=>{
        const started=performance.now();
        const video=document.createElement('video');
        video.muted=true;
        video.style.cssText='position:fixed;top:0;left:0;width:480px;z-index:1000';
        document.body.append(video);
        await new Promise((resolve,reject)=>{
            const timer=setTimeout(()=>reject(Error('Metadata timeout')),12000);
            video.onloadedmetadata=()=>{clearTimeout(timer);resolve();};
            video.onerror=()=>reject(Error(video.error?.message));
            video.src=url;
        });
        return await new Promise((resolve,reject)=>{
            const timer=setTimeout(()=>reject(Error('Frame timeout')),15000);
            const onFrame=(now,metadata)=>{
                if(Math.abs(metadata.mediaTime-target)<=.5){
                    clearTimeout(timer);
                    resolve({target,presented:metadata.mediaTime,seekMs:now-started});
                } else video.requestVideoFrameCallback(onFrame);
            };
            video.requestVideoFrameCallback(onFrame);
            video.currentTime=target;
        });
    },{url:process.env.PHASE41_PLAYBACK,target:Number(process.env.PHASE41_TARGET)});
    console.log(JSON.stringify({searchMs,...result}));
} finally {await browser.close();}
