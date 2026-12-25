import {expect,test,type Page} from '@playwright/test';
import {readFileSync,readdirSync} from 'node:fs';
import {join} from 'node:path';
import {randomUUID} from 'node:crypto';

const echo=process.env.ECHO_MODE==='echo';
const dist=process.env.ECHO_DIST || 'dist';
const password=process.env.ECHO_TEST_PASSWORD!;
const button=(p:Page,name:string)=>p.getByRole('button',{name,exact:true});
async function login(page:Page,account:string){
  page.setDefaultTimeout(20000);
  await page.goto('/#/search');
  await page.getByLabel('Email address').fill(account+'@example.test');
  await page.getByLabel('Password',{exact:true}).fill(password);
  await button(page,'Sign in').click();
  await expect(page.getByLabel('Describe what you are looking for')).toBeVisible({timeout:20000});
  await expect(page.locator('.echo')).toHaveCount(echo?1:0);
}
type RecordingRow={camera_id:string;video_id:string;playback_url:string;indexed:boolean;capture_start:string;duration_seconds:number};
test('real build, two recorded paths, playback and permission boundaries',async({page,browser,request})=>{
  const imageErrors:number[]=[];
  page.on('response',res=>{
    if(new URL(res.url()).pathname.startsWith('/evidence/') && !res.ok())imageErrors.push(res.status());
  });
  const root=await request.get('/');
  expect((await root.text()).replace(/\r\n?/g,'\n')).toEqual(readFileSync(join(dist,'index.html'),'utf8').replace(/\r\n?/g,'\n'));
  for(const name of readdirSync(join(dist,'assets'))){
    const res=await request.get('/assets/'+name);
    expect(res.status()).toBe(200);
    expect((await res.body()).equals(readFileSync(join(dist,'assets',name)))).toBe(true);
  }
  await login(page,'review');
  const rows:RecordingRow[]=(await (await page.request.get('/api/recordings')).json()).recordings;
  const a=rows.filter(r=>r.camera_id==='LAB-A').sort((x,y)=>x.capture_start.localeCompare(y.capture_start));
  expect(a.length).toBeGreaterThanOrEqual(2);
  expect(Date.parse(a[1].capture_start)-Date.parse(a[0].capture_start)).toBeGreaterThan(a[0].duration_seconds*1000+1000);
  const b=rows.find(r=>r.camera_id==='LAB-B' && r.duration_seconds>8)!;
  const name='Investigation '+randomUUID().slice(0,8);
  for(const row of [a[0],b]){
    expect(row.indexed).toBe(true);
    await page.locator('select[aria-label=Camera]').selectOption(row.camera_id);
    await page.locator('select[aria-label=Recording]').selectOption(row.video_id);
    const q=page.getByLabel('Describe what you are looking for');
    await q.fill('backpack');
    const response=page.waitForResponse(r=>r.url().endsWith('/api/search'),{timeout:90000});
    // A CPU detector can outlive an abandoned window. When explicitly
    // exercising overlays, inspect the response before leaving the footage.
    const overlay=echo && process.env.ECHO_EXPECT_OBJECT_PREVIEW==='1'
      ? page.waitForResponse(r=>new URL(r.url()).pathname.startsWith('/api/object-preview/'),{timeout:90000})
      : undefined;
    await q.press('Enter');
    const result=await response;
    expect(result.status()).toBe(200);
    const {results}=await result.json();
    expect(results.length).toBeGreaterThan(0);
    expect(results.every((r:RecordingRow)=>r.video_id===row.video_id)).toBe(true);
    console.log('ranking',row.camera_id,JSON.stringify(results.map((r:{start_seconds:number})=>r.start_seconds)));
    const first=page.locator('.result-select').first();
    const thumbnail=first.locator('img');
    await expect.poll(()=>thumbnail.evaluate((im:HTMLImageElement)=>im.naturalWidth)).toBeGreaterThan(0);
    if(!echo)await first.click();
    const video=page.locator('video').first();
    await expect.poll(()=>video.evaluate((v:HTMLVideoElement,range:number[])=>v.readyState>=2 && v.videoWidth>0 && v.currentTime>=range[0]-.1 && v.currentTime<=range[1]+.1,[results[0].start_seconds,results[0].end_seconds]),{timeout:20000}).toBe(true);
    if(overlay){
      const preview=await overlay;
      expect(preview.status()).toBe(200);
      expect((await preview.json()).video_id).toBe(row.video_id);
    }
    if(echo && row===b){
      await button(page,'Save clip').click();
      const dialog=page.getByRole('dialog');
      const destination=dialog.getByRole('combobox');
      await destination.selectOption('');
      await dialog.getByLabel('Collection name').fill(name);
      await dialog.getByLabel('Clip note').fill(name+' note');
      await button(page,'Save to collection').click();
      await expect(dialog).toHaveCount(0);
      await page.getByRole('link',{name:'Collections',exact:true}).click();
      await page.reload();
      const folder=page.getByRole('button',{name:new RegExp(name)}).first();
      await expect(folder).toBeVisible({timeout:15000});
      if(!await page.getByRole('heading',{name,exact:true}).count())await folder.click();
      await expect(page.getByText(name+' note',{exact:true})).toBeVisible({timeout:15000});
      await button(page,'Play clip').click();
      await expect.poll(()=>page.locator('video').evaluate((v:HTMLVideoElement)=>v.videoWidth? v.currentTime:-1),{timeout:20000}).toBeCloseTo(results[0].start_seconds,1);
      await button(page,'Close preview').click();
      await expect(button(page,'Play clip')).toBeFocused();
      await page.getByRole('link',{name:'Archive',exact:true}).click();
      await expect(page.locator('.echo-clips button').first()).toBeVisible();
    }
  }
  expect(imageErrors).toEqual([]);
  const limited=await browser.newPage();
  try{
    await login(limited,'limited');
    expect((await limited.request.get(b.playback_url,{headers:{Range:'bytes=0-31'}})).status()).toBe(403);
    expect((await limited.request.get('/api/users')).status()).toBe(403);
    expect((await (await limited.request.get('/api/recordings')).json()).recordings.every((r:RecordingRow)=>r.camera_id==='LAB-A')).toBe(true);
    await limited.context().clearCookies();
    await limited.getByLabel('Describe what you are looking for').fill('backpack');
    await limited.getByLabel('Describe what you are looking for').press('Enter');
    await expect(limited.getByText(/session has expired/i)).toBeVisible();
  }finally{await limited.close();}
  const admin=await browser.newPage();
  try{await login(admin,'admin');await admin.goto('/#/users');await expect(admin.getByRole('table')).toContainText('Review operator');}
  finally{await admin.close();}
});
