import { test, expect } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import { readFileSync } from 'node:fs';

if (process.env.VITE_ECHO_V2 === '1') {
  test('saved moments survive reload, edits and moves, then disappear on revocation', async ({page})=>{
    const media = Buffer.from(readFileSync('tests/fixtures/tiny.mp4.b64','utf8'),'base64');
    const folders = new Map<string,string>();
    const saved = new Map<string,any>();
    let revoked=false, interrupt=true;
    const camera = {camera_id:'a',name:'West',connection_status:'offline'};
    const recording = {camera_id:'a',video_id:'v',media_id:'m',duration_seconds:1,playback_status:'available',playback_url:'/media/m'};
    await page.route('**/api/session',r=>r.fulfill({json:{user:{id:'u',display_name:'Operator',role:'investigator'}}}));
    await page.route('**/api/cameras',r=>r.fulfill({json:{cameras:[camera]}}));
    await page.route('**/api/recordings',r=>r.fulfill({json:{recordings:[recording]}}));
    await page.route('**/media/m',r=>r.fulfill({contentType:'video/mp4',headers:{'accept-ranges':'bytes'},body:media}));
    await page.route('**/media/m/*',r=>r.fulfill({status:404}));
    await page.route('**/api/collections**',async r=>{
      const [, , ,id,clips,clip]=new URL(r.request().url()).pathname.split('/');
      const method=r.request().method();
      const body=r.request().postDataJSON();
      const rows=(key:string)=>revoked?[]:[...saved.values()].filter(c=>c.collection_id===key);
      if(method==='GET')return r.fulfill({json:id?{id,name:folders.get(id),clips:rows(id)}:
        [...folders].map(([id,name])=>({id,name,count:rows(id).length}))});
      if(!clips){
        const key=id||body.request_id;
        if(method==='DELETE')folders.delete(key); else folders.set(key,body.name);
        return r.fulfill({json:{id:key}});
      }
      if(method==='POST'){
        saved.set(body.request_id,{...body,id:body.request_id,collection_id:id,available:true,camera_name:'West',video_id:'v',camera_id:'a'});
        if(interrupt){interrupt=false;return r.abort();}
      }else if(method==='PATCH')Object.assign(saved.get(clip),body);
      else saved.delete(clip);
      return r.fulfill({json:{id:clip||body?.request_id}});
    });
    const click=(name:string)=>page.getByRole('button',{name,exact:true}).click({timeout:6000});
    await page.goto('/#/camera/a');
    await click('Save clip');
    await page.getByLabel('Collection name').fill('First');
    await page.getByLabel('Start (seconds)').fill('0.2');
    await page.getByLabel('End (seconds)').fill('0.8');
    await page.getByLabel('Clip note').fill('Blue bottle');
    await click('Save to collection');
    await expect(page.getByRole('dialog').getByRole('alert')).toBeVisible();
    await click('Save to collection');
    await expect(page.getByRole('dialog')).toHaveCount(0);
    expect(saved.size).toBe(1);
    await page.getByRole('link',{name:'Collections',exact:true}).click();
    await page.reload();
    await expect(page.getByText('Blue bottle',{exact:true})).toBeVisible();
    await click('Rename collection');
    await page.getByLabel('Collection name').fill('Renamed');
    await click('Save changes');
    await click('New collection');
    await page.getByLabel('Collection name').fill('Second');
    await click('Create collection');
    await page.getByRole('button',{name:/Renamed/}).click();
    await click('Edit clip');
    await page.getByLabel('Clip note').fill('Updated note');
    await page.getByRole('combobox',{name:'Collection',exact:true}).selectOption({label:'Second'});
    await click('Save changes');
    await expect(page.getByText('Updated note',{exact:true})).toBeVisible();
    // Firefox can clamp a seek to the first fragmented MP4 segment.
    await page.evaluate(()=>{
      const descriptor=Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype,'currentTime')!;
      let first=true;
      Object.defineProperty(HTMLMediaElement.prototype,'currentTime',{
        ...descriptor,set(value:number){descriptor.set!.call(this,first ? .01 : value);first=false;}
      });
    });
    await click('Play clip');
    await expect.poll(()=>page.locator('video').evaluate((v:HTMLVideoElement)=>v.currentTime)).toBeCloseTo(.2,1);
    await click('Close preview');
    await expect(page.getByRole('button',{name:'Play clip',exact:true})).toBeFocused();
    for(const width of [1920,1440,1280,1051,1050,768,390,320]){
      await page.setViewportSize({width,height:850});
      expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    }
    if(test.info().project.name==='chromium'){
      const report=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa']).analyze();
      expect(report.violations).toEqual([]);
    }
    revoked=true;
    await expect(page.getByText('Updated note',{exact:true})).toHaveCount(0,{timeout:14000});
    await expect(page.getByRole('button',{name:'Play clip'})).toHaveCount(0);
  });
}
