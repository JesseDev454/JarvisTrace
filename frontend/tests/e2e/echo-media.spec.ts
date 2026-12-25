import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

if (process.env.VITE_ECHO_V2 === '1') {
  const footage = Buffer.from(readFileSync(fileURLToPath(new URL('../fixtures/tiny.mp4.b64', import.meta.url)), 'utf8'), 'base64');
  const cameras = [
    {camera_id:'a',name:'West',location:'Office',connection_status:'offline'},
    {camera_id:'b',name:'East',location:'Lobby',connection_status:'online',live_url:'/lost.m3u8'}
  ];
  test.beforeEach(async ({page}) => {
    await page.route('**/api/session', r=>r.fulfill({json:{user:{id:'operator',role:'investigator',display_name:'Operator'}}}));
    await page.route('**/api/cameras', r=>r.fulfill({json:{cameras}}));
    await page.route('**/api/recordings',r=>r.fulfill({json:{recordings:Array.from({length:8},(_,i)=>({
      video_id:'r'+i,media_id:'m'+i,camera_id:i%2?'b':'a',duration_seconds:1,playback_status:'available',
      indexed:true,playback_url:'/media/m'+i,filename:'clip'+i+'.mp4'
    }))}}));
    await page.route('**/media/*/poster',r=>r.fulfill({status:403}));
    await page.route(/\/media\/m\d+$/,r=>r.fulfill({contentType:'video/mp4',body:footage}));
    await page.route('**/lost.m3u8',r=>r.fulfill({status:403}));
  });
  test('offline camera keeps recordings, switching and resizing preserve the correct player',async ({page})=>{
    await page.goto('/#/cameras');
    await page.getByRole('button',{name:'Inspect West'}).click({timeout:4000});
    await expect(page.getByRole('complementary',{name:'Camera details'})).toContainText('Offline');
    await page.getByRole('link',{name:'Open West camera'}).click();
    const video=page.locator('video');
    await expect(video).toHaveAttribute('src','/media/m0');
    await video.evaluate(el=>el.dataset.original='yes');
    await page.getByLabel('Seek recording').focus();
    const position = await video.evaluate((el:HTMLVideoElement)=>el.currentTime);
    for (const [width,height] of [[1050,800],[1051,800],[390,844],[844,390],[1440,900]]) {
      await page.setViewportSize({width,height});
      expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      await expect(video).toHaveAttribute('data-original','yes');
      await expect(page.getByLabel('Seek recording')).toBeFocused();
      expect(await video.evaluate((el:HTMLVideoElement)=>el.currentTime)).toBe(position);
    }
    await page.locator('summary[aria-label=Account]').click();
    await page.getByRole('button',{name:'Use light theme'}).click();
    await expect(video).toHaveAttribute('data-original','yes');
    await page.keyboard.press('Escape');
    await page.getByRole('button',{name:'Fullscreen',exact:true}).click();
    await page.getByRole('button',{name:'Exit fullscreen'}).click();
    for(const name of ['East','West','East']){
      await page.getByRole('navigation',{name:'Switch camera'}).getByRole('link',{name,exact:true}).click();
      await expect(video).toHaveAttribute('src',name==='West'?'/media/m0':'/media/m1');
    }
    await page.getByRole('button',{name:'Live view'}).click();
    await expect(page.getByText('Live footage is unavailable.')).toBeVisible({timeout:12000});
    await page.getByRole('button',{name:'Recorded footage'}).click();
    await expect(video).toHaveAttribute('src','/media/m1');
    await page.route('**/api/cameras',r=>r.fulfill({status:403,json:{detail:'Access denied'}}));
    await expect(video).toHaveCount(0,{timeout:12000});
  });
  test('Archive bounds previews and clears selection on filter change',async ({page})=>{
    await page.goto('/#/cameras');
    await page.getByRole('link',{name:'Archive'}).click();
    await page.setViewportSize({width:320,height:720});
    await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth)).toBe(320);
    await page.setViewportSize({width:1440,height:900});
    await expect(page.getByRole('heading',{name:'Archive',exact:true})).toBeVisible();
    await expect(page.locator('.echo-clips button')).toHaveCount(6);
    await page.getByRole('button',{name:'Next page'}).click();
    await expect(page.locator('.echo-clips button')).toHaveCount(2);
    await page.getByRole('combobox',{name:'Location',exact:true}).selectOption('Lobby');
    await expect(page.locator('.echo-clips button')).toHaveCount(4);
    await expect(page.locator('video')).toHaveAttribute('src','/media/m1');
    await page.getByLabel('Recording date').fill('2026-01-01');
    await expect(page.locator('video')).toHaveCount(0);
    await expect(page.getByText('No recordings match these filters')).toBeVisible();
  });

  test('Archive drops protected previews on camera revocation even if the recording list lags',async ({page})=>{
    await page.goto('/#/recordings');
    await expect(page.locator('video')).toHaveAttribute('src','/media/m0');
    await page.route('**/api/cameras',r=>r.fulfill({json:{cameras:[]}}));
    await expect(page.locator('video')).toHaveCount(0,{timeout:12000});
    await expect(page.locator('.echo-clips img')).toHaveCount(0);
    await expect(page.getByText('West',{exact:true})).toHaveCount(0);
  });
}
