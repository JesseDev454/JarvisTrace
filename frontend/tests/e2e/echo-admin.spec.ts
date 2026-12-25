import {test,expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

if(process.env.VITE_ECHO_V2==='1'){
  test.use({trace:'off',screenshot:'off'});
  const admin={id:'one',role:'administrator',display_name:'First operator'};
  test('sign-in hides server payloads and does not persist credentials',async({page})=>{
    const secret='mock-only-password';
    await page.route('**/api/session',r=>r.fulfill({json:{user:null,setup_required:false}}));
    await page.route('**/api/login',r=>r.fulfill({status:401,json:{detail:secret}}));
    await page.goto('/#/settings');
    await page.getByLabel('Email address').fill('test@example.test');
    await page.getByLabel('Password',{exact:true}).fill(secret);
    await page.getByRole('button',{name:'Show password'}).click();
    await page.getByRole('button',{name:'Sign in',exact:true}).click();
    await expect(page.getByRole('alert')).toContainText('email');
    await expect(page.locator('body')).not.toContainText(secret);
    expect(await page.evaluate(()=>JSON.stringify([localStorage,sessionStorage]))).not.toContain(secret);
    if(test.info().project.name==='chromium')expect((await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa']).analyze()).violations).toEqual([]);
  });
  test('setup conflict returns to sign-in without exposing privileged checks',async({page})=>{
    let privileged=0;
    await page.route('**/api/**',r=>{
      if(r.request().url().endsWith('/session'))return r.fulfill({json:{user:null,setup_required:true}});
      if(r.request().url().endsWith('/setup/admin'))return r.fulfill({status:409,json:{}});
      privileged++;return r.abort();
    });
    await page.goto('/');
    for(let i=0;i<2;i++)await page.getByRole('button',{name:'Next'}).click();
    await page.getByLabel('Your name').fill('Operator');
    await page.getByLabel('Email address').fill('test@example.test');
    await page.getByLabel('Password',{exact:true}).fill('mock-password-only');
    await page.getByRole('button',{name:'Create administrator'}).click();
    await expect(page.getByRole('alert')).toContainText('already');
    await expect(page.getByRole('button',{name:'Sign in',exact:true})).toBeVisible();
    expect(privileged).toBe(0);
  });
  test('denied account list, stale session and restricted direct routes',async({page})=>{
    let role='administrator',requests=0;
    await page.route('**/api/**',r=>{
      const path=new URL(r.request().url()).pathname;
      if(path==='/api/session')return r.fulfill({json:{user:{...admin,role}}});
      if(path==='/api/users')return r.fulfill({status:++requests===1?403:401,json:{detail:'Permission denied'}});
      return r.fulfill({json:{cameras:[],recordings:[]}});
    });
    await page.goto('/#/users');
    await expect(page.getByText('Permission denied')).toBeVisible();
    await page.reload();
    await expect(page.getByText(/session has expired/)).toBeVisible();
    role='investigator';
    for(const route of ['users','import','processing','camera-settings']){
      await page.goto('/#/'+route);await page.reload();
      await expect(page.getByRole('heading',{name:'Restricted access'})).toBeVisible();
    }
    expect(requests).toBe(2);
  });
}
