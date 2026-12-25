const { chromium, request } = require('playwright');
const { expect } = require('@playwright/test');
const { existsSync, writeFileSync } = require('node:fs');

const baseURL = 'http://127.0.0.1:8770';
const env = process.env;

async function login(client, email) {
  const result = await client.post('/api/login', {
    data: { email, password: env.DEMO_PASSWORD },
  });
  expect(result.ok()).toBe(true);
}

async function recording(client, videoId) {
  const response = await client.get('/api/recordings');
  expect(response.ok()).toBe(true);
  return (await response.json()).recordings.find(row => row.video_id === videoId);
}

async function main() {
  const chrome = env.PLAYWRIGHT_CHROMIUM_EXECUTABLE ||
    'C:/Program Files/Google/Chrome/Application/chrome.exe';
  const browser = await chromium.launch(existsSync(chrome) ? { executablePath: chrome } : {});
  const restricted = await request.newContext({ baseURL });
  try {
    const context = await browser.newContext({ baseURL });
    await login(context.request, env.DEMO_EMAIL);
    await login(restricted, env.DEMO_RESTRICTED_EMAIL);
    const settingsDenied = await context.request.put('/api/admin/search-settings', {
      data: { crop_search_enabled: false },
    });
    expect(settingsDenied.status()).toBe(403);
    const own = await recording(context.request, env.DEMO_ALLOWED_VIDEO);
    const other = await recording(restricted, env.DEMO_RESTRICTED_VIDEO);
    expect(own?.playback_url).toBeTruthy();
    expect(other?.playback_url).toBeTruthy();
    expect(await recording(context.request, env.DEMO_RESTRICTED_VIDEO)).toBeUndefined();
    const denied = await context.request.get(other.playback_url, { headers: { Range: 'bytes=0-31' } });
    expect([403, 404]).toContain(denied.status());
    const searchDenied = await context.request.post('/api/search', {
      data: { query: 'backpack', camera_id: other.camera_id },
    });
    expect([403, 404]).toContain(searchDenied.status());

    const page = await context.newPage();
    const evidenceErrors = [];
    page.on('response', r => {
      if (new URL(r.url()).pathname.startsWith('/evidence/') && !r.ok()) evidenceErrors.push(r.status());
    });
    await page.goto('/');
    await expect(page.getByLabel('Describe what you are looking for')).toBeVisible();
    const echo = await page.locator('.echo').count() > 0;
    await expect(page.getByRole('heading', { name: 'Find a missing object.' })).toBeVisible();
    await page.getByLabel('Camera', { exact: true }).selectOption(env.DEMO_CAMERA);
    await page.getByLabel('Recording', { exact: true }).selectOption(env.DEMO_ALLOWED_VIDEO);
    const crop = env.DEMO_CROP === '1';
    const laptopPhone = env.DEMO_LAPTOP_PHONE === '1';
    const positiveQuery = laptopPhone ? 'An open laptop on a table.' :
      crop ? 'A person in an orange shirt carrying a shoulder bag.' : 'a backpack';
    const expected = laptopPhone ? [0, 7] : [14, 20];
    const query = page.getByLabel('Describe what you are looking for');
    await query.fill(positiveQuery);
    const searchResponse = page.waitForResponse(response =>
      response.url().endsWith('/api/search') && response.request().method() === 'POST',
      { timeout: 120000 });
    await page.getByRole('button', { name: 'Search footage' }).click();
    const response = await searchResponse;
    expect(response.ok()).toBe(true);
    const positive = await response.json();
    const first = positive.results[0];
    console.log(JSON.stringify({ query: positiveQuery, status: positive.result_status,
      candidates: positive.results.map(row => ({ window: [row.start_seconds, row.end_seconds],
        score: row.channels.visual?.best_similarity })) }));
    if (crop) {
      expect(first?.channels?.visual?.evidence?.[0]?.variant).toBe('crop');
      if (laptopPhone) expect(first.channels.visual.evidence[0].crop_provenance?.class_id).toBe(63);
      const overlap = Math.min(first.end_seconds, expected[1]) - Math.max(first.start_seconds, expected[0]);
      expect(overlap / Math.min(first.end_seconds - first.start_seconds, expected[1] - expected[0]))
        .toBeGreaterThanOrEqual(0.5);
      console.log(JSON.stringify({ expected, observed: [first.start_seconds, first.end_seconds] }));
    }
    expect(first?.video_id).toBe(env.DEMO_ALLOWED_VIDEO);
    // ECHO opens the top window automatically. Legacy needs an explicit selection.
    const top = page.locator('.result-select').first();
    await expect(top).toBeVisible({ timeout: 90000 });
    await expect.poll(() => top.locator('img').evaluate(img => img.naturalWidth)).toBeGreaterThan(0);
    if (!echo) await top.click();
    await expect(page.locator('video')).toHaveAttribute('src', own.playback_url);
    await expect.poll(() => page.locator('video').evaluate(video =>
      video.readyState >= 2 && video.videoWidth > 0 && !video.error
    ), { timeout: 30000 }).toBe(true);
    if (crop) {
      await expect.poll(() => page.locator('video').evaluate(video => video.currentTime))
        .toBeGreaterThanOrEqual(first.start_seconds - 0.25);
    }
    const start = await page.locator('video').evaluate(async video => {
      video.muted = true;
      const time = video.currentTime;
      await video.play();
      return time;
    });
    if (laptopPhone) expect(Math.abs(start - first.start_seconds)).toBeLessThanOrEqual(1.5);
    await expect.poll(() => page.locator('video').evaluate(video => video.currentTime))
      .toBeGreaterThan(start + 0.1);
    console.log(JSON.stringify({ playbackStart: start, resultStart: first.start_seconds }));
    if (crop) {
      let negativePage = page;
      if (laptopPhone) {
        const phone = await browser.newContext({ baseURL });
        await login(phone.request, env.DEMO_RESTRICTED_EMAIL);
        negativePage = await phone.newPage();
        await negativePage.goto('/');
        await negativePage.getByLabel('Camera', { exact: true }).selectOption(other.camera_id);
        await negativePage.getByLabel('Recording', { exact: true }).selectOption(other.video_id);
      }
      const negativeQueries = laptopPhone ?
        ['A wheeled suitcase.', positiveQuery] :
        ['A red wheeled suitcase in the waiting room.', 'A laptop placed on a bench.'];
      for (const text of negativeQueries) {
        await negativePage.getByLabel('Describe what you are looking for').fill(text);
        const negativeResponse = negativePage.waitForResponse(response =>
          response.url().endsWith('/api/search') && response.request().method() === 'POST',
          { timeout: 30000 });
        await negativePage.getByRole('button', { name: 'Search footage' }).click();
        const negative = await negativeResponse;
        expect(negative.ok()).toBe(true);
        const result = await negative.json();
        console.log(JSON.stringify({ query: text, negativeStatus: result.result_status,
          candidateCount: result.results.length }));
        expect(result.result_status).toBe('no_strong_match');
        expect(result.results).toHaveLength(0);
        await expect(negativePage.getByText('No strong match found', { exact: true })).toBeVisible();
      }
      console.log('Crop search overlapped the reviewed interval, sought to the result, and rejected both negative queries.');
    }
    expect(evidenceErrors).toEqual([]);
    console.log('Scoped search returned playable footage. Restricted search and playback were denied.');
    if (env.DEMO_BROWSER_PASS_FILE) {
      writeFileSync(env.DEMO_BROWSER_PASS_FILE, 'passed\n', { flag: 'wx' });
    }
  } catch (error) {
    console.error(error);
    process.exitCode = 1;
  } finally {
    await restricted.dispose();
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
