import { expect, test, type Page, type Route } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import { readFileSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { coverageGaps, localWindow } from '../../src/recording-time';
import type { Recording } from '../../src/types';

const tinyVideo = Buffer.from(readFileSync(fileURLToPath(new URL('../fixtures/tiny.mp4.b64', import.meta.url)), 'utf8'), 'base64');

const recordings = [
  {
    media_id: 'opaque-demo-01',
    video_id: 'demo01',
    camera_id: 'G507',
    filename: 'waiting-room.mp4',
    duration_seconds: 40,
    playback_url: '/media/opaque-demo-01',
    playback_status: 'available',
    source_type: 'upload',
    status: 'ready',
    coverage: { start_seconds: 0, end_seconds: 40 },
  },
  {
    media_id: 'opaque-demo-02',
    video_id: 'demo02',
    camera_id: 'G508',
    filename: 'reception.mp4',
    duration_seconds: 80,
    playback_url: '/media/opaque-demo-02',
    playback_status: 'available',
    source_type: 'upload',
    status: 'ready',
    coverage: { start_seconds: 0, end_seconds: 80 },
  },
];

const match = {
  video_id: 'demo01',
  camera_id: 'G507',
  source_sha256: 'a'.repeat(64),
  start_seconds: 4,
  end_seconds: 8,
  rrf_score: 0.02,
  playback_url: '/media/opaque-demo-01',
  playback_status: 'available',
  channels: {
    visual: {
      rank: 1,
      rrf_contribution: 0.02,
      evidence: [{
        timestamp_seconds: 5,
        frame_index: 150,
        variant: 'crop',
        evidence_url: '/evidence/opaque-crop-01',
        image_sha256: 'b'.repeat(64),
      }],
    },
  },
};

async function installApiMocks(page: Page) {
  await page.addInitScript(() => {
    HTMLMediaElement.prototype.play = () => Promise.resolve();
  });
  await page.route('**/api/session', (route) => route.fulfill({
    json: { user: { id: 'demo-admin', display_name: 'Goodluck Kassa', role: 'administrator' } },
  }));
  await page.route('**/api/recordings', (route) => route.fulfill({
    json: { recordings, unavailable_sources: 0 },
  }));
  await page.route('**/api/cameras', (route) => route.fulfill({
    json: { cameras: [
      { camera_id: 'G507', name: 'Waiting room', source_type: 'simulation', connection_status: 'connected', searchable_until: '00:00:40' },
      { camera_id: 'G508', name: 'Reception', source_type: 'upload', connection_status: 'disconnected', searchable_until: null },
    ] },
  }));
  let cropEnabled = false;
  await page.route('**/api/admin/search-settings', (route) => {
    if (route.request().method() === 'PUT') {
      cropEnabled = route.request().postDataJSON().crop_search_enabled;
    }
    return route.fulfill({ json: { crop_search_enabled: cropEnabled } });
  });
  await page.route('**/api/jobs**', (route) => route.fulfill({
    json: { jobs: [
      { job_id: 'job-1', filename: 'waiting-room.mp4', camera_id: 'G507', duration_seconds: 40, status: 'processing', failure_reason: null },
      { job_id: 'job-2', filename: 'reception.mp4', camera_id: 'G508', duration_seconds: 80, status: 'failed', failure_reason: 'Unsupported format' },
    ] },
  }));
  await page.route('**/api/users', (route) => route.fulfill({
    json: { users: [
      { id: 'demo-admin', display_name: 'Goodluck Kassa', email: 'goodluck@example.test', role: 'administrator', cameras: ['G507', 'G508'] },
      { id: 'investigator-1', display_name: 'Ama Mensah', email: 'ama@example.test', role: 'investigator', cameras: ['G507'] },
    ] },
  }));
  await page.route('**/api/research-evaluation', (route) => route.fulfill({
    json: { title: 'Validation round 2', clips: 6, cameras: 1, positives: 2, negatives: 3, unresolved: 1,
      full_frames: { hit_at_1: '1 of 2', precision_at_5: '20%' },
      frames_and_crops: { hit_at_1: '2 of 2', precision_at_5: '70%' },
      absent_item_queries_returning_candidates: '3 of 3',
      warning: 'Small, single-camera sample. Candidate returns do not prove absence or presence.' },
  }));
  // Synthetic recordings must never reach the local API via Vite. Specific
  // observation tests register their own responses after this fallback.
  await page.route('**/api/object-preview/opaque-demo-*', route => route.fulfill({status:404}));
  await page.route('**/media/opaque-demo-*/timeline-preview?*', route => route.fulfill({status:404}));
  await page.route('**/media/opaque-demo-{01,02}', (route) => route.fulfill({
    status: 200,
    contentType: 'video/mp4',
    headers: { 'accept-ranges': 'bytes' },
    body: tinyVideo,
  }));
  await page.route('**/evidence/opaque-crop-01', (route) => route.fulfill({
    status: 200,
    contentType: 'image/svg+xml',
    body: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 90"><rect width="160" height="90" rx="8" fill="#e5e1d8"/><path d="M39 37h21l5 8h34v30H39z" fill="#353831"/><path d="M52 37c1-15 33-15 34 0" fill="none" stroke="#353831" stroke-width="6"/></svg>',
  }));
  await page.route('**/api/search', (route) => fulfillSearch(route, { results: [match] }));
}

async function fulfillSearch(route: Route, result: { results: unknown[]; result_status?: 'matches' | 'no_strong_match' | 'no_candidates' }) {
  return route.fulfill({ json: {
    query: 'dark bag resting on a bench',
    mode: 'hybrid',
    candidate_counts: { visual: result.results.length, text: 0 },
    result_status: result.result_status ?? (result.results.length ? 'matches' : 'no_candidates'),
    raw_window_counts: { visual: result.results.length, text: 0, hybrid: result.results.length },
    accepted_window_counts: { visual: result.results.length, text: 0, hybrid: result.results.length },
    limitations: 'Ranked candidates only; results do not establish presence or absence.',
    results: result.results,
  } });
}

test.beforeEach(async ({ page }) => {
  await installApiMocks(page);
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  // The entry document can be ready before React requests its session. Never
  // replace a route or reload while the initial session is still pending.
  await expect(page.getByLabel('Describe what you are looking for')).toBeVisible();
});

test('searches footage, opens a candidate, and shows its evidence and player', async ({ page }) => {
  await expect(page.getByRole('heading', { name: 'Find a missing object.' })).toBeVisible();
  await page.getByLabel('Describe what you are looking for').fill('a dark bag on a bench');
  await page.getByLabel('Camera').selectOption('G507');
  await page.getByRole('button', { name: 'Search footage' }).click();

  await expect(page.getByRole('heading', { name: 'Possible matches' })).toBeVisible();
  const candidate = page.getByRole('button', { name: /Waiting room.*00:04.*00:08/i });
  await expect(candidate).toBeVisible();
  await candidate.click();

  await expect(page.getByRole('region', { name: 'Selected footage' })).toBeVisible();
  await expect(page.locator('video')).toHaveAttribute('src', '/media/opaque-demo-01');
  await expect(page.getByRole('img', { name: 'Object preview from the selected clip' })).toHaveAttribute('src', '/evidence/opaque-crop-01');
  await expect(page.getByText(/possible matches are ranked suggestions/i)).toBeVisible();
});

test('keeps camera capture, indexed coverage and clip bounds separate', () => {
  const make = (id: string, start: string | null, end: string | null, indexedEnd?: number): Recording => ({
    media_id: id, video_id: id, camera_id: 'CAM', playback_url: '/media/' + id, playback_status: 'available',
    capture_start: start, capture_end: end, duration_seconds: 5, indexed: indexedEnd !== undefined,
    coverage: indexedEnd === undefined ? null : { start_seconds: 0, end_seconds: indexedEnd },
  });
  const first = make('first', '2026-12-06T12:00:00Z', '2026-12-06T12:00:05Z', 2);
  const consecutive = make('next', '2026-12-06T12:00:05Z', '2026-12-06T12:00:10Z', 5);
  const overlap = make('overlap', '2026-12-06T12:00:07Z', '2026-12-06T12:00:12Z');
  const later = make('later', '2026-12-06T12:00:15Z', '2026-12-06T12:00:20Z', 5);
  const unknown = make('unknown', null, '2026-12-06T12:00:30Z', 5);
  const unzoned = make('unzoned', '2026-12-06T12:00:12', '2026-12-06T12:00:15', 5);
  const unavailable = { ...make('missing', '2026-12-06T12:00:12Z', '2026-12-06T12:00:15Z', 5), playback_status: 'unavailable' };
  const rows = [later, unknown, overlap, first, consecutive, unzoned, unavailable];
  const intervals = (kind: 'recorded' | 'indexed') => coverageGaps(rows, kind).map(gap => [
    new Date(gap.startsAt).toISOString().slice(11, 19), new Date(gap.endsAt).toISOString().slice(11, 19),
  ]);
  expect(intervals('recorded')).toEqual([['12:00:12', '12:00:15']]);
  expect(intervals('indexed')).toEqual([['12:00:02', '12:00:05'], ['12:00:10', '12:00:15']]);
  expect(localWindow(4, 12, 10)).toEqual({ start: 4, end: 10 });
  expect(localWindow(10, 12, 10)).toBeUndefined();
});

test('shows a measured gap between indexed camera segments without claiming continuous capture', async ({ page }, testInfo) => {
  const segments = [
    {
      ...recordings[0], video_id: 'cam-test-first', camera_id: 'CAM-TEST', filename: 'first.mp4',
      capture_start: '2026-11-19T20:05:29.820657+00:00', capture_timezone: 'UTC', duration_seconds: 60,
      coverage: { start_seconds: 0, end_seconds: 60 },
    },
    {
      ...recordings[0], video_id: 'cam-test-before-long-gap', camera_id: 'CAM-TEST', filename: 'before-long-gap.mp4',
      capture_start: '2026-11-19T20:06:29.820560+00:00', capture_timezone: 'UTC', duration_seconds: 18.433333,
      coverage: { start_seconds: 0, end_seconds: 18.433333 },
    },
    {
      ...recordings[0], video_id: 'cam-test-after-long-gap', camera_id: 'CAM-TEST', filename: 'after-long-gap.mp4',
      capture_start: '2026-11-19T20:19:34.940030+00:00', capture_timezone: 'UTC', duration_seconds: 68.266656,
      coverage: { start_seconds: 0, end_seconds: 68.266656 },
    },
    {
      ...recordings[0], video_id: 'cam-test-before-reconnect-gap', camera_id: 'CAM-TEST', filename: 'before-reconnect-gap.mp4',
      capture_start: '2026-11-19T20:20:42.605566+00:00', capture_timezone: 'UTC', duration_seconds: 44.233333,
      coverage: { start_seconds: 0, end_seconds: 44.233333 },
    },
    {
      ...recordings[0], video_id: 'cam-test-after-reconnect-gap', camera_id: 'CAM-TEST', filename: 'after-reconnect-gap.mp4',
      capture_start: '2026-11-19T20:22:53.075111+00:00', capture_timezone: 'UTC', duration_seconds: 68.266656,
      coverage: { start_seconds: 0, end_seconds: 68.266656 },
    },
  ].map(row => ({ ...row, capture_end: new Date(Date.parse(row.capture_start) + row.duration_seconds * 1000).toISOString() }));
  await page.unroute('**/api/recordings');
  await page.route('**/api/recordings', (route) => route.fulfill({ json: { recordings: segments, unavailable_sources: 0 } }));
  await page.reload();

  if (process.env.VITE_ECHO_V2 === '1') await page.getByRole('button',{name:/Review indexed coverage gaps/}).click();
  const coverage = page.getByRole('region', { name: 'Indexed coverage gaps' });
  await expect(coverage).toContainText('CAM-TEST');
  await expect(coverage).toContainText('2026-11-19 20:06:48 UTC');
  await expect(coverage).toContainText('2026-11-19 20:19:34 UTC');
  await expect(coverage).toContainText('about 12m 47s');
  await expect(coverage).toContainText('2026-11-19 20:21:26 UTC');
  await expect(coverage).toContainText('2026-11-19 20:22:53 UTC');
  await expect(coverage).toContainText('about 1m 26s');
  await expect(coverage).toContainText(/timestamps do not confirm continuous capture/i);
  await page.screenshot({ path: join(testInfo.outputDir, 'recording-coverage-gaps.png'), fullPage: true });
});

test('shows a distinct loading state, then offers a clear action for no matches', async ({ page }) => {
  let releaseSearch!: () => void;
  const pendingSearch = new Promise<void>((resolve) => { releaseSearch = resolve; });
  await page.route('**/api/search', async (route) => {
    await pendingSearch;
    await fulfillSearch(route, { results: [] });
  });
  await page.getByLabel('Describe what you are looking for').fill('a red umbrella');
  await page.getByRole('button', { name: 'Search footage' }).click();
  try {
    await expect(page.getByRole('status')).toContainText(/searching/i);
  } finally {
    releaseSearch();
  }
  await expect(page.getByRole('heading', { name: /no indexed candidates for this search/i })).toBeVisible();
  await expect(page.getByLabel('Describe what you are looking for')).toHaveValue('a red umbrella');
  await expect(page.getByRole('button', { name: /clear filters/i })).toBeVisible();
});

test('explains when indexed candidates do not clear the relevance check', async ({ page }) => {
  await page.route('**/api/search', (route) => fulfillSearch(route, {
    results: [], result_status: 'no_strong_match',
  }));
  await page.getByLabel('Describe what you are looking for').fill('a red suitcase');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await expect(page.getByRole('heading', { name: /no strong match found/i })).toBeVisible();
  await expect(page.getByText(/does not establish that the item was absent/i)).toBeVisible();
});

test('keeps the search form available after an API error', async ({ page }) => {
  await page.route('**/api/search', (route) => route.fulfill({ status: 503, json: { detail: 'Search service unavailable.' } }));
  await page.getByLabel('Describe what you are looking for').fill('dark backpack');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await expect(page.getByRole('alert')).toContainText(/search did not complete/i);
  await expect(page.getByLabel('Describe what you are looking for')).toHaveValue('dark backpack');
  await expect(page.getByRole('button', { name: 'Search footage' })).toBeEnabled();
});

test('preserves the selected candidate when its recording cannot play', async ({ page }) => {
  await page.route('**/api/search', (route) => fulfillSearch(route, {
    results: [{ ...match, playback_status: 'unavailable', playback_url: null }],
  }));
  await page.getByLabel('Describe what you are looking for').fill('blue handled case');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await page.getByRole('button', { name: /Waiting room.*00:04.*00:08/i }).click();
  await expect(page.getByText('Playback unavailable')).toBeVisible();
  await expect(page.getByLabel('Describe what you are looking for')).toHaveValue('blue handled case');
  await expect(page.getByRole('button', { name: /try again/i })).toBeVisible();
});

test('shows research evaluation in a separate, clearly qualified screen', async ({ page }) => {
  await page.locator('summary[aria-label=Account]').click();
  await page.getByRole('link', { name: 'About' }).click();
  await expect(page.getByRole('heading', { name: 'About JarvisTrace' })).toBeVisible();
  await page.getByRole('link', { name: 'Research evaluation' }).click();
  await expect(page.getByRole('heading', { name: 'Research evaluation' })).toBeVisible();
  await expect(page.getByRole('table')).toContainText('2 of 2');
  await expect(page.getByRole('table')).toContainText('70%');
  await expect(page.getByText('3 of 3')).toBeVisible();
  await expect(page.getByText(/small, single-camera sample/i)).toBeVisible();
});

test('manages recordings, jobs, camera configuration and workspace settings', async ({ page }) => {
  await page.getByRole('link', { name: 'Manage recordings' }).click();
  await expect(page.getByRole('heading', { name: process.env.VITE_ECHO_V2 === '1' ? 'Archive' : 'Recordings', exact: true })).toBeVisible();
  await page.getByRole('combobox', { name: 'Camera', exact: true }).selectOption('G507');
  if (process.env.VITE_ECHO_V2 === '1') await page.getByText('Recording list', {exact:true}).click();
  const recordingRow = page.getByRole('row').filter({ hasText: 'Waiting room' });
  await expect(recordingRow).toContainText('Capture time unknown');
  await expect(recordingRow.getByText('waiting-room.mp4')).toBeHidden();
  await recordingRow.getByText('Recording details', { exact: true }).click();
  await expect(recordingRow.getByText('waiting-room.mp4')).toBeVisible();
  await recordingRow.getByRole('button', { name: 'Play recording' }).click();
  await expect(page.getByLabel('Recorded footage', { exact: true })).toHaveAttribute('src', '/media/opaque-demo-01');
  await page.getByRole('button', { name: 'Back to recordings' }).click();

  await page.getByRole('link', { name: 'Import footage' }).click();
  await expect(page.getByLabel('Choose video file')).toBeVisible();
  await page.getByRole('link', { name: 'Back to recordings' }).click();
  await page.getByRole('link', { name: 'Processing' }).click();
  await expect(page.getByRole('table')).toContainText('Processing');
  await expect(page.getByRole('table')).toContainText('Unsupported format');

  await page.goto('/#/users');
  await expect(page.getByRole('table')).toContainText('Ama Mensah');
  await expect(page.getByRole('table')).toContainText('Waiting room');
  await page.goto('/#/camera-settings');
  await expect(page.getByRole('table')).toContainText('connected');
  await page.route('**/api/cameras/G507', async (route) => {
    expect(route.request().method()).toBe('PATCH');
    expect(route.request().postDataJSON()).toEqual({ enabled: false });
    await route.fulfill({ json: { camera: {
      camera_id: 'G507', name: 'Waiting room', source_type: 'mediamtx',
      enabled: false, location: 'North wing', connection_status: 'disabled', searchable_until: null,
    } } });
  });
  const edit = page.getByRole('button', { name: 'Edit Waiting room' });
  await edit.click();
  await expect(page.getByRole('dialog', { name: 'Edit camera' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(edit).toBeFocused();
  await edit.click();
  await page.getByRole('button', { name: 'Disable camera', exact: true }).click();
  await expect(page.getByRole('region', { name: 'Confirm camera disable' })).toBeVisible();
  await page.getByRole('button', { name: 'Keep enabled' }).click();
  await page.getByRole('button', { name: 'Disable camera', exact: true }).click();
  await page.getByRole('button', { name: 'Confirm disable' }).click();
  await expect(page.getByRole('row', { name: /Waiting room/ })).toContainText('Disabled');
  await page.getByRole('link', { name: 'Back to settings' }).click();
  await page.getByText('Advanced search settings', { exact: true }).click();
  const crop = page.getByRole('checkbox', { name: /use crop search/i });
  await expect(crop).toBeEnabled();
  await expect(crop).not.toBeChecked();
  await crop.click();
  await expect(crop).toBeChecked();
});

test('persists the display zone and checks stored optical evidence on demand', async ({ page }) => {
  await page.route('**/api/jobs', route => route.fulfill({ json: { jobs: [{
    job_id: 'job-frame', video_id: 'demo01', camera_id: 'G507', duration_seconds: 40, status: 'ready',
  }] } }));
  await page.route('**/api/recording-history/opaque-demo-01', route => route.fulfill({ json: { histories: { first: {} } } }));
  await page.goto('/#/settings');
  await page.getByLabel(/Display time zone/).selectOption('Africa/Lagos');
  await page.getByRole('button', { name: 'Save preferences' }).click();
  await expect(page.getByRole('status')).toContainText('Display time zone saved on this device.');
  await page.reload();
  await expect(page.getByLabel(/Display time zone/)).toHaveValue('Africa/Lagos');
  await page.getByRole('link', { name: 'Processing queue' }).click();
  await page.getByText('Job details', { exact: true }).click();
  await page.getByRole('button', { name: 'Check optical analysis' }).click();
  await expect(page.getByText('Detection and tracking available. 1 recorded track.')).toBeVisible();
});

test('recovers from an expired administrator session', async ({ page }) => {
  await page.route('**/api/jobs', route => route.fulfill({ status: 401, json: { detail: 'Your session has expired. Sign in again.' } }));
  await page.evaluate(() => { location.hash = '#/processing'; });
  await expect(page.getByRole('heading', { name: 'Sign in to JarvisTrace' })).toBeVisible();
  await expect(page.getByRole('status')).toContainText('Your session has expired.');
  await expect(page.getByRole('table')).toHaveCount(0);
});

test('reflows at a phone width and keeps the search action keyboard reachable', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByLabel('Describe what you are looking for').focus();
  await page.keyboard.press('Tab');
  await expect(page.getByLabel('Camera', { exact: true })).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByLabel('Recording', { exact: true })).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('button', { name: 'Search footage' })).toBeFocused();
  const dimensions = await page.evaluate(() => ({
    viewport: document.documentElement.clientWidth,
    content: document.documentElement.scrollWidth,
  }));
  expect(dimensions.content).toBeLessThanOrEqual(dimensions.viewport + 1);
});

test('first-run setup creates an administrator and opens the investigator workspace', async ({ page }) => {
  await page.unroute('**/api/session');
  await page.route('**/api/session', (route) => route.fulfill({ json: { user: null, setup_required: true } }));
  await page.reload();
  if(process.env.VITE_ECHO_V2==='1'){
    await page.getByRole('button',{name:'Next'}).click();
    await page.getByRole('button',{name:'Next'}).click();
  }
  await expect(page.getByRole('heading', { name: 'Set up your administrator account' })).toBeVisible();
  await page.route('**/api/setup/admin', (route) => route.fulfill({ status: 201, json: {
    user: { id: 'first-admin', display_name: 'Goodluck Kassa', role: 'administrator', cameras: [] },
    setup_required: false,
  } }));
  await page.getByLabel('Your name').fill('Goodluck Kassa');
  await page.getByLabel('Email address').fill('goodluck@example.test');
  await page.getByLabel('Password',{exact:true}).fill('a long local-only password');
  await page.getByRole('button', { name: 'Create administrator' }).click();
  if(process.env.VITE_ECHO_V2==='1'){
    await page.route('**/api/session',r=>r.fulfill({json:{user:{id:'first-admin',role:'administrator',display_name:'Goodluck Kassa'}}}));
    await expect(page.getByRole('button',{name:'Continue to finish'})).toBeVisible();
    await page.reload();
    await page.getByRole('button',{name:'Continue to finish'}).click();
    await page.getByRole('button',{name:'Open workspace'}).click();
  }
  await expect(page.getByRole('heading', { name: 'Find a missing object.' })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Manage recordings' })).toBeVisible();
});

test('investigator navigation keeps administration out of the everyday workspace', async ({ page }) => {
  await page.unroute('**/api/session');
  await page.route('**/api/session', (route) => route.fulfill({ json: {
    user: { id: 'investigator-1', display_name: 'Ama Mensah', role: 'investigator', cameras: ['G507'] },
    setup_required: false,
  } }));
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Find a missing object.' })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Manage recordings' })).toHaveCount(0);
  await page.locator('summary[aria-label=Account]').click();
  await expect(page.getByRole('link', { name: 'About' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.locator('summary[aria-label=Account]')).toBeFocused();
  await expect(page.getByRole('link', { name: 'About' })).toBeHidden();
  await page.evaluate(() => { location.hash = '#/users'; });
  await expect(page.getByRole('heading', { name: 'Restricted access' })).toBeVisible();
  await page.getByRole('link', { name: 'Back to search' }).click();
  await expect(page.getByRole('heading', { name: 'Find a missing object.' })).toBeVisible();
});

test('phone-sized search and selected footage remain accessible without horizontal scrolling', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'chromium', 'The mobile visual review set is captured once in Chromium.');
  await page.setViewportSize({ width: 390, height: 844 });
  const output = join(testInfo.outputDir, 'ui-review');
  await mkdir(output, { recursive: true });
  const capture = async (name: string) => {
    const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
    expect(result.violations.map((item) => `${item.id}: ${item.help}`)).toEqual([]);
    await page.screenshot({ path: join(output, `${name}.png`), fullPage: true });
    const dimensions = await page.evaluate(() => ({ viewport: document.documentElement.clientWidth, content: document.documentElement.scrollWidth }));
    expect(dimensions.content).toBeLessThanOrEqual(dimensions.viewport + 1);
  };
  await capture('14-mobile-search-start');
  await page.getByLabel('Describe what you are looking for').fill('a dark bag on a bench');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await page.getByRole('button', { name: /Waiting room.*00:04.*00:08/i }).click();
  await expect(page.getByRole('region', { name: 'Selected footage' })).toBeVisible();
  await capture('15-mobile-results-player');
});

test('imports a selected MP4 and shows the queued processing state', async ({ page }) => {
  await page.getByRole('link', { name: 'Manage recordings' }).click();
  await page.getByRole('link', { name: 'Import footage' }).click();
  await page.getByLabel('Choose video file').setInputFiles({ name: 'lobby.mp4', mimeType: 'video/mp4', buffer: tinyVideo });
  await expect(page.getByRole('option', { name: 'Waiting room' })).toBeAttached();
  await page.getByRole('combobox', { name: 'Camera', exact: true }).selectOption('G507');
  await page.route('**/api/recordings/upload', (route) => route.fulfill({ status: 202, json: { job_id: 'job-new', status: 'queued' } }));
  await page.getByRole('button', { name: 'Import recording' }).click();
  await expect(page.getByRole('heading', { name: 'Processing', exact: true })).toBeVisible();
  await expect(page.getByText('Upload accepted. Waiting for offline indexing.')).toBeVisible();
});

test('captures and checks accessibility for the approved screen states', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'chromium', 'The visual review set is captured once in Chromium.');
  const output = join(testInfo.outputDir, 'ui-review');
  await mkdir(output, { recursive: true });
  const capture = async (name: string) => {
    const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
    await page.screenshot({ path: join(output, `${name}.png`), fullPage: true });
    const violations = result.violations.map((item) => ({
      id: item.id,
      help: item.help,
      nodes: item.nodes.map((node) => ({ target: node.target, summary: node.failureSummary })),
    }));
    expect(violations).toEqual([]);
  };
  const setSearch = async (handler: (route: Route) => Promise<unknown>) => {
    await page.unroute('**/api/search');
    await page.route('**/api/search', handler);
  };
  await capture('01-search-start');

  let releaseLoadingSearch!: () => void;
  const pendingLoadingSearch = new Promise<void>((resolve) => { releaseLoadingSearch = resolve; });
  await setSearch(async (route) => { await pendingLoadingSearch; await fulfillSearch(route, { results: [] }); });
  await page.getByLabel('Describe what you are looking for').fill('red umbrella');
  await page.getByRole('button', { name: 'Search footage' }).click();
  try {
    await expect(page.getByRole('status')).toContainText(/searching/i);
    await capture('02-search-loading');
  } finally {
    releaseLoadingSearch();
  }
  await expect(page.getByRole('heading', { name: /no indexed candidates for this search/i })).toBeVisible();
  await capture('03-search-empty');

  await setSearch((route) => route.fulfill({ status: 503, json: { detail: 'Search is offline.' } }));
  await page.getByLabel('Describe what you are looking for').fill('dark backpack');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await expect(page.getByRole('alert')).toContainText(/search did not complete/i);
  await capture('04-search-error');

  await setSearch((route) => fulfillSearch(route, { results: [match] }));
  await page.getByLabel('Describe what you are looking for').fill('dark bag on the bench');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await page.getByRole('button', { name: /Waiting room.*00:04.*00:08/i }).click();
  await expect(page.getByRole('region', { name: 'Selected footage' })).toBeVisible();
  await capture('05-search-results-player');

  await setSearch((route) => fulfillSearch(route, { results: [{ ...match, playback_status: 'unavailable', playback_url: null }] }));
  await page.getByLabel('Describe what you are looking for').fill('handled blue case');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await page.getByRole('button', { name: /Waiting room.*00:04.*00:08/i }).click();
  await expect(page.getByText('Playback unavailable')).toBeVisible();
  await capture('06-playback-unavailable');

  await page.getByRole('link', { name: 'Manage recordings' }).click();
  await expect(page.getByRole('heading', { name: process.env.VITE_ECHO_V2 === '1' ? 'Archive' : 'Recordings', exact: true })).toBeVisible();
  await capture('07-recording-library');
  await page.getByRole('link', { name: 'Import footage' }).click();
  await expect(page.getByRole('heading', { name: 'Import footage' })).toBeVisible();
  await capture('08-import-footage');
  await page.getByRole('link', { name: 'Back to recordings' }).click();
  await page.getByRole('link', { name: 'Processing' }).click();
  await expect(page.getByRole('table')).toContainText('Processing');
  await capture('09-processing');
  await page.goto('/#/users');
  await expect(page.getByRole('table')).toContainText('Ama Mensah');
  await capture('10-users-access');
  await page.goto('/#/camera-settings');
  await expect(page.getByRole('table')).toContainText('Waiting room');
  await capture('11-cameras');
  await page.locator('summary[aria-label=Account]').click();
  await page.getByRole('link', { name: 'About' }).click();
  await expect(page.getByRole('heading', { name: 'About JarvisTrace' })).toBeVisible();
  await capture('12-about');
  await page.getByRole('link', { name: 'Research evaluation' }).click();
  await expect(page.getByRole('heading', { name: 'Research evaluation' })).toBeVisible();
  await capture('13-research-evaluation');
});

test('moves only the navigation rail and cancels it on rapid navigation and reduced motion', async ({ page }) => {
  const nav = page.getByRole('navigation', { name: 'Main navigation' });
  const rail = nav.locator('.jt-nav-rail');
  await expect(nav.getByRole('link', { name: 'Search footage' })).toHaveAttribute('aria-current', 'page');
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await rail.evaluate((element) => {
    const rail = element as HTMLElement & { transfers?: Animation[] };
    rail.transfers = [];
    const start = rail.animate.bind(rail);
    rail.animate = (frames, options) => {
      const animation = start(frames, options);
      animation.pause();
      rail.transfers?.push(animation);
      return animation;
    };
  });
  await nav.getByRole('link', { name: 'Cameras' }).click();
  await expect(nav.getByRole('link', { name: 'Cameras' })).toHaveAttribute('aria-current', 'page');
  await nav.getByRole('link', { name: 'Manage recordings' }).click();
  await expect(nav.getByRole('link', { name: 'Manage recordings' })).toHaveAttribute('aria-current', 'page');
  const states = () => rail.evaluate((element) =>
    (element as HTMLElement & { transfers: Animation[] }).transfers.map((animation) => animation.playState));
  await expect.poll(states).toEqual(['idle', 'paused']);
  const duration = await rail.evaluate((element) =>
    (element as HTMLElement & { transfers: Animation[] }).transfers[1].effect?.getTiming().duration);
  expect(duration).toBe(160);

  await page.emulateMedia({ reducedMotion: 'reduce' });
  await expect.poll(states).toEqual(['idle', 'idle']);
  await nav.getByRole('link', { name: 'Search footage' }).click();
  await expect(page.getByRole('heading', { name: 'Find a missing object.' })).toBeVisible();
  await expect.poll(states).toEqual(['idle', 'idle']);
});

test('keeps keyboard navigation and the account disclosure available without animation APIs', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(document, 'startViewTransition', { value: undefined });
    Object.defineProperty(Element.prototype, 'animate', { value: undefined });
  });
  await page.reload();
  const nav = page.getByRole('navigation', { name: 'Main navigation' });
  const cameras = nav.getByRole('link', { name: 'Cameras' });
  await cameras.focus();
  await page.keyboard.press('Enter');
  await expect(cameras).toHaveAttribute('aria-current', 'page');
  const account = page.locator('summary[aria-label=Account]');
  await account.focus();
  await page.keyboard.press('Enter');
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Your account' })).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(account).toBeFocused();
});

test('lists scoped cameras, filters by site, and restores the directory on return', async ({ page }) => {
  await page.route('**/api/cameras', route => route.fulfill({ json: { cameras: [
    { camera_id: 'G507', name: 'Waiting room', location: 'Main building', camera_group: 'Ground floor', connection_status: 'offline' },
    { camera_id: 'G508', name: 'Reception', location: 'Annex', connection_status: 'unknown' },
  ] } }));
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: 'Cameras' }).click();
  await page.getByRole('heading', { name: 'Main building' }).waitFor();
  await page.getByLabel('Site', { exact: true }).selectOption('Main building');
  await expect(page.getByRole('link', { name: 'Open Reception camera' })).toHaveCount(0);
  await page.getByLabel('Find a camera').fill('Waiting');
  await page.getByRole('link', { name: 'Open Waiting room camera' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Waiting room', exact: true })).toBeVisible();
  await expect(page.getByRole('slider', { name: 'Seek recording' })).toBeVisible();
  await page.getByRole('button', { name: 'Live view' }).click();
  await expect(page.getByText('Camera offline', { exact: true })).toBeVisible();
  await page.getByRole('link', { name: 'Back to cameras' }).click();
  await expect(page.getByLabel('Find a camera')).toHaveValue('Waiting');
  await expect(page.getByLabel('Site', { exact: true })).toHaveValue('Main building');
});

test('shows an unavailable workspace for an unlisted direct camera route', async ({ page }) => {
  await page.evaluate(() => { location.hash = '#/camera/outside-scope'; });
  await expect(page.getByRole('heading', { name: 'Camera unavailable', exact: true })).toBeVisible();
  await expect(page.locator('video')).toHaveCount(0);
});


test('scopes capture dates through a real recording filter and returns to the selected search window', async ({ page }) => {
  await page.route('**/api/recordings', route => route.fulfill({ json: { recordings: [
    { ...recordings[0], capture_start: '2026-12-04T12:00:00', indexed: true },
    { ...recordings[1], capture_start: null, indexed: false },
  ] } }));
  let requests = 0;
  await page.route('**/api/search', async route => {
    requests += 1;
    expect(route.request().postDataJSON()).toMatchObject({ query: 'Black backpack', camera_id: 'G507', video_id: 'demo01', start_seconds: 3 });
    await fulfillSearch(route, { results: [match] });
  });
  // Load this test's catalogue explicitly instead of racing the initial fetch.
  const catalogue = page.waitForResponse(r => r.url().endsWith('/api/recordings'));
  await page.reload();
  await catalogue;
  await expect(page.getByLabel('Recording', {exact:true}).locator('option')).toHaveCount(3);
  await page.getByRole('button', { name: 'Black backpack', exact: true }).click();
  await page.getByLabel('Camera', { exact: true }).selectOption('G507');
  await page.getByText('Dates, clip time and search profile').click();
  await page.getByLabel('Capture date from').fill('2026-12-04');
  await page.getByLabel('From time').fill('00:03');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await expect(page.getByRole('alert')).toContainText('Choose a recording');
  expect(requests).toBe(0);
  const selector = page.getByRole('combobox', { name: 'Recording', exact: true });
  await expect(selector.locator('option').nth(1)).toContainText('00:40');
  await expect(selector).not.toContainText('waiting-room.mp4');
  await selector.selectOption('demo01');
  await page.getByRole('button', { name: 'Search footage' }).click();
  const result = page.getByRole('button', { name: /Waiting room.*select possible match/i });
  await result.click();
  await page.getByRole('button', { name: 'Open camera workspace' }).click();
  await expect(page).toHaveURL(/#\/camera\/G507$/);
  await expect(page.getByRole('combobox', { name: 'Recording', exact: true })).toHaveValue('demo01');
  await page.getByRole('combobox', { name: 'Camera', exact: true }).selectOption('G508');
  await expect(page.getByRole('combobox', { name: 'Recording', exact: true })).toHaveValue('demo02');
  await page.getByRole('button', { name: 'Back to results' }).click();
  await expect(page.getByLabel('Describe what you are looking for')).toHaveValue('Black backpack');
  await expect(page.getByLabel('Capture date from')).toHaveValue('2026-12-04');
  await expect(selector).toHaveValue('demo01');
  await expect(result).toHaveAttribute('aria-pressed', 'true');
  expect(requests).toBe(1);
});

test('distinguishes no indexed footage from a forbidden camera scope', async ({ page }) => {
  await page.route('**/api/recordings', route => route.fulfill({ json: { recordings: recordings.map(row => ({...row, indexed: false})) } }));
  await page.route('**/api/search', route => fulfillSearch(route, { results: [], result_status: 'no_candidates' }));
  // Load this test's catalogue explicitly instead of racing the initial fetch.
  const catalogue = page.waitForResponse(r => r.url().endsWith('/api/recordings'));
  await page.reload();
  await catalogue;
  await expect(page.getByLabel('Recording', {exact:true}).locator('option')).toHaveCount(3);
  await page.getByRole('button', { name: 'Water bottle', exact: true }).click();
  const search = page.getByRole('button', { name: 'Search footage' });
  await search.click();
  await expect(page.getByRole('heading', { name: 'Insufficient indexed footage' })).toBeVisible();

  await page.route('**/api/recordings', route => route.fulfill({ json: { recordings: [] } }));
  await page.reload();
  await expect(page.getByRole('heading', { name: 'No recordings available' })).toBeVisible();
  await page.getByRole('button', { name: 'Water bottle', exact: true }).click();
  await search.click();
  await expect(page.getByRole('heading', { name: 'No indexed candidates for this search' })).toBeVisible();

  await page.route('**/api/search', route => route.fulfill({ status: 403, json: { detail: 'Forbidden' } }));
  await search.click();
  await expect(page.getByRole('heading', { name: 'Search access restricted' })).toBeVisible();
});


test('analysis failure keeps recorded playback available', async ({ page }) => {
  await page.route('**/api/recording-history/**', route => route.fulfill({ status: 404, json: { detail: 'Matching history is unavailable' } }));
  await page.evaluate(() => { location.hash = '#/camera/G507'; });
  await page.getByRole('button', { name: 'Analyze footage', exact: true }).click();
  await expect(page.getByRole('status')).toContainText('No recorded analysis is available');
  await expect(page.getByLabel('Recorded footage', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Play', exact: true })).toBeVisible();
});

test('suppresses optical targets when presented-frame callbacks are unavailable', async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(HTMLVideoElement.prototype, 'requestVideoFrameCallback', { value: undefined }));
  const sample = { frame: 0, seconds: 0, box: [1, 1, 2, 2] };
  await page.route('**/api/recording-history/**', route => route.fulfill({ json: {
    recording_id: 'demo01', camera_id: 'G507', presentation_timestamps: { 0: 0 }, histories: { bag: {
      category: 'backpack', trajectory: [sample], first_observed: sample, last_observed: sample, representative: sample, intervals: [],
    } },
  } }));
  await page.reload();
  await page.evaluate(() => { location.hash = '#/camera/G507'; });
  await page.getByRole('button', { name: 'Analyze footage', exact: true }).click();
  await expect(page.getByRole('status')).toContainText('This browser cannot verify the displayed frame');
  await expect(page.getByRole('button', { name: /Select observed/i })).toHaveCount(0);
});

test('seeks on the verified catalogue duration while fragmented media metadata grows', async ({ page }) => {
  const capture = Date.UTC(2026, 11, 7, 12);
  await page.addInitScript(() => {
    const duration = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'duration')!;
    Object.defineProperty(HTMLMediaElement.prototype, 'duration', {
      ...duration, get() {
        const native = duration.get!.call(this);
        return Number.isFinite(native) ? Math.min(.18, native) : native;
      },
    });
  });
  await page.route('**/api/recordings', route => route.fulfill({ json: { recordings: [
    { ...recordings[0], duration_seconds: 1, capture_start: new Date(capture).toISOString(),
      capture_end: new Date(capture + 1000).toISOString() },
  ] } }));
  await page.goto('/#/camera/G507?recording=demo01');
  await page.reload();
  const player = page.getByLabel('Recorded footage', { exact: true });
  await expect.poll(() => player.evaluate(el => (el as HTMLVideoElement).readyState)).toBeGreaterThanOrEqual(2);
  const plot = page.getByRole('slider', { name: 'Browse camera timeline' });
  await plot.focus();
  await plot.press('Home');
  for (let step = 0; step < 6; step++) await plot.press('ArrowRight');
  await expect(plot).toHaveAttribute('aria-valuenow', '0.6');
  await plot.press('Enter');
  await expect.poll(() => player.evaluate(el => (el as HTMLVideoElement).currentTime)).toBeCloseTo(.6, 2);
});

test('hides verified presentation when the native browser clamps a seek', async ({ page }) => {
  const capture = Date.UTC(2026, 11, 7, 12);
  await page.addInitScript(() => {
    const time = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'currentTime')!;
    Object.defineProperty(HTMLMediaElement.prototype, 'currentTime', {
      ...time, set(value: number) { time.set!.call(this, value > .5 ? .2 : value); },
    });
  });
  await page.route('**/api/recordings', route => route.fulfill({ json: { recordings: [
    { ...recordings[0], duration_seconds: 1, capture_start: new Date(capture).toISOString(),
      capture_end: new Date(capture + 1000).toISOString() },
  ] } }));
  await page.route('**/media/**/timeline-preview?*', route => route.fulfill({ status: 404 }));
  await page.goto('/#/camera/G507?recording=demo01');
  await page.reload();
  const player = page.getByLabel('Recorded footage', { exact: true });
  await expect.poll(() => player.evaluate(el => (el as HTMLVideoElement).readyState)).toBeGreaterThanOrEqual(2);
  const plot = page.getByRole('slider', { name: 'Browse camera timeline' });
  await plot.focus();
  await plot.press('Home');
  for (let step = 0; step < 6; step++) await plot.press('ArrowRight');
  await plot.press('Enter');
  await expect(page.getByText('The browser did not reach the requested time.', {exact: false})).toBeVisible();
  await expect(page.locator('.jt-tl-clock')).not.toHaveAttribute('data-presentation', /.+/);
  await expect(page.locator('.jt-recorded-frame')).not.toHaveAttribute('data-frame-verified', 'true');
});

test('selects intersecting observations with pointer and keyboard', async ({ page }) => {
  const makeTrack = (box: number[]) => {
    const sample = { frame: 0, seconds: 0, box };
    return { category: 'backpack', trajectory: [sample], first_observed: sample,
      last_observed: sample, representative: sample, intervals: [] };
  };
  await page.route('**/api/recording-history/opaque-demo-01', route => route.fulfill({ json: {
    recording_id: 'demo01', camera_id: 'G507', sample_fps: 5, presentation_timestamps: { 0: 0 },
    histories: { a: makeTrack([2, 2, 12, 12]), b: makeTrack([4, 4, 14, 14]) },
  } }));
  await page.evaluate(() => { location.hash = '#/camera/G507'; });
  await page.getByRole('button', { name: 'Analyze footage', exact: true }).click();
  await page.getByText('Jump to a recorded observation', { exact: true }).click();
  await page.getByRole('button', { name: 'backpack · 00:00', exact: true }).first().click();
  const chooser = page.getByText('Overlapping detections (2)', { exact: true });
  await chooser.click();
  const choices = page.getByRole('group', { name: 'Overlapping observations' });
  const first = choices.getByRole('button', { name: /backpack · 1/i });
  const second = choices.getByRole('button', { name: /backpack · 2/i });
  await first.click();
  await expect(first).toHaveAttribute('aria-pressed', 'true');
  await second.press('Space');
  await expect(first).toHaveAttribute('aria-pressed', 'false');
  await expect(second).toHaveAttribute('aria-pressed', 'true');
});

test('focuses appearance history without replacing the recording player', async ({ page }) => {
  const trajectory = Array.from({ length: 29 }, (_, frame) => ({
    frame, seconds: frame * .2 + (frame >= 15 ? 1 : 0), box: [1, 1, 2, 2],
  }));
  await page.route('**/api/recording-history/opaque-demo-01', route => route.fulfill({ json: {
    recording_id: 'demo01', camera_id: 'G507', sample_fps: 5, presentation_timestamps: Object.fromEntries(trajectory.map(row => [row.frame, row.seconds])), histories: { bag: {
      category: 'backpack', trajectory, first_observed: trajectory[0], last_observed: trajectory.at(-1),
      representative: trajectory[10], intervals: [{ type: 'temporarily_unobserved', start: 2.8, end: 4 }],
    } },
  } }));
  await page.route('**/thumbnail/bag', route => route.fulfill({ status: 404 }));
  await page.evaluate(() => { location.hash = '#/camera/G507'; });
  await page.getByRole('button', { name: 'Analyze footage', exact: true }).click();
  await page.getByText('Jump to a recorded observation', { exact: true }).click();
  await page.getByRole('button', { name: 'backpack · 00:00', exact: true }).click();
  const player = page.getByLabel('Recorded footage', { exact: true });
  await player.evaluate(node => { node.dataset.samePlayer = 'true'; });
  await page.getByRole('button', { name: 'View selected appearances' }).press('Enter');

  const history = page.getByRole('complementary', { name: 'Appearance history' });
  await expect(page.getByRole('heading', { name: 'Backpack appearances' })).toBeVisible();
  await expect(history.getByRole('heading', { name: 'Appearance history' })).toBeFocused();
  await expect(history.getByText('Representative image unavailable')).toBeVisible();
  await expect(history.getByRole('button', { name: /Representative sample.*00:02.000/ })).toBeVisible();
  await expect(page.getByRole('combobox', { name: 'Recording', exact: true })).toBeHidden();
  const controls = page.getByText('Camera and recording controls', { exact: true });
  await controls.press('Enter');
  await expect(page.getByRole('combobox', { name: 'Recording', exact: true })).toBeVisible();
  await controls.press('Enter');
  await expect(page.getByRole('combobox', { name: 'Recording', exact: true })).toBeHidden();

  const all = history.getByText('All recorded samples (29)', { exact: true });
  await expect(history.getByRole('button', { name: '00:00.200', exact: true })).toBeHidden();
  await all.press('Enter');
  await expect(history.getByRole('status')).toHaveText('1 of 3');
  await history.getByRole('button', { name: 'Next', exact: true }).click();
  await expect(history.getByRole('status')).toHaveText('2 of 3');
  await expect(history.getByRole('button', { name: '00:00.200', exact: true })).toHaveCount(0);
  await history.getByText('Observation intervals and gaps', { exact: true }).press('Enter');
  await expect(history.getByText('00:02.800–00:04.000', { exact: true })).toBeVisible();

  await history.getByRole('button', { name: 'Close appearances' }).click();
  await expect(page.getByRole('button', { name: 'View selected appearances' })).toBeFocused();
  await expect(page.getByRole('combobox', { name: 'Recording', exact: true })).toBeVisible();
  await expect(player).toHaveAttribute('data-same-player', 'true');
});

test('supports fine-grained hybrid search, calibrated outcomes, abstention and reference photo upload', async ({ page }) => {
  await page.route('**/api/search/fine-grained', async (route) => {
    const body = route.request().postDataJSON() as { query?: string };
    if (body?.query?.toLowerCase().includes('umbrella')) {
      await route.fulfill({
        json: {
          query: body.query,
          overall_outcome: 'no_reliable_match',
          accepted_count: 0,
          accepted_results: [],
          all_candidates: [],
          latency_ms: 42.1,
          disclaimer: 'Uncalibrated signal.',
        },
      });
      return;
    }
    await route.fulfill({
      json: {
        query: body.query,
        overall_outcome: 'strong_match',
        accepted_count: 1,
        accepted_results: [{
          video_id: 'demo01',
          camera_id: 'G507',
          source_sha256: 'a'.repeat(64),
          start_seconds: 2,
          end_seconds: 6,
          composite_score: 0.91,
          match_outcome: 'strong_match',
          accepted: true,
          category: 'laptop',
          evidence_hits: ['primary_color=black', 'marking=red circular sticker'],
          quality: { quality_tier: 'high' },
        }],
        all_candidates: [],
        latency_ms: 118.4,
        disclaimer: 'Uncalibrated signal.',
      },
    });
  });

  await page.route('**/api/search/reference-image', async (route) => {
    await route.fulfill({
      json: {
        overall_outcome: 'possible_match',
        accepted_count: 1,
        accepted_results: [{
          video_id: 'demo01',
          camera_id: 'G507',
          source_sha256: 'a'.repeat(64),
          timestamp_s: 4,
          composite_score: 0.78,
          match_outcome: 'possible_match',
          accepted: true,
          category: 'laptop',
          evidence_hits: ['reference_image_visual_hypothesis'],
          quality: { quality_tier: 'high' },
        }],
        all_candidates: [],
        latency_ms: 95.0,
        disclaimer: 'Hypothesis only.',
      },
    });
  });

  await page.getByText('Dates, clip time and search profile').click();
  await page.locator('select[name="semanticProfile"]').selectOption('fine-grained');
  await page.getByLabel('Describe what you are looking for').fill('black laptop with red circular sticker');
  await page.getByRole('button', { name: 'Search footage' }).click();
  const hit = page.getByRole('button', { name: /Waiting room.*select possible match/i });
  await expect(hit).toContainText('Strong match');
  await hit.click();
  await page.getByText('Recording and match details').click();
  await expect(page.getByText(/primary_color=black/i)).toBeVisible();

  await page.getByLabel('Describe what you are looking for').fill('Find an umbrella');
  await page.getByRole('button', { name: 'Search footage' }).click();
  await expect(page.getByRole('heading', { name: 'No reliable match found' })).toBeVisible();

  // Reference image upload
  const pngBytes = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
    'base64',
  );
  await page.getByLabel('Reference object photo').setInputFiles({
    name: 'ref_laptop.png',
    mimeType: 'image/png',
    buffer: pngBytes,
  });
  await expect(page.getByRole('button', { name: /Waiting room.*select possible match/i })).toContainText('Possible match');
});

if (process.env.VITE_ECHO_V2 === '1') {
  test('ECHO shell switches theme and preserves session-only history', async ({page}) => {
    await expect(page.getByText('Visual intelligence system')).toBeVisible();
    await page.locator('summary[aria-label=Account]').click();
    await page.getByRole('button',{name:'Use light theme'}).click();
    await page.reload();
    await expect(page.locator('.echo')).toHaveAttribute('data-theme','light');
    await page.getByLabel('Describe what you are looking for').fill('blue travel case');
    await page.keyboard.press('Enter');
    await expect(page.getByRole('heading',{name:'Possible matches'})).toBeVisible();
    await page.getByRole('button',{name:'New search'}).click();
    await expect(page.getByText('blue travel case')).toBeVisible();
    await page.getByRole('button',{name:'Clear all'}).click();
    await expect(page.getByText('blue travel case')).toHaveCount(0);
  });

  test('ECHO newest submission owns the result thumbnail and playback', async ({page}) => {
    await page.route('**/media/opaque-demo-02',route=>route.fulfill({body:tinyVideo,contentType:'video/mp4'}));
    await page.route('**/evidence/new',route=>route.fulfill({body:'<svg xmlns="http://www.w3.org/2000/svg"/>',contentType:'image/svg+xml'}));
    let release!: () => void;
    const held = new Promise<void>(resolve => {release = resolve;});
    await page.route('**/api/search',async route=>{
      if(route.request().postDataJSON().query==='first') {
        await held;
        return fulfillSearch(route,{results:[match]});
      }
      return fulfillSearch(route,{results:[{...match, video_id:'demo02',camera_id:'G508',playback_url:'/media/opaque-demo-02',
        channels:{visual:{rank:1,evidence:[{variant:'frame',evidence_url:'/evidence/new'}]}}}]});
    });
    const input = page.getByLabel('Describe what you are looking for');
    await input.fill('first');
    await Promise.all([page.waitForRequest('**/api/search'),input.press('Enter')]);
    await input.fill('second');
    await input.press('Enter');
    try {
      await expect(page.locator('video')).toHaveAttribute('src','/media/opaque-demo-02');
    } finally {release();}
    await page.waitForLoadState('networkidle');
    await expect(page.locator('.result-thumb')).toHaveAttribute('src','/evidence/new');
    await expect(page.locator('video')).toHaveAttribute('src','/media/opaque-demo-02');
    await expect(page.locator('.result-select')).toHaveAccessibleName(/Reception/);
  });
}

if (process.env.VITE_ECHO_V2 === '1') {
  test('ECHO retries a clamped initial preview seek and stops when the requested frame is reached', async ({page})=>{
    await page.addInitScript(()=>{
      const time=Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype,'currentTime')!;
      let first=true;
      Object.defineProperty(HTMLMediaElement.prototype,'currentTime',{
        ...time,set(value:number){time.set!.call(this, first && value>.5 ? .2 : value);first=false;}
      });
    });
    await page.route('**/api/search',route=>fulfillSearch(route,{results:[{...match,start_seconds:.6,end_seconds:.9}]}));
    await page.reload();
    const field=page.getByLabel('Describe what you are looking for');
    await field.fill('phone');
    await field.press('Enter');
    await expect.poll(()=>page.locator('video').evaluate((v:HTMLVideoElement)=>v.currentTime)).toBeCloseTo(.6,2);
  });
}

if (process.env.VITE_ECHO_V2 === '1') {
  test('ECHO hides unverified labels and clears the overlay immediately on seek', async ({page})=>{
    await page.addInitScript(()=>{
      Object.defineProperty(HTMLVideoElement.prototype,'requestVideoFrameCallback',{configurable:true,
        value(this:HTMLVideoElement,fn:VideoFrameRequestCallback){
          (this as HTMLVideoElement & {show:VideoFrameRequestCallback}).show=fn;
          return 1;
        }});
      Object.defineProperty(HTMLVideoElement.prototype,'cancelVideoFrameCallback',{configurable:true,value(){}});
    });
    await page.route('**/api/search',route=>fulfillSearch(route,{results:[{...match,start_seconds:0,end_seconds:1}]}));
    await page.route('**/api/recording-history/opaque-demo-01',route=>route.fulfill({json:{
      recording_id:'demo01',camera_id:'G507',presentation_timestamps:{0:0,1:.2},
      histories:{a:{category:'bag',trajectory:[{frame:0,seconds:0,box:[1,1,9,9]}]},
        b:{category:'wrong',trajectory:[{frame:1,seconds:0,box:[1,1,9,9]}]}}
    }}));
    await page.reload();
    const field=page.getByLabel('Describe what you are looking for');
    await field.fill('bag'); await field.press('Enter');
    const v=page.locator('video');
    await expect.poll(()=>v.evaluate((video:HTMLVideoElement)=>video.readyState)).toBeGreaterThanOrEqual(2);
    await page.getByRole('button',{name:'Show recorded labels'}).click();
    await expect(page.getByText('Play to verify the displayed frame')).toBeVisible();
    await v.evaluate((video:HTMLVideoElement)=>{
      (video as HTMLVideoElement & {show:VideoFrameRequestCallback}).show(0,
        {mediaTime:0,width:video.videoWidth,height:video.videoHeight} as VideoFrameCallbackMetadata);
    });
    await expect(page.locator('.echo-labels')).toHaveText('bag');
    await v.evaluate(el=>el.dispatchEvent(new Event('seeking')));
    await expect(page.locator('.echo-labels')).toBeHidden();
  });
}

if(process.env.VITE_ECHO_V2==='1') {
  test('automatic object box follows submitted category, source and presented frame only',async({page})=>{
    await page.addInitScript(()=>{
      Object.defineProperty(HTMLVideoElement.prototype,'requestVideoFrameCallback',{configurable:true,
        value(this:HTMLVideoElement,callback:VideoFrameRequestCallback){
          Object.assign(this,{present:callback});return 1;
        }});
      Object.defineProperty(HTMLVideoElement.prototype,'cancelVideoFrameCallback',{configurable:true,value(){}});
    });
    await page.route('**/api/search',route=>fulfillSearch(route,{results:[{...match,start_seconds:0,end_seconds:1}]}));
    await page.route('**/api/object-preview/**',route=>route.fulfill({json:{
      video_id:match.video_id,camera_id:match.camera_id,source_sha256:match.source_sha256,
      start:0,end:1,width:160,height:90,observations:[
        {category:'laptop',seconds:0,box:[15,10,50,60]},
        {category:'bottle',seconds:0,box:[110,10,140,80]},
        {category:'bottle',seconds:.1,box:[1,2,10,20]},
        {category:'bottle',seconds:.1,box:[30,2,45,20]}]
    }}));
    await page.reload();
    const q=page.getByLabel('Describe what you are looking for');
    await q.fill('water bottle');await q.press('Enter');
    const v=page.locator('video');
    await expect.poll(()=>v.evaluate((video:HTMLVideoElement)=>video.readyState)).toBeGreaterThanOrEqual(2);
    await q.fill('laptop');
    const show=async(seconds:number)=>v.evaluate(async(el,t)=>{
      const video=el as HTMLVideoElement & {present:VideoFrameRequestCallback};
      video.pause();
      await new Promise<void>(resolve=>{
        video.addEventListener('seeked',()=>resolve(),{once:true});video.currentTime=t;
      });
      video.present(0,{mediaTime:t,width:video.videoWidth,height:video.videoHeight} as VideoFrameCallbackMetadata);
    },seconds);
    await show(0);
    const overlay=page.locator('.auto-object');
    await expect(overlay).toHaveText('bottle');
    await show(.1);
    await expect(overlay).toHaveCount(0);
    await show(0);
    await expect(overlay).toBeVisible();
    await v.evaluate(el=>el.dispatchEvent(new Event('seeking')));
    await expect(overlay).toBeHidden();
    await page.getByText('Hide object box').click();
    await expect(overlay).toHaveCount(0);
  });
}
