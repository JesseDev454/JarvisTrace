import {defineConfig, devices} from '@playwright/test';

const target = process.env.ECHO_TEST_URL ?? '';
if (!/^http:\/\/127\.0\.0\.1:\d{4,5}$/.test(target) ||
    process.env.ECHO_DISPOSABLE !== 'yes' || !process.env.ECHO_TEST_PASSWORD ||
    !['legacy','echo'].includes(process.env.ECHO_MODE ?? '')) {
  throw Error('Supply a disposable loopback ECHO_TEST_URL, ECHO_TEST_PASSWORD, ECHO_MODE and ECHO_DISPOSABLE=yes');
}
export default defineConfig({
  testDir: './tests/production', workers: 1, retries: 0, timeout: 180000,
  forbidOnly: true, reporter: 'list', outputDir: '../outputs/echo-production',
  use: {baseURL: target, trace:'off', screenshot:'off', video:'off'},
  projects: [
    {name:'chromium',use:{...devices['Desktop Chrome'],launchOptions:{executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE}}},
    {name:'firefox',use:{...devices['Desktop Firefox']}},
  ],
});
