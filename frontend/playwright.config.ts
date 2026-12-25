import { defineConfig, devices } from '@playwright/test';
import { echoMode } from './echo-mode';

// The fixture server builds in production mode before serving it.
process.env.VITE_ECHO_V2 = echoMode('production');
const chromiumExecutable = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE;

export default defineConfig({
  testDir: './tests/e2e',
  fullyParallel: true,
  workers: 1,
  timeout: 60_000,
  forbidOnly: process.env.CI === 'true',
  retries: 0,
  reporter: 'list',
  outputDir: '../outputs/implementation/playwright-results',
  use: {
    baseURL: 'http://127.0.0.1:5173',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        ...(chromiumExecutable ? { launchOptions: { executablePath: chromiumExecutable } } : {}),
      },
    },
    {
      name: 'firefox',
      use: {
        ...devices['Desktop Firefox'],
        // Keep failure actions/network and failure screenshots without a continuous
        // screencast or DOM snapshots during media playback and context teardown.
        trace: { mode: 'retain-on-failure', screenshots: false, snapshots: false },
      },
    },
  ],
  webServer: {
    // Exercise a fixed build. Avoid HMR reloads and first-navigation transforms
    // while Playwright is installing session and protected-media routes.
    command: 'npm run test:serve',
    env: { JARVISTRACE_BROWSER_TEST: '1' },
    url: 'http://127.0.0.1:5173',
    reuseExistingServer: false,
    timeout: 30_000,
  },
});
