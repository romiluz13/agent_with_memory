import { defineConfig, devices } from '@playwright/test';

// All three in GitHub Actions. On a computer with only Chrome: BROWSERS=chromium CHANNEL=chrome
const browsers = (process.env.BROWSERS ?? 'chromium,firefox,webkit').split(',');
const device = { chromium: 'Desktop Chrome', firefox: 'Desktop Firefox', webkit: 'Desktop Safari' };
const port = Number(process.env.PORT ?? 8640);

export default defineConfig({
  testDir: '.',
  outputDir: process.env.RESULTS ?? 'test-results',
  forbidOnly: Boolean(process.env.CI),
  workers: 1,
  use: { baseURL: `http://127.0.0.1:${port}/agent_with_memory/` },
  projects: browsers.map((name) => ({
    name,
    use: {
      ...devices[device[name]],
      channel: process.env.CHANNEL,
    },
  })),
  webServer: { command: 'node serve.mjs', url: `http://127.0.0.1:${port}/agent_with_memory/`, reuseExistingServer: !process.env.CI },
});
