import { defineConfig } from '@playwright/test';

/** Smoke tests run against the built app and the fake engine, with the clock fixed at the reference's 15:30. */
export default defineConfig({
  testDir: 'test/e2e',
  fullyParallel: false,
  workers: 1,
  timeout: 30_000,
  reporter: [['list']],
  use: {
    baseURL: 'http://127.0.0.1:8799',
    viewport: { width: 1440, height: 1000 },
    locale: 'en-US',
    timezoneId: 'UTC',
    trace: 'retain-on-failure',
  },
  webServer: {
    command: 'node test/fake-server.ts --port 8799 --dist dist --scenario reference',
    url: 'http://127.0.0.1:8799/',
    reuseExistingServer: false,
    // The fake computes local midnights: the same zone as the browser's.
    env: { TZ: 'UTC' },
  },
});
