import { test as base, expect, type Page } from '@playwright/test';

/** Fails a test on any console error, uncaught exception or request to another origin. */
export const test = base.extend<{ scenario: string; quiet: void }>({
  scenario: ['reference', { option: true }],
  quiet: [
    async ({ page, request, scenario, baseURL }, use) => {
      await request.post('/__fake/scenario', { data: { scenario } });
      const problems: string[] = [];
      page.on('pageerror', (e) => problems.push(`exception: ${e.message}`));
      page.on('console', (m) => {
        // A refused /engine stream while the server is stopped is expected and logged by the browser.
        if (m.type() === 'error' && !/Failed to load resource|EventSource/.test(m.text()))
          problems.push(`console: ${m.text()}`);
      });
      page.on('request', (r) => {
        const url = r.url();
        if (!url.startsWith(baseURL ?? '') && !/^(data|blob):/.test(url)) problems.push(`external: ${url}`);
      });
      await use();
      expect(problems).toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };

export async function go(page: Page, hash: string): Promise<void> {
  await page.goto(`/${hash}`);
  await expect(page.locator('h1:visible').first()).toBeVisible();
}

/** Waits for pages, dialogs and notices to have come in: half-faded text has no meaningful contrast. */
export async function settled(page: Page): Promise<void> {
  await page.waitForTimeout(120);
  await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== 'running'));
}
