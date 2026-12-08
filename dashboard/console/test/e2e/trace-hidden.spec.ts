/** While Lab › Request trace is hidden (src/lib/features.ts), nothing leads to it and its address opens Lab. */
import type { Page } from '@playwright/test';
import { REQUEST_TRACE } from '../../src/lib/features.ts';
import { expect, go, test } from './helpers.ts';

test.skip(REQUEST_TRACE, 'Lab › Request trace is shown');

async function ask(page: Page, text: string): Promise<void> {
  await page.getByLabel('Message').fill(text);
  await page.getByRole('button', { name: 'Send' }).click();
}

test('Lab has no Request trace tab, and its address opens the experiments', async ({ page }) => {
  await go(page, '#/lab');
  await expect(page.locator('main h1:visible').first()).toHaveText('Lab');
  await expect(page.getByRole('link', { name: 'Request trace' })).toHaveCount(0);
  await go(page, '#/lab/trace');
  await expect(page.locator('main h1:visible').first()).toHaveText('Lab');
  await expect(page.locator('main')).not.toContainText('Step 1 of the reply');
});

test("Chat's overlay stays, without a link to a trace in Lab", async ({ page }) => {
  await go(page, '#/chat');
  await page.getByLabel('Show how it was generated').check();
  await ask(page, 'Why?');
  await expect(page.locator('article').first()).toContainText('41 of 78 words');
  await expect(page.getByRole('link', { name: 'Trace this reply in Lab' })).toHaveCount(0);
});
