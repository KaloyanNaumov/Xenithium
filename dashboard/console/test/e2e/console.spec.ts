import { KEYS } from '../../src/lib/features.ts';
import { expect, go, test } from './helpers.ts';

test('lists where everything is kept, on the machine and in the browser', async ({ page }) => {
  await go(page, '#/console');
  const main = page.locator('main');
  for (const path of [
    'models/<model>.env',
    'models/user-presets/<model>/*.json',
    'models/console/console.json',
    'models/console/energy/<date>.jsonl',
    'models/console/bench/runs/<id>/',
    'models/console/bench/presets/*.json',
    'models/console/lab/<id>.json',
  ])
    await expect(main).toContainText(path);
  await expect(main).toContainText('none yet');
  await expect(main).toContainText("this page's memory, gone when it closes");
});

test('Keys has no link while it is hidden', async ({ page }) => {
  test.skip(KEYS, 'Keys is shown');
  await go(page, '#/console');
  await expect(page.getByRole('link', { name: 'Keys and sign-in' })).toHaveCount(0);
  await go(page, '#/chat');
  await expect(
    page.getByRole('navigation', { name: 'Console' }).getByRole('link', { name: 'Keys' }),
  ).toHaveCount(0);
});

test('leads to the keys', async ({ page }) => {
  test.skip(!KEYS, 'Keys is hidden (src/lib/features.ts)');
  await go(page, '#/console');
  await page.getByRole('link', { name: 'Keys and sign-in' }).click();
  await expect(page.locator('main h1')).toHaveText('Keys');
});
