import AxeBuilder from '@axe-core/playwright';
import { LAB, KEYS } from '../../src/lib/features.ts';
import { expect, go, test } from './helpers.ts';

/** Lab's pages have no menu entry while it is hidden (src/lib/features.ts), so none is current there. */
const ALL_SCREENS: [string, string][] = [
  ['configure', 'Configure'],
  ['presets', 'Presets'],
  ['serve', 'Serve'],
  ['power', 'Power and cost'],
  ['logs', 'Logs'],
  ['benchmarks', 'Benchmarks'],
  ['lab', 'Lab'],
  ['lab/trace', 'Lab'],
  ['power/calendar', 'Power and cost'],
  ['chat', 'New chat'],
  ['keys', 'Keys'],
  ['console', 'Console settings'],
];
const SCREENS = ALL_SCREENS.filter(
  ([screen]) => (LAB || !screen.startsWith('lab')) && (KEYS || screen !== 'keys'),
);

for (const [screen, title] of SCREENS) {
  test(`${screen} opens, is current in the menu and passes axe`, async ({ page }) => {
    await go(page, `#/${screen}`);
    await expect(page.locator('main h1:visible').first()).toHaveText(title);
    await expect(page.locator('nav[aria-label="Console"] a[aria-current="page"]')).toHaveCount(1);
    await page.waitForTimeout(1200);
    const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
    expect(
      result.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(' | ')}`),
    ).toEqual([]);
  });

  test(`${screen} has no sideways scroll on a phone`, async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await go(page, `#/${screen}`);
    await page.waitForTimeout(800);
    const over = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(over).toBeLessThanOrEqual(0);
  });
}

test('the top bar names the server, model, preset, power and alerts', async ({ page }) => {
  await go(page, '#/serve');
  const top = page.locator('header').first();
  await expect(top).toContainText('✓');
  await expect(top).toContainText('Serving');
  await expect(top).toContainText('qwen38-flash-next · 4 × B70');
  await expect(top).toContainText('Preset: Balanced');
  await expect(top).toContainText('655 W · $1.03 today');
  await expect(top.getByRole('button', { name: '1 alert' })).toBeVisible();
  await expect(page.locator('nav[aria-label="Console"]')).toContainText('engine 9e542a1');
});

test('settings search finds by name, key and meaning, and opens the setting', async ({ page }) => {
  await go(page, '#/serve');
  await page.keyboard.press('/');
  const box = page.getByRole('combobox', { name: 'Search settings' });
  await box.fill('XEN_SLOTS');
  await expect(page.getByRole('option').first()).toContainText('Streams at once');
  await box.fill('time to first token');
  await expect(page.getByRole('option').first()).toContainText('Prefix cache');
  await box.fill('zzz');
  await expect(page.getByText('No setting matches "zzz"')).toBeVisible();
  await box.fill('kv precision');
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/#\/configure\/qwen38-flash-next\?setting=XEN_KV$/);
  await expect(page.getByRole('heading', { name: 'KV precision' })).toBeVisible();
});

test('Lab has no menu entry and no number key while it is hidden', async ({ page }) => {
  test.skip(LAB, 'Lab is shown');
  await go(page, '#/serve');
  await expect(page.locator('nav[aria-label="Console"]').getByRole('link', { name: 'Lab' })).toHaveCount(0);
  await page.keyboard.press('4');
  await expect(page.locator('main h1')).toHaveText('Serve');
  await page.keyboard.press('5');
  await expect(page.locator('main h1:visible').first()).toHaveText('New chat');
});

test('number keys go to the destinations, but not while typing', async ({ page }) => {
  await go(page, '#/serve');
  await page.keyboard.press('3');
  await expect(page.locator('main h1')).toHaveText('Benchmarks');
  await page.keyboard.press('1');
  await expect(page.locator('main h1')).toHaveText('Configure');
  await page.getByPlaceholder('Name, key or what it does').fill('3');
  await expect(page.locator('main h1')).toHaveText('Configure');
});

test('the alerts panel links to the setting', async ({ page }) => {
  await go(page, '#/logs');
  await page.getByRole('button', { name: '1 alert' }).click();
  const dialog = page.getByRole('dialog', { name: 'Alerts' });
  await expect(dialog).toContainText('KV pool reached 94%');
  await dialog.getByRole('link', { name: 'Open KV pool setting' }).click();
  await expect(page.getByRole('heading', { name: 'KV pool' })).toBeVisible();
});

test('one event stream per tab, closed while the tab is hidden', async ({ page }) => {
  const opened: string[] = [];
  page.on('request', (r) => {
    if (r.resourceType() === 'eventsource') opened.push(new URL(r.url()).pathname);
  });
  await go(page, '#/serve');
  await expect(page.locator('main')).toContainText('1,690 tok/s');
  expect(opened).toEqual(['/api/events']);
  const visibility = (state: string) =>
    page.evaluate((v) => {
      Object.defineProperty(document, 'visibilityState', { value: v, configurable: true });
      document.dispatchEvent(new Event('visibilitychange'));
    }, state);
  await visibility('hidden');
  await page.waitForTimeout(1500);
  expect(opened).toHaveLength(1);
  await visibility('visible');
  await expect.poll(() => opened.length).toBe(2);
  await expect(page.locator('main')).toContainText('1,690 tok/s');
});

test('the phone menu opens and closes on navigation', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await go(page, '#/serve');
  const nav = page.locator('nav[aria-label="Console"]');
  await expect(nav).toBeHidden();
  await page.getByRole('button', { name: 'Menu' }).click();
  await nav.getByRole('link', { name: 'Logs' }).click();
  await expect(page.locator('main h1')).toHaveText('Logs');
  await expect(nav).toBeHidden();
});

test.describe('with a console token', () => {
  test.use({ scenario: 'locked' });
  test('asks for it, says when it is wrong, and lets in with it', async ({ page }) => {
    await go(page, '#/serve');
    await expect(page.locator('h1')).toHaveText('Sign in');
    await page.getByLabel('Console sign-in token').fill('nope');
    await page.getByRole('button', { name: 'Sign in' }).click();
    await expect(page.getByText('That is not the console sign-in token')).toBeVisible();
    await page.getByLabel('Console sign-in token').fill('open-sesame');
    await page.getByRole('button', { name: 'Sign in' }).click();
    await expect(page.locator('main h1')).toHaveText('Serve');
    await expect(page.locator('header').first()).toContainText('Serving');
  });
});

test('a page change moves the focus to the page, and the pill to its place in the menu', async ({ page }) => {
  await go(page, '#/serve');
  const nav = page.locator('nav[aria-label="Console"]');
  const next = KEYS ? 'Keys' : 'Configure';
  await nav.getByRole('link', { name: next }).click();
  await expect(page.locator('main')).toBeFocused();
  await expect(page.getByRole('main', { name: next })).toBeVisible();
  const at = () =>
    nav.evaluate((n) => {
      const pill = n.querySelector('.pill')?.getBoundingClientRect();
      const link = n.querySelector('a[aria-current]')?.getBoundingClientRect();
      return pill && link ? Math.abs(pill.top - link.top) + Math.abs(pill.width - link.width) : 999;
    });
  await expect.poll(at).toBeLessThan(1);
});

test('the model in the top bar leads to where it is chosen', async ({ page }) => {
  await go(page, '#/serve');
  await page
    .locator('header')
    .first()
    .getByRole('link', { name: /qwen38-flash-next/ })
    .click();
  await expect(page.getByRole('region', { name: 'Model' })).toBeVisible();
});
