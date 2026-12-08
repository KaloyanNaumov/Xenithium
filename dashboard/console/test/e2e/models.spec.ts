/** The model bar on Configure and Presets, with the shipped three models and with 18. */
import { expect, go, test } from './helpers.ts';

test('Presets chooses whose presets to show with the same bar as Configure', async ({ page }) => {
  await go(page, '#/presets/qwen38-flash-next');
  const bar = page.getByRole('region', { name: 'Model' });
  await expect(bar).toContainText('Each model keeps its own presets. Choose whose to see.');
  await expect(bar.getByRole('button', { name: /qwen38-flash-next/ })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await bar.getByRole('button', { name: /qwen38-27b-swift15/ }).click();
  await expect(page).toHaveURL(/#\/presets\/qwen38-27b-swift15/);
  await expect(bar.getByRole('button', { name: /qwen38-27b-swift15/ })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await expect(bar.getByRole('button', { name: /llava-next-13b/ })).toBeDisabled();
});

test('Presets keeps its list width while another model loads', async ({ page }) => {
  await go(page, '#/presets/qwen38-flash-next');
  const list = page.getByRole('region', { name: 'Presets' });
  const width = async () => list.evaluate((e) => e.getBoundingClientRect().width);
  const before = await width();
  const widths: number[] = [];
  // Every frame of the switch, not only its end: the list must never widen while the next model loads.
  await page.evaluate(() => {
    const w = window as unknown as { seen: number[] };
    w.seen = [];
    const look = () => {
      const e = document.querySelector('section.list');
      if (e) w.seen.push(e.getBoundingClientRect().width);
      if (w.seen.length < 60) requestAnimationFrame(look);
    };
    requestAnimationFrame(look);
  });
  await page
    .getByRole('region', { name: 'Model' })
    .getByRole('button', { name: /qwen38-27b-swift15/ })
    .click();
  await expect(page).toHaveURL(/#\/presets\/qwen38-27b-swift15/);
  await page.waitForTimeout(1200);
  widths.push(...(await page.evaluate(() => (window as unknown as { seen: number[] }).seen)));
  expect(widths.length).toBeGreaterThan(10);
  for (const w of widths) expect(Math.abs(w - before)).toBeLessThan(1);
});

test.describe('with 18 models', () => {
  test.use({ scenario: 'many-models' });

  test('one row of them, and the rest a search away', async ({ page }) => {
    await go(page, '#/configure');
    const bar = page.getByRole('region', { name: 'Model' });
    const cards = bar.locator('.models > button');
    const shown = await cards.count();
    expect(shown).toBeGreaterThan(1);
    expect(shown).toBeLessThanOrEqual(6);
    const top = await cards.first().boundingBox();
    const last = await cards.last().boundingBox();
    expect(Math.abs((last?.y ?? 0) - (top?.y ?? 0))).toBeLessThan(2);

    await bar.getByRole('button', { name: 'All 18 models' }).click();
    const dialog = page.getByRole('dialog', { name: 'Choose a model' });
    await dialog.getByLabel('Find a model').fill('coder');
    await expect(dialog.getByRole('button', { name: /qwen38-coder-flash/ })).toBeVisible();
    await expect(dialog.getByRole('button', { name: /qwen38-flash-next\b/ })).toHaveCount(0);
    await dialog.getByLabel('Find a model').fill('nothing like it');
    await expect(dialog).toContainText('No model matches "nothing like it".');
    await dialog.getByLabel('Find a model').fill('coder');
    await dialog.getByRole('button', { name: /qwen38-coder-flash/ }).click();
    await expect(dialog).toBeHidden();
    // The one chosen from the list joins the row, chosen.
    await expect(bar.getByRole('button', { name: /qwen38-coder-flash/ })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
  });

  test('a phone shows the chosen model and the way to the others', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await go(page, '#/presets/qwen38-flash-next');
    const bar = page.getByRole('region', { name: 'Model' });
    await expect(bar.locator('.models > button')).toHaveCount(1);
    await expect(bar.getByRole('button', { name: /qwen38-flash-next/ })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(bar.getByRole('button', { name: 'All 18 models' })).toBeVisible();
    const over = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(over).toBeLessThanOrEqual(0);
  });
});
