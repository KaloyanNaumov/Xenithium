import { readFileSync } from 'node:fs';
import type { Locator, Page } from '@playwright/test';
import { expect, go, test } from './helpers.ts';

const file = (name: string, body: unknown) => ({
  name,
  mimeType: 'application/json',
  buffer: Buffer.from(typeof body === 'string' ? body : JSON.stringify(body)),
});

test.describe('Configure', () => {
  test('a change re-runs the plan, shows its price and can be saved', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_KV_POOL_TOKENS');
    await page.getByRole('button', { name: '786,432' }).click();
    const main = page.locator('main');
    await expect(main).toContainText('3.1 GiB more VRAM on every card. 5.9 GiB stays free.');
    await expect(main).toContainText('✓ Loads · 786,432 tokens of KV, 3.0 × max context');
    await expect(main).toContainText('--kv-pool-tokens 786432');
    await expect(main).toContainText('1 unsaved change: KV pool 524,288 → 786,432');
    await expect(main).toContainText('× will not load: needs 0.2 GiB more than card 0 has free');
    await expect(page.locator('header').first()).toContainText('Preset: Balanced + 1 change');
    await page.getByRole('button', { name: 'Save', exact: true }).click();
    await expect(main).toContainText('Saved 1 change to models/qwen38-flash-next.env');
    await expect(page.getByRole('status', { name: 'Server: Restart pending' })).toBeVisible();
    await expect(main).toContainText('running 524,288');
  });

  test('the bar at the bottom keeps the plan in view, with how far an edit moved it', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_KV_POOL_TOKENS');
    const dock = page.getByRole('region', { name: 'Plan and launch' });
    await expect(dock).toContainText('✓ Loads');
    await expect(dock).toContainText('KV pool 524,288 tokens');
    await page.getByRole('button', { name: '786,432' }).click();
    await expect(dock).toContainText('786,432 tokens+50%');
    await page.getByRole('button', { name: 'Unfold all' }).click();
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await expect(page.getByRole('region', { name: 'Memory plan' })).not.toBeInViewport();
    await expect(dock).toBeInViewport();
    await dock.getByRole('button', { name: 'Plan details' }).click();
    await expect(page.getByRole('region', { name: 'Memory plan' })).toBeInViewport();
  });

  test('a MoE model shows where its experts sit and moves some to host RAM', async ({ page }) => {
    await go(page, '#/configure/qwen38-flash-next?setting=XEN_TP');
    const experts = page.getByRole('region', { name: 'Experts' });
    await expect(experts).toContainText('All 24,576 in VRAM');
    await page.getByRole('button', { name: '2, tensor parallel', exact: true }).click();
    await expect(experts).toContainText('18,432 of 24,576 in VRAM');
    await expect(experts).toContainText('6,144, 28.1 GiB pinned');
    await experts.getByLabel(/Experts to move/).fill('2000');
    await expect(experts).toContainText('Frees 4.57 GiB of VRAM on every card');
    await experts.getByRole('button', { name: 'Keep 16,432 in VRAM' }).click();
    await expect(experts).toContainText('set to 16,432; up to 18,432 would fit');
    await expect(page.getByRole('region', { name: 'Plan and launch' })).toContainText(
      'Hot experts in VRAM auto (as many as fit) → 16,432',
    );
    await experts.getByRole('button', { name: 'Auto (as many as fit)' }).click();
    await expect(experts).toContainText('18,432 of 24,576 in VRAM');
  });

  test('a dense model has no experts panel', async ({ page }) => {
    await go(page, '#/configure/qwen38-27b-swift15');
    await expect(page.getByRole('region', { name: 'Plan and launch' })).toContainText('KV pool');
    await expect(page.getByRole('region', { name: 'Experts' })).toHaveCount(0);
  });

  test('every setting has its four rows, in order', async ({ page }) => {
    await go(page, '#/configure');
    await page.getByRole('button', { name: 'Unfold all' }).click();
    for (const name of ['Streams at once', 'KV precision', 'MTP draft depth', 'Queue limit']) {
      await page.getByRole('button', { name: new RegExp(`^${name}`) }).click();
      await expect(page.getByRole('heading', { name, exact: true })).toBeVisible();
      // The setting's own card: the memory plan and the bar at the bottom hold lists of figures too.
      const rows = page.getByRole('region', { name, exact: true });
      await expect(rows.locator('dl dt')).toHaveText(['Gives', 'Takes', 'Output', 'Memory']);
      for (const dd of await rows.locator('dl dd').all()) await expect(dd).not.toBeEmpty();
    }
  });

  test('a refused plan disables the launch and says why, with fixes', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_KV_POOL_TOKENS');
    await page.getByRole('button', { name: '1,310,720' }).click();
    const start = page.getByRole('button', { name: 'Save and restart' });
    await expect(start).toBeDisabled();
    await expect(page.locator('#why')).toContainText('Will not load');
    await page.getByRole('button', { name: 'KV precision int8-v4' }).first().click();
    await expect(start).toBeEnabled();
    await expect(page.locator('main')).toContainText('2 unsaved changes');
  });

  test('an invalid value is named, and saving waits for a valid one', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_MAX_CONTEXT');
    await page.getByLabel('Custom Max context, tokens').fill('2097152');
    await expect(page.locator('main')).toContainText(
      '2,097,152 is more than this model supports (1,048,576).',
    );
    await expect(page.getByRole('button', { name: 'Save', exact: true })).toBeDisabled();
    await page.keyboard.press('Tab');
    await page.locator('main').press('i');
    await expect(page.getByRole('dialog', { name: 'Problems' })).toContainText('2,097,152');
  });

  test('switching models asks about unsaved changes and never carries values over', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_SLOTS');
    await page.getByRole('button', { name: '8', exact: true }).click();
    const bar = page.getByRole('region', { name: 'Model' });
    await expect(bar.getByRole('button', { name: /qwen38-flash-next/ })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(bar.getByRole('button', { name: /qwen38-flash-next/ })).toContainText('✓ Serving');
    await expect(bar.getByRole('button', { name: /llava-next-13b/ })).toBeDisabled();
    await expect(bar).toContainText('the engine cannot serve the llava architecture');
    await bar.getByRole('button', { name: /qwen38-27b-swift15/ }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toContainText('Save changes to qwen38-flash-next?');
    await dialog.getByRole('button', { name: 'Cancel' }).click();
    await expect(page.locator('main')).toContainText('1 unsaved change');
    await bar.getByRole('button', { name: /qwen38-27b-swift15/ }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Discard' }).click();
    await expect(page.locator('main')).toContainText('Saved in models/qwen38-27b-swift15.env');
    await expect(bar.getByRole('button', { name: /qwen38-27b-swift15/ })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(page.locator('main')).toContainText('No unsaved changes');
    await expect(page.getByRole('button', { name: /^Streams at once/ })).toContainText('4');
  });

  test('Max context goes to 1,048,576 when the pool holds it', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_MAX_CONTEXT');
    const main = page.locator('main');
    await page.getByRole('button', { name: '524,288', exact: true }).click();
    await expect(main).toContainText('✓ Loads · 524,288 tokens of KV, 1.0 × max context');
    await page.getByRole('button', { name: '1,048,576', exact: true }).click();
    await expect(main).toContainText('the KV pool cannot hold one 1,048,576-token context');
    await expect(page.getByRole('button', { name: 'Save and restart' })).toBeDisabled();
    await page.getByRole('button', { name: 'KV pool 1,048,576' }).first().click();
    await expect(main).toContainText('✓ Loads · 1,048,576 tokens of KV, 1.0 × max context');
    await expect(main).toContainText('--context 1048576');
    await expect(main).toContainText('2 unsaved changes');
    await expect(page.getByRole('button', { name: 'Save and restart' })).toBeEnabled();
  });

  test('context lengths this model cannot take are shown and say why', async ({ page }) => {
    await go(page, '#/configure/qwen38-27b-swift15?setting=XEN_MAX_CONTEXT');
    await expect(page.getByRole('button', { name: '524,288', exact: true })).toBeDisabled();
    await expect(page.getByRole('button', { name: '1,048,576', exact: true })).toBeDisabled();
    await expect(page.locator('main')).toContainText(
      '524,288 and 1,048,576 are for models with a longer context. This model supports up to 262,144.',
    );
  });

  test('a path setting lists the folders found, with another folder as the way out', async ({ page }) => {
    await go(page, '#/configure/qwen38-27b-swift15?setting=XEN_DRAFTER_MODEL');
    const main = page.locator('main');
    const list = page.getByRole('combobox', { name: 'DFlash drafter' });
    await expect(list.getByRole('option')).toHaveText([
      'MTP layer',
      'qwen38-27b-dspine-b16 · 3.4 GiB',
      'qwen38-27b-dflash2 · 2.1 GiB',
      'Another folder…',
    ]);
    await expect(list).toHaveValue('0');
    await expect(page.getByLabel('Custom DFlash drafter')).toHaveCount(0);
    await list.selectOption({ label: 'qwen38-27b-dflash2 · 2.1 GiB' });
    await expect(main).toContainText('/models/qwen38-27b-dflash2');
    await expect(main).toContainText(/[1-9] unsaved change/);
    await list.selectOption({ label: 'Another folder…' });
    await page.getByLabel('Custom DFlash drafter').fill('/data/my-drafter');
    await expect(list).toHaveValue('other');
    await list.selectOption({ label: 'MTP layer' });
    await expect(page.getByLabel('Custom DFlash drafter')).toHaveCount(0);
    await expect(main).toContainText('No unsaved changes');
  });

  test('the MTP drafter lists off, the folders found, and another folder', async ({ page }) => {
    await go(page, '#/configure/qwen38-flash-next?setting=XEN_MTP');
    const main = page.locator('main');
    const list = page.getByRole('combobox', { name: 'MTP drafter' });
    await expect(list.getByRole('option')).toHaveText([
      'off',
      'qwen38-flash-next-mtp · 0.6 GiB',
      'Another folder…',
    ]);
    await expect(list).toHaveValue('1');
    await list.selectOption({ label: 'off' });
    await expect(main).toContainText(/[1-9] unsaved change/);
    await list.selectOption({ label: 'Another folder…' });
    await page.getByLabel('Custom MTP drafter').fill('/data/my-mtp');
    await expect(list).toHaveValue('other');
    await list.selectOption({ label: 'qwen38-flash-next-mtp · 0.6 GiB' });
    await expect(page.getByLabel('Custom MTP drafter')).toHaveCount(0);
    await expect(main).toContainText('No unsaved changes');
  });

  test('the power cap is off until someone sets one', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_POWER_CAP_W');
    const main = page.locator('main');
    await expect(main).toContainText('off, cards as they are');
    await expect(page.getByLabel('Custom Power cap, W')).toHaveValue('');
    await page.getByLabel('Custom Power cap, W').fill('175');
    await expect(main).toContainText('Power cap off, cards as they are → 175 W');
    await page.getByLabel('Custom Power cap, W').fill('5');
    await expect(main).toContainText('5 is below the smallest value, 50.');
  });

  test('the prefix cache takes a custom size', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_PREFIX_CACHE');
    const main = page.locator('main');
    const field = page.getByLabel('Custom Prefix cache, GiB');
    await field.fill('36');
    await expect(main).toContainText('Prefix cache on, 24 GiB host RAM → on, 36 GiB host RAM');
    await expect(main).toContainText('host RAM pinned 38.4 GiB of 118 GiB free');
    await expect(main).toContainText('--prefix-cache 36');
    await field.fill('500');
    await expect(main).toContainText('the prefix cache needs 502.4 GiB of host RAM, 118.0 GiB is free');
    await expect(page.getByRole('button', { name: 'Save and restart' })).toBeDisabled();
    await field.fill('lots');
    await expect(main).toContainText('"lots" is not a number. Enter a number, or off.');
    await page.getByRole('button', { name: 'off', exact: true }).click();
    await expect(field).toHaveValue('');
    await expect(main).toContainText('on, 24 GiB host RAM → off');
  });

  test('edits survive visiting another screen', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_SLOTS');
    await page.getByRole('button', { name: '8', exact: true }).click();
    await page.locator('nav[aria-label="Console"]').getByRole('link', { name: 'Serve' }).click();
    await expect(page.locator('header').first()).toContainText('Balanced + 1 change');
    await page.locator('nav[aria-label="Console"]').getByRole('link', { name: 'Configure' }).click();
    await expect(page.locator('main')).toContainText('Streams at once 16 → 8');
  });

  test('settings the model does not read are hidden, and shown greyed on request', async ({ page }) => {
    await go(page, '#/configure');
    await expect(page.getByRole('button', { name: /^Draft tree/ })).toHaveCount(0);
    const speculative = page.getByRole('group', { name: 'Speculative decoding' });
    await speculative.getByRole('button', { name: /^Speculative decoding/ }).click();
    await expect(speculative).toContainText('2 more this model does not read');
    await speculative.getByRole('button', { name: 'Show' }).click();
    await page.getByRole('button', { name: /^Draft tree/ }).click();
    await expect(page.locator('main')).toContainText('Flash-Next drafts chains with its MTP layer');
  });

  test('moves through the list with the arrow keys', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_SLOTS');
    await page.getByRole('button', { name: /^Streams at once/ }).focus();
    await page.keyboard.press('ArrowDown');
    await expect(page.getByRole('heading', { name: 'Max context' })).toBeVisible();
    await expect(page.getByRole('button', { name: /^Max context/ })).toBeFocused();
  });
});

test.describe('Configure, the category cards', () => {
  const card = (page: Page, name: string) => page.getByRole('group', { name, exact: true });

  test('cards start folded; a heading, a search or a link unfolds one', async ({ page }) => {
    await go(page, '#/configure');
    const capacity = card(page, 'Capacity and memory');
    const fold = capacity.getByRole('button', { name: /^Capacity and memory/ });
    await expect(fold).toHaveAttribute('aria-expanded', 'false');
    await expect(page.getByRole('button', { name: /^Streams at once/ })).toHaveCount(0);
    await fold.click();
    await expect(fold).toHaveAttribute('aria-expanded', 'true');
    await expect(capacity.getByRole('button', { name: /^Streams at once/ })).toBeVisible();
    await fold.click();
    await expect(page.getByRole('button', { name: /^Streams at once/ })).toHaveCount(0);
    await page.getByLabel('Find a setting').fill('prefix cache');
    await expect(
      card(page, 'Prompt processing and cache').getByRole('button', { name: /^Prefix cache/ }),
    ).toBeVisible();
    await go(page, '#/configure?setting=XEN_QUEUE_LIMIT');
    await expect(card(page, 'Queue').getByRole('button', { name: /^Queue$/ })).toHaveAttribute(
      'aria-expanded',
      'true',
    );
  });

  test('another model keeps the page where it was', async ({ page }) => {
    await go(page, '#/configure');
    await page.getByRole('button', { name: 'Unfold all' }).click();
    // Not so far that the model bar leaves the window: a click on it would scroll it back into view.
    await page.evaluate(() => window.scrollTo(0, 100));
    const head = page.getByRole('heading', { name: 'Configure', level: 1 });
    const top = await head.evaluate((e) => e.getBoundingClientRect().top);
    await page.getByRole('button', { name: /^qwen38-27b-swift15/ }).click();
    await expect(page.locator('main')).toContainText('Saved in models/qwen38-27b-swift15.env');
    expect(await page.evaluate(() => window.scrollY)).toBe(100);
    expect(Math.abs((await head.evaluate((e) => e.getBoundingClientRect().top)) - top)).toBeLessThan(2);
  });
  // Where a box is on the page, not in the window: the same while the page scrolls to the selected setting.
  const place = (l: Locator) =>
    l.evaluate((e) => {
      const b = e.getBoundingClientRect();
      return { top: b.top + window.scrollY, bottom: b.bottom + window.scrollY, width: b.width };
    });

  test('one card per category, two side by side, the selected setting full width under its row', async ({
    page,
  }) => {
    await go(page, '#/configure?setting=XEN_SLOTS');
    for (const name of ['Model and network', 'Capacity and memory', 'Speculative decoding', 'Queue'])
      await expect(card(page, name)).toBeVisible();
    const net = await place(card(page, 'Model and network'));
    const capacity = await place(card(page, 'Capacity and memory'));
    expect(Math.abs(net.top - capacity.top)).toBeLessThan(2);
    const editor = await place(page.getByRole('region', { name: 'Streams at once' }));
    expect(editor.top).toBeGreaterThan(capacity.bottom);
    expect(editor.width).toBeGreaterThan(capacity.width * 1.9);
    // The rest of the categories follow it.
    expect((await place(card(page, 'Speculative decoding'))).top).toBeGreaterThan(editor.bottom);
    await expect(
      card(page, 'Capacity and memory').getByRole('button', { name: /^Streams at once/ }),
    ).toHaveAttribute('aria-current', 'true');

    await page.setViewportSize({ width: 900, height: 1000 });
    await expect
      .poll(async () => (await place(card(page, 'Capacity and memory'))).top)
      .toBeGreaterThan((await place(card(page, 'Model and network'))).bottom);
  });

  test('a card counts its changed settings and its problems', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_SLOTS');
    await page.getByRole('button', { name: '8', exact: true }).click();
    await expect(card(page, 'Capacity and memory')).toContainText('1 changed');
    await page.getByRole('button', { name: /^Max context/ }).click();
    await page.getByRole('button', { name: '1,048,576', exact: true }).click();
    await expect(card(page, 'Capacity and memory')).toContainText('2 changed · 1 problem');
  });

  test('the find field filters every card', async ({ page }) => {
    await go(page, '#/configure');
    const find = page.getByLabel('Find a setting');
    await find.fill('prefix cache');
    await expect(card(page, 'Prompt processing and cache')).toBeVisible();
    await expect(card(page, 'Capacity and memory')).toHaveCount(0);
    await find.fill('zzz');
    await expect(page.locator('main')).toContainText('No setting matches "zzz".');
    await expect(page.locator('main .grid > *')).toHaveCount(0);
  });

  test('categories the model reads nothing of fold into one line', async ({ page }) => {
    await go(page, '#/configure');
    const main = page.locator('main');
    await expect(main).toContainText('Not read by this model: Adapters (1) · Show');
    await expect(card(page, 'Adapters')).toHaveCount(0);
    await page.getByRole('button', { name: 'Show', exact: true }).last().click();
    await expect(card(page, 'Adapters')).toContainText('1 setting');
    await card(page, 'Adapters')
      .getByRole('button', { name: /^Adapters/ })
      .click();
    await expect(card(page, 'Adapters')).toContainText('This model does not read these');
    await card(page, 'Adapters')
      .getByRole('button', { name: /^Adapter\b/ })
      .click();
    await expect(main).toContainText('this model has no adapter support');
  });

  test('a link to a setting the model does not read opens its card and shows it', async ({ page }) => {
    await go(page, '#/configure?setting=XEN_DRAFTER_TREE');
    await expect(page.getByRole('heading', { name: 'Draft tree', exact: true })).toBeInViewport();
    await expect(
      card(page, 'Speculative decoding').getByRole('button', { name: /^Draft tree/ }),
    ).toHaveAttribute('aria-current', 'true');
  });

  test('the command wraps inside the memory plan card', async ({ page }) => {
    for (const width of [1500, 800]) {
      await page.setViewportSize({ width, height: 1000 });
      await go(page, '#/configure?setting=XEN_SLOTS');
      const plan = page.getByRole('region', { name: 'Memory plan' });
      const code = plan.locator('code');
      await expect(code).toContainText('--prefill-chunk');
      const [box, inner] = await Promise.all([plan.boundingBox(), code.boundingBox()]);
      expect((inner?.x ?? 0) + (inner?.width ?? 0)).toBeLessThanOrEqual((box?.x ?? 0) + (box?.width ?? 0));
      expect(await code.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(0);
    }
  });
});

test.describe('Configure, plans the server refuses', () => {
  test('a refused value is a plan that will not load, with the way to its setting', async ({ page }) => {
    await go(page, '#/configure/qwen38-27b-swift15?setting=XEN_DRAFTER');
    await page.getByRole('button', { name: 'MTP', exact: true }).click();
    const plan = page.getByRole('region', { name: 'Memory plan' });
    await expect(plan).toContainText('× Will not load');
    await expect(page.getByRole('region', { name: 'Drafter' })).toContainText(
      'Will not load: --drafter MTP: this checkpoint has no MTP layer',
    );
    await expect(page.getByRole('button', { name: 'Save and launch' })).toBeDisabled();
    await page.getByRole('button', { name: /^Capacity and memory/ }).click();
    await page.getByRole('button', { name: /^Streams at once/ }).click();
    await expect(plan).toContainText('Will not load: --drafter MTP: this checkpoint has no MTP layer');
    await expect(plan.locator('code')).toHaveCount(0);
    await plan.getByRole('button', { name: 'Go to setting' }).click();
    await expect(page.getByRole('heading', { name: 'Drafter', exact: true })).toBeVisible();
  });

  test('a model the engine cannot serve says why instead of planning', async ({ page }) => {
    await go(page, '#/configure/llava-next-13b');
    const plan = page.getByRole('region', { name: 'Memory plan' });
    await expect(plan).toContainText('The engine cannot serve this model');
    await expect(plan).toContainText('the engine cannot serve the llava architecture');
    await expect(page.getByRole('button', { name: 'Launch', exact: true })).toBeDisabled();
  });
});

test.describe('Presets', () => {
  test('apply stages a part, names it, and undo takes it back', async ({ page }) => {
    await go(page, '#/presets/qwen38-flash-next?id=bench:151');
    const main = page.locator('main');
    await expect(main).toContainText('Measured here, against Balanced (run 150)');
    await expect(main).toContainText('Measured +6% at 1 stream, −2% at 16');
    await page.getByLabel('Apply Streams at once').uncheck();
    await page.getByRole('button', { name: 'Apply 2 changes' }).click();
    await expect(main).toContainText('Applied 2 changes to qwen38-flash-next');
    await expect(page.getByRole('button', { name: 'Applied' })).toBeDisabled();
    const top = page.locator('header').first();
    await expect(top).toContainText('Restart pending');
    await expect(top).toContainText('Preset: Run 151, 2 of 3 changes');
    await page.getByRole('button', { name: 'Undo' }).click();
    await expect(main).toContainText('Undone');
    await expect(top).toContainText('Preset: Balanced');
    await expect(page.getByRole('status', { name: 'Server: Serving' })).toBeVisible();
  });

  test('restart now serves with the applied preset', async ({ page }) => {
    await go(page, '#/presets/qwen38-flash-next?id=bench:148');
    await page.getByRole('button', { name: 'Apply 1 change' }).click();
    await page.getByRole('button', { name: 'Restart now' }).click();
    await expect(page.locator('main')).toContainText('Serving with Run 148', { timeout: 10_000 });
    await expect(page.getByRole('button', { name: 'Undo' })).toHaveCount(0);
  });

  test('a file from other cards maps renamed keys, and lists what it skips', async ({ page }) => {
    await go(page, '#/presets/qwen38-flash-next?id=import:0412');
    const main = page.locator('main');
    await expect(main).toContainText('Measured on 2 × Arc Pro B60, not here');
    await expect(main).toContainText('Renamed keys mapped: XEN_BATCH → XEN_SLOTS.');
    await expect(main).toContainText('Changes output: KV precision int8-v4.');
    await expect(main).toContainText('XEN_DRAFTER_TREE: Flash-Next drafts chains with its MTP layer');
    await expect(main).toContainText('XEN_USE_GRAPH: no longer read');
    await expect(page.getByRole('button', { name: 'Benchmark here' })).toBeVisible();
  });

  test('imports, files under the named model, and explains unusable files', async ({ page }) => {
    await go(page, '#/presets');
    const input = page.locator('input[type=file]');
    await input.setInputFiles(file('broken.json', '{'));
    await expect(page.locator('main')).toContainText('broken.json is not valid JSON');
    await input.setInputFiles(file('old-setup.json', { model: 'qwen38-flash-next' }));
    await expect(page.locator('main')).toContainText('old-setup.json has no "settings" object');
    await input.setInputFiles(
      file('b.json', { model: 'qwen38-27b-swift15', settings: { XEN_SLOTS: 2, XEN_MAX_CONTEXT: 524288 } }),
    );
    await expect(page.locator('main')).toContainText('Filed under qwen38-27b-swift15');
    await expect(page).toHaveURL(/presets\/qwen38-27b-swift15/);
    await expect(page.locator('main')).toContainText('524,288 is more than this model supports (262,144).');
    await expect(page.getByLabel('Apply Max context')).toBeDisabled();
    await input.setInputFiles(file('c.json', { model: 'other-model', settings: { XEN_SLOTS: 2 } }));
    await expect(page.locator('main')).toContainText('Made for other-model, which is not on this machine');
    await expect(page.getByRole('button', { name: 'Apply', exact: true })).toBeDisabled();
  });

  test('exports the format it imports', async ({ page }) => {
    await go(page, '#/presets/qwen38-flash-next?id=bench:151');
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: 'Export .json' }).click(),
    ]);
    expect(download.suggestedFilename()).toBe('run-151-mtp-depth-2.preset.json');
    const json = JSON.parse(readFileSync(await download.path(), 'utf8')) as Record<string, unknown>;
    expect(json.format).toBe('xenithium.preset/1');
    expect(json.settings).toMatchObject({ XEN_MTP_DEPTH: '2' });
  });

  test('copies, renames and deletes; built-in ones are only copied or hidden', async ({ page }) => {
    await go(page, '#/presets');
    await page.getByRole('button', { name: /^Exact/ }).click();
    await expect(page.getByRole('button', { name: 'Delete' })).toHaveCount(0);
    await page.getByRole('button', { name: 'Save a copy' }).click();
    await page.getByLabel('Preset name').fill('Mine');
    await page.getByRole('dialog').getByRole('button', { name: 'Save a copy' }).click();
    await expect(page.locator('main')).toContainText('Saved a copy as "Mine"');
    await page.getByRole('button', { name: 'Rename' }).click();
    await page.getByLabel('Preset name').fill('Mine 2');
    await page.getByRole('dialog').getByRole('button', { name: 'Rename' }).click();
    await expect(page.getByRole('heading', { name: 'Mine 2' })).toBeVisible();
    await page.getByRole('button', { name: 'Delete' }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Delete' }).click();
    await expect(page.locator('main')).toContainText('Deleted "Mine 2"');
    await page.getByRole('button', { name: /^Exact/ }).click();
    await page.getByRole('button', { name: 'Hide' }).click();
    await expect(page.getByRole('button', { name: /^Exact/ })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Show 1 hidden preset' })).toBeVisible();
  });
});
