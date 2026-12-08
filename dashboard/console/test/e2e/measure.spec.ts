import type { Page } from '@playwright/test';
import { expect, go, test } from './helpers.ts';

test.describe('Power and cost', () => {
  test('shows today, the three prices and what it covers', async ({ page }) => {
    await go(page, '#/power');
    const main = page.locator('main');
    await expect(main).toContainText('On track');
    await expect(main).toContainText('4 boards 535 W · ~ host 120 W');
    await expect(main).toContainText('since 00:00, boards + host');
    await expect(main).toContainText('$0.0056');
    await expect(main).toContainText('$0.00012');
    await expect(main).toContainText('$0.043');
    await expect(main).toContainText('~ prefill');
    await expect(main).not.toContainText(/\btotal\b/i);
  });

  test('a new price recalculates, and a wrong one is named', async ({ page }) => {
    await go(page, '#/power');
    const price = page.getByLabel('Price per kWh');
    await price.fill('0.30');
    await price.blur();
    await expect(page.locator('main')).toContainText('$2.06');
    await expect(page.locator('main')).toContainText('over the $2.00 budget');
    await price.fill('cheap');
    await price.blur();
    await expect(page.locator('main')).toContainText('That is not an amount');
  });

  test('leaving the host out changes what the numbers cover', async ({ page }) => {
    await go(page, '#/power');
    await page.getByLabel(/Include host/).uncheck();
    await expect(page.locator('main')).toContainText('since 00:00, boards');
    await expect(page.locator('main')).not.toContainText('boards + host');
  });

  test('works out cost from token prices only when chosen and complete', async ({ page }) => {
    await go(page, '#/power');
    const main = page.locator('main');
    const top = page.locator('header').first();
    await expect(main).not.toContainText('Your token prices');
    await page.getByLabel('Work out cost from my token prices').check();
    await expect(main).toContainText('Enter the input and output prices to use them');
    await expect(top).toContainText('$1.03 today');

    const prices = page.getByRole('region', { name: 'Token prices' });
    await prices.getByLabel('Input', { exact: true }).fill('0.50');
    await prices.getByLabel('Input', { exact: true }).blur();
    await prices.getByLabel('Output').fill('a lot');
    await prices.getByLabel('Output').blur();
    await expect(prices).toContainText('Enter a number');
    await prices.getByLabel('Output').fill('2');
    await prices.getByLabel('Output').blur();
    // 19.4M and 36.1M at $0.50 (no cached price yet), 12.0M at $2
    await expect(top).toContainText('$51.68 today');
    await prices.getByLabel('Input, cached').fill('0.05');
    await prices.getByLabel('Input, cached').blur();
    await expect(top).toContainText('$35.44 today');
    await expect(main).toContainText('at your token prices · electricity $1.03');
    await expect(main).toContainText('$1.03 of $2.00 electricity');
    await expect(main).toContainText('On track');
    await expect(main).toContainText("from each reply's usage × your token prices");
    await expect(page.getByRole('columnheader', { name: 'Electricity', exact: true })).toBeVisible();

    await page.getByLabel('Work out cost from my token prices').uncheck();
    await expect(top).toContainText('$1.03 today');
    await expect(main).not.toContainText('Your token prices');
    // Switching back keeps the prices.
    await page.getByLabel('Work out cost from my token prices').check();
    await expect(top).toContainText('$35.44 today');
  });

  test('reads single quarter hours by keyboard, and switches to the last hour', async ({ page }) => {
    await go(page, '#/power');
    const chart = page.getByRole('img', { name: /Power through the day/ });
    await chart.focus();
    await page.keyboard.press('ArrowRight');
    await expect(page.locator('main')).toContainText('per kWh');
    await page.getByRole('button', { name: 'Last hour' }).click();
    await expect(page.getByRole('img', { name: /Power over the last hour/ })).toBeVisible();
  });

  test('the calendar shows what each day cost, and opens one', async ({ page }) => {
    await go(page, '#/power');
    await page.getByRole('link', { name: 'Calendar' }).click();
    const main = page.locator('main');
    const cal = page.getByRole('region', { name: 'Cost by day' });
    await expect(cal.getByRole('heading')).toHaveText('November 2026');
    await expect(main).toContainText('Cost this month');
    await expect(main).toContainText('finished days only');
    const today = cal.getByRole('button', {
      name: /Tuesday, November 24, today so far, \$1\.03 ?, 6\.88 kWh/,
    });
    await expect(today).toBeVisible();
    // The sum on top is the sum of the days.
    const costs = await cal.locator('button.day .cost').allInnerTexts();
    const sum = costs.reduce((n, t) => n + Number(t.replace('$', '')), 0);
    const total = await main
      .getByRole('group', { name: /Cost this month/ })
      .locator('.v')
      .innerText();
    expect(Math.abs(sum - Number(total.replace('$', '')))).toBeLessThan(0.15);

    await cal.getByRole('button', { name: /Wednesday, November 18/ }).click();
    await expect(page).toHaveURL(/#\/power\/calendar\?day=2026-11-18$/);
    const day = page.getByRole('region', { name: 'Wednesday, November 18' });
    await expect(day).toContainText('agent-runner');
    await expect(day.getByRole('img', { name: /Power through Wednesday/ })).toBeVisible();
    await page.reload();
    await expect(day).toContainText('agent-runner');
    await day.getByRole('button', { name: 'Close day' }).click();
    await expect(day).toBeHidden();
  });

  test('the calendar moves by keyboard, over days without figures', async ({ page }) => {
    await go(page, '#/power/calendar?day=2026-11-10');
    const cal = page.getByRole('region', { name: 'Cost by day' });
    const at = (name: RegExp) => cal.getByRole('button', { name });
    await at(/November 10/).focus();
    // The 7th and 8th have no figures: the machine was off.
    await page.keyboard.press('ArrowLeft');
    await expect(at(/November 9/)).toBeFocused();
    await page.keyboard.press('ArrowLeft');
    await expect(at(/November 6/)).toBeFocused();
    await page.keyboard.press('ArrowDown');
    await expect(at(/November 13/)).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(page.getByRole('region', { name: 'Friday, November 13' })).toBeVisible();
    await at(/November 13/).focus();
    await page.keyboard.press('PageUp');
    await expect(cal.getByRole('heading')).toHaveText('October 2026');
    await page.keyboard.press('PageUp');
    await expect(cal.getByRole('heading')).toHaveText('September 2026');
    await expect(cal.getByRole('button', { name: 'Earlier month' })).toBeDisabled();
    await cal.getByRole('button', { name: 'This month' }).click();
    await expect(cal.getByRole('heading')).toHaveText('November 2026');
    await expect(cal.getByRole('button', { name: 'Later month' })).toBeDisabled();
  });

  test('the calendar follows the token prices, and says what the electricity was', async ({
    page,
    request,
  }) => {
    const tariff = (await (await request.get('/api/power/tariff')).json()) as Record<string, unknown>;
    await request.put('/api/power/tariff', {
      headers: { 'X-Xenithium-Console': '1' },
      data: { ...tariff, method: 'tokens', token_prices: { input: 0.5, input_cached: 0.05, output: 2 } },
    });
    await go(page, '#/power/calendar');
    await expect(page.locator('main')).toContainText(/at your token prices · electricity \$\d/);
    await expect(page.locator('main')).toContainText('priced at your token prices as they are now');
  });

  test('keeps the off-peak hours and shades them', async ({ page }) => {
    await go(page, '#/power');
    await page.getByRole('button', { name: /Currency, off-peak/ }).click();
    await page.getByLabel('From', { exact: true }).fill('22:00');
    await page.getByRole('button', { name: 'Save tariff' }).click();
    await page.getByLabel(/Off-peak price, 22:00 to 07:00/).check();
    await expect(page.locator('svg text', { hasText: 'off-peak' })).toHaveCount(2);
  });

  test.describe('a new machine', () => {
    test.use({ scenario: 'serving' });
    test('has no budget, off-peak price or token prices until someone sets them', async ({ page }) => {
      await go(page, '#/power');
      await expect(page.getByRole('textbox', { name: 'Daily budget' })).toHaveValue('');
      await expect(page.locator('main')).toContainText('no budget set');
      await expect(page.locator('main')).not.toContainText('On track');
      await expect(page.getByLabel(/Off-peak price/)).not.toBeChecked();
      await expect(page.getByLabel('Work out cost from my token prices')).not.toBeChecked();
    });
  });

  test.describe('over budget', () => {
    test.use({ scenario: 'over-budget' });
    test('the calendar marks the days over the budget', async ({ page }) => {
      await go(page, '#/power/calendar');
      const cal = page.getByRole('region', { name: 'Cost by day' });
      await expect(cal.getByRole('button', { name: /November 18.*over the budget/ })).toContainText(
        'over budget',
      );
      await expect(page.locator('main')).toContainText(/\d+ days?\s*of 22 days, \$1\.50 each/);
      await expect(cal.getByRole('button', { name: /November 22/ })).not.toContainText('over budget');
    });

    test('only alerts, and offers the setting', async ({ page }) => {
      await go(page, '#/power');
      await expect(page.locator('main')).toContainText('serving continues either way');
      await expect(page.getByRole('link', { name: 'Open Power cap' })).toBeVisible();
      await page.getByRole('link', { name: 'Open Streams at once' }).click();
      await expect(page.getByRole('heading', { name: 'Streams at once' })).toBeVisible();
    });
  });
});

test.describe('Benchmarks', () => {
  test('compares two fair runs and gives a verdict', async ({ page }) => {
    await go(page, '#/benchmarks');
    const main = page.locator('main');
    await expect(main).toContainText('A · run 150 Balanced vs B · run 151');
    await expect(main).toContainText('XEN_MTP_DEPTH 3 → 2');
    await expect(main).toContainText('nothing else');
    await expect(main).toContainText('B is faster for up to 8 streams and 2% slower at 16.');
    await expect(main).toContainText('Accepted drafts per step');
  });

  test('never calls a run faster across corpora', async ({ page }) => {
    await go(page, '#/benchmarks?runs=150,146');
    const main = page.locator('main');
    await expect(main).toContainText('Not comparable: different corpora');
    await expect(main).toContainText('(not comparable)');
    await expect(main).toContainText('No verdict');
    await expect(main).not.toContainText(/is faster|is slower/);
  });

  test('never calls a run faster across machines', async ({ page }) => {
    await go(page, '#/benchmarks?runs=150,412');
    await expect(page.locator('main')).toContainText('Not comparable: different machines');
  });

  const tabs = (page: Page) => page.getByRole('navigation', { name: 'Benchmarks views' });

  test('runs one from the Run tab, shows its phases and lists it', async ({ page }) => {
    await go(page, '#/benchmarks');
    await tabs(page).getByRole('link', { name: 'Run' }).click();
    await expect(page).toHaveURL(/#\/benchmarks\/qwen38-flash-next\?tab=run/);
    const run = page.getByRole('region', { name: 'Run a benchmark' });
    await expect(run.getByRole('radio', { name: /^Quick/ })).toBeChecked();
    await expect(run).toContainText(/~\s6 min/);
    await expect(run).toContainText('Serving stops while it runs, and starts again afterwards.');
    await run.getByRole('button', { name: 'Run benchmark' }).click();
    // The run's progress and its result are on Results.
    await expect(tabs(page).getByRole('link', { name: 'Results' })).toHaveAttribute('aria-current', 'page');
    await expect(page.locator('main')).toContainText('Run 152');
    await expect(page.locator('main')).toContainText(/Concurrency sweep|Prefill by depth/);
    await expect(page.getByLabel('Compare run 152')).toBeVisible({ timeout: 10_000 });
  });

  test('makes, edits, copies, runs and deletes a benchmark preset', async ({ page }) => {
    await go(page, '#/benchmarks?tab=presets');
    const list = page.getByRole('region', { name: 'Benchmark presets' });
    await list.getByRole('button', { name: 'New benchmark preset' }).click();
    const editor = page.getByRole('region', { name: 'New benchmark preset' });
    await editor.getByRole('button', { name: 'Save benchmark preset' }).click();
    await expect(editor).toContainText('Enter a name.');

    await editor.getByLabel('Name').fill('Long agents');
    await editor.getByLabel('Streams at once').fill('1, 8, two');
    await editor.getByLabel('Streams at once').blur();
    await expect(editor).toContainText('Enter numbers separated by commas');
    await editor.getByLabel('Streams at once').fill('1, 8');
    await editor
      .getByRole('group', { name: 'Common stream counts' })
      .getByRole('button', { name: '32' })
      .click();
    await expect(editor.getByLabel('Streams at once')).toHaveValue('1, 8, 32');
    await editor.getByLabel('Prompt, tokens').fill('32K');
    await editor.getByLabel('Reply, tokens').fill('512');
    await editor.getByLabel('Context depths, tokens').fill('2M');
    await editor.getByLabel('Context depths, tokens').blur();
    await expect(editor).toContainText('2,097,152 is more than this model supports (1,048,576).');
    await editor.getByLabel('Context depths, tokens').fill('');
    await expect(editor).toContainText('Measures: decode, concurrency sweep.');
    await expect(editor).toContainText(/Takes ~/);
    await editor.getByRole('button', { name: 'Save benchmark preset' }).click();

    const shown = page.getByRole('region', { name: 'Long agents' });
    await expect(shown).toContainText('1 to 32 streams · 32K prompts, 512-token replies');
    await expect(list.getByRole('button', { name: /^Long agents/ })).toHaveAttribute('aria-current', 'true');

    await shown.getByRole('button', { name: 'Edit' }).click();
    const editing = page.getByRole('region', { name: 'Edit benchmark preset' });
    await editing.getByLabel('Repeats').fill('2');
    await editing.getByRole('button', { name: 'Save benchmark preset' }).click();
    await expect(shown).toContainText('2 repeats');

    await shown.getByRole('button', { name: 'Copy', exact: true }).click();
    await editor.getByLabel('Name').fill('Long agents');
    await editor.getByRole('button', { name: 'Save benchmark preset' }).click();
    await expect(editor).toContainText('A benchmark preset named "Long agents" exists.');
    await editor.getByRole('button', { name: 'Cancel' }).click();

    await shown.getByRole('link', { name: 'Run with it' }).click();
    const run = page.getByRole('region', { name: 'Run a benchmark' });
    await expect(run.getByRole('radio', { name: /^Long agents/ })).toBeChecked();
    await expect(run).toContainText('32 streams, 16 slots');
    await run.getByRole('button', { name: 'Run benchmark' }).click();
    await expect(page.getByLabel('Compare run 152')).toBeVisible({ timeout: 10_000 });
    await expect(page.locator('main')).toContainText('Long agents');

    // Measured with other lengths than the runs before it: no verdict.
    await page.getByLabel('Compare run 151').uncheck();
    await page.getByLabel('Compare run 152').check();
    await expect(page.locator('main')).toContainText('Not comparable: different prompt or reply lengths');
    await expect(page.locator('main')).toContainText('No verdict');

    await tabs(page).getByRole('link', { name: 'Presets' }).click();
    await list.getByRole('button', { name: /^Long agents/ }).click();
    await shown.getByRole('button', { name: 'Delete' }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Delete' }).click();
    await expect(list.getByRole('button', { name: /^Long agents/ })).toHaveCount(0);
  });

  test('makes, edits, runs and deletes a preset of chosen scenarios', async ({ page }) => {
    await go(page, '#/benchmarks?tab=presets');
    const list = page.getByRole('region', { name: 'Benchmark presets' });
    await list.getByRole('button', { name: 'New benchmark preset' }).click();
    const editor = page.getByRole('region', { name: 'New benchmark preset' });
    await editor.getByLabel('Name').fill('Long context check');

    // The simple fields become the steps they run.
    await editor.getByRole('button', { name: 'Scenarios', exact: true }).click();
    const steps = page.getByRole('list', { name: 'Scenarios, in the order they run' });
    await expect(steps.getByRole('listitem')).toHaveCount(4);
    await expect(
      steps.getByRole('listitem', { name: 'Step 2: concurrency' }).getByLabel('levels', { exact: true }),
    ).toHaveValue('1,2,4,8,16');

    // A suite copies its steps and the parameters it changes.
    await editor.getByLabel('Start from').selectOption('suite:long');
    await expect(steps.getByRole('listitem')).toHaveCount(4);
    await expect(editor).toContainText(/Takes ~\s?\d+ min and the time of needle, turns \(not estimated\)\./);
    const prefill = steps.getByRole('listitem', { name: 'Step 1: prefill' });
    await expect(prefill).toContainText('Prompt processing by depth');
    await expect(prefill.getByLabel('depths', { exact: true })).toHaveValue('32000,64000,128000,250000');
    await expect(prefill.getByLabel('runs', { exact: true })).toHaveAttribute('placeholder', '2');
    await prefill.getByLabel('runs', { exact: true }).fill('two');
    await expect(prefill).toContainText('Enter a whole number of 0 or more, for example 2.');
    await prefill.getByLabel('runs', { exact: true }).fill('1');

    // Move, remove and add steps.
    await editor.getByRole('button', { name: 'Move step 3 up' }).click();
    await expect(steps.getByRole('listitem').nth(1)).toHaveAccessibleName('Step 2: needle');
    await editor.getByRole('button', { name: 'Remove step 4' }).click();
    await editor.getByRole('button', { name: 'Add a scenario' }).click();
    await editor
      .getByRole('list', { name: 'Scenarios of the bench' })
      .getByRole('button', { name: /^Answer quality/ })
      .click();
    await expect(steps.getByRole('listitem')).toHaveCount(4);
    await expect(steps.getByRole('listitem').nth(3)).toHaveAccessibleName('Step 4: quality');
    await expect(editor).toContainText('the time of needle, quality (not estimated)');
    await editor.getByRole('button', { name: 'Save benchmark preset' }).click();

    const shown = page.getByRole('region', { name: 'Long context check' });
    await expect(shown).toContainText(
      "4 scenarios: prefill, needle, deep-decode, quality · the bench's own prompts",
    );

    // It opens on its steps; the simple form stays a click away.
    await shown.getByRole('button', { name: 'Edit' }).click();
    const editing = page.getByRole('region', { name: 'Edit benchmark preset' });
    await expect(editing.getByRole('button', { name: 'Scenarios', exact: true })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(prefill.getByLabel('runs', { exact: true })).toHaveValue('1');
    await editing.getByRole('button', { name: 'Remove step 4' }).click();
    await editing.getByRole('button', { name: 'Save benchmark preset' }).click();
    await expect(shown).toContainText('3 scenarios: prefill, needle, deep-decode');

    await shown.getByRole('link', { name: 'Run with it' }).click();
    await page
      .getByRole('region', { name: 'Run a benchmark' })
      .getByRole('button', { name: 'Run benchmark' })
      .click();
    await expect(page.getByLabel('Compare run 152')).toBeVisible({ timeout: 10_000 });
    await expect(page.locator('main')).toContainText('Long context check: prefill, needle, deep-decode');

    await tabs(page).getByRole('link', { name: 'Presets' }).click();
    await list.getByRole('button', { name: /^Long context check/ }).click();
    await shown.getByRole('button', { name: 'Delete' }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Delete' }).click();
    await expect(list.getByRole('button', { name: /^Long context check/ })).toHaveCount(0);
  });

  test('warns when chosen scenarios hold more streams than the settings serve', async ({ page }) => {
    await go(page, '#/benchmarks?tab=presets');
    await page
      .getByRole('region', { name: 'Benchmark presets' })
      .getByRole('button', { name: 'New benchmark preset' })
      .click();
    const editor = page.getByRole('region', { name: 'New benchmark preset' });
    await editor.getByLabel('Name').fill('Many streams');
    await editor.getByRole('button', { name: 'Scenarios', exact: true }).click();
    const sweep = editor
      .getByRole('list', { name: 'Scenarios, in the order they run' })
      .getByRole('listitem', { name: 'Step 2: concurrency' });
    await sweep.getByLabel('levels', { exact: true }).fill('1, 2.5');
    await expect(sweep).toContainText('Enter whole numbers of 0 or more separated by commas');
    await sweep.getByLabel('levels', { exact: true }).fill('1, 8, 32');
    await editor.getByRole('button', { name: 'Save benchmark preset' }).click();

    await page
      .getByRole('region', { name: 'Many streams' })
      .getByRole('link', { name: 'Run with it' })
      .click();
    const run = page.getByRole('region', { name: 'Run a benchmark' });
    await expect(run.getByRole('radio', { name: /^Many streams/ })).toBeChecked();
    await expect(run).toContainText('32 streams, 16 slots');
    await run.getByRole('radio', { name: /^Quick/ }).check();
    await expect(run).not.toContainText('32 streams, 16 slots');
  });

  test('a built-in benchmark preset is copied, not changed', async ({ page }) => {
    await go(page, '#/benchmarks?tab=presets');
    const shown = page.getByRole('region', { name: 'Quick' });
    await expect(shown.getByRole('button', { name: 'Edit', exact: true })).toHaveCount(0);
    await expect(shown.getByRole('button', { name: 'Delete' })).toHaveCount(0);
    await shown.getByRole('button', { name: 'Copy and edit' }).click();
    const editor = page.getByRole('region', { name: 'New benchmark preset' });
    await expect(editor.getByLabel('Name')).toHaveValue('Quick (copy)');
    await editor.getByRole('button', { name: 'Cancel' }).click();
    await expect(shown).toBeVisible();
  });

  test("apply goes through the preset manager's checks", async ({ page }) => {
    await go(page, '#/benchmarks');
    await page.getByRole('button', { name: "Apply B's settings" }).click();
    await expect(page).toHaveURL(/presets\/qwen38-flash-next\?id=bench%3A151/);
    await expect(page.getByRole('heading', { name: 'Run 151 · MTP depth 2' })).toBeVisible();
    await expect(page.locator('header').first()).toContainText('Preset: Balanced');
  });

  test.describe('without runs', () => {
    test.use({ scenario: 'empty' });
    test('offers the action that fills it', async ({ page }) => {
      await go(page, '#/benchmarks');
      await expect(page.locator('main')).toContainText(
        'No runs for this model yet. A quick run takes about 6 minutes.',
      );
      await expect(page.getByRole('link', { name: 'Run quick benchmark' })).toBeVisible();
    });
  });
});

test.describe('Lab', () => {
  test('ends in a verdict and stages the candidate in Configure', async ({ page }) => {
    await go(page, '#/lab');
    const main = page.locator('main');
    await expect(main).toContainText('Worth it for long contexts');
    await expect(main).toContainText('! changes output, within the limits');
    await page.getByRole('button', { name: 'See the changed test' }).click();
    await expect(page.getByRole('dialog')).toContainText('matches line 1, 2 and 3');
    await page.getByRole('dialog').getByRole('button', { name: 'Close' }).click();
    await page.getByRole('button', { name: 'Apply to settings' }).click();
    await expect(main).toContainText('KV precision int8 → int8-v4');
    await expect(page.locator('header').first()).toContainText('Balanced + 1 change');
  });

  test('shows acceptance and identical output for a drafter experiment', async ({ page }) => {
    await go(page, '#/lab');
    await page.getByRole('button', { name: 'MTP draft depth: 3 → 2' }).click();
    const main = page.locator('main');
    await expect(main).toContainText('✓ Output identical: verified on 400 prompts');
    await expect(main).toContainText('Acceptance by draft position');
    await expect(main).toContainText('Step time');
  });

  test('a new experiment changes one thing', async ({ page }) => {
    await go(page, '#/lab');
    await page.getByRole('button', { name: 'New experiment' }).click();
    const dialog = page.getByRole('dialog');
    await dialog.getByLabel('What changes').selectOption('XEN_PREFILL_CHUNK');
    await expect(dialog.getByLabel('Baseline')).toHaveValue('4096');
    await dialog.getByLabel('Candidate').selectOption('8192');
    await dialog.getByRole('button', { name: 'Run experiment' }).click();
    await expect(page.locator('main')).toContainText('Experiment running');
    await expect(page.locator('main')).toContainText('XEN_PREFILL_CHUNK=8192', { timeout: 10_000 });
  });

  test.describe('without experiments', () => {
    test.use({ scenario: 'empty' });
    test('says what one does', async ({ page }) => {
      await go(page, '#/lab');
      await expect(page.locator('main')).toContainText('No experiment yet');
    });
  });
});

test.describe('Logs', () => {
  test('filters by level and text', async ({ page }) => {
    await go(page, '#/logs');
    const log = page.getByRole('log');
    await expect(log).toContainText('warm-up: done in 71 s');
    await page.getByLabel('Level').selectOption('problems');
    await expect(log).not.toContainText('warm-up');
    await expect(log).toContainText('pool 94%');
    await page.getByPlaceholder('Find in the log').fill('nothing like this');
    await expect(log).toContainText('No line matches');
  });
});
