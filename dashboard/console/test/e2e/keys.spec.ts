import AxeBuilder from '@axe-core/playwright';
import { expect, go, settled, test } from './helpers.ts';

test.describe('on this machine only', () => {
  test('a token can be made, turned on, used and turned off', async ({ page }) => {
    await go(page, '#/keys');
    const main = page.locator('main');
    await expect(main).toContainText('127.0.0.1:8800');
    await expect(main).toContainText('reachable from this machine only');
    await page.getByRole('radio', { name: /Ask for a token/ }).check();

    const field = page.getByLabel('Console token', { exact: true });
    await field.fill('short');
    await page.getByRole('button', { name: 'Turn the token on' }).click();
    await expect(main).toContainText('Use at least 16 characters.');

    await page.locator('fieldset').getByRole('button', { name: 'Generate' }).click();
    const token = await field.inputValue();
    expect(token).toMatch(/^[\w-]{43}$/);
    await page.getByRole('button', { name: 'Turn the token on' }).click();
    await expect(main).toContainText('The console asks for its token');
    await expect(main).toContainText('✓ token required');
    // Only a hash is kept: the field does not show it again.
    await expect(page.getByLabel('New console token')).toHaveValue('');

    await page.getByRole('button', { name: 'Sign out of this browser' }).click();
    await expect(page.locator('h1')).toHaveText('Sign in');
    await page.getByLabel('Console token').fill(token);
    await page.getByRole('button', { name: 'Sign in' }).click();
    await expect(page.locator('main h1')).toHaveText('Keys');

    await page.getByRole('radio', { name: /No token/ }).check();
    await page.getByRole('button', { name: 'Turn the token off' }).click();
    await expect(main).toContainText('Only programs on this machine reach it.');
    await page.reload();
    await expect(page.locator('main')).toContainText('no token');
  });
});

test.describe('on the network with a token', () => {
  test.use({ scenario: 'locked' });
  test('turning it off asks first and says what it opens', async ({ page }) => {
    await go(page, '#/keys');
    await page.getByLabel('Console token').fill('open-sesame');
    await page.getByRole('button', { name: 'Sign in' }).click();
    const main = page.locator('main');
    await expect(main).toContainText('reachable from the network');
    await page.getByRole('radio', { name: /No token/ }).check();
    await page.getByRole('button', { name: 'Turn the token off' }).click();
    const dialog = page.getByRole('dialog', { name: 'Turn the token off?' });
    await expect(dialog).toContainText('0.0.0.0:8800');
    await dialog.getByRole('button', { name: 'Keep the token' }).click();
    await expect(main).toContainText('✓ token required');
    await page.getByRole('button', { name: 'Turn the token off' }).click();
    await dialog.getByRole('button', { name: 'Turn it off' }).click();
    await expect(main).toContainText('Anyone who reaches 0.0.0.0:8800 can use this console');
  });

  test('changing it keeps this browser signed in', async ({ page }) => {
    await go(page, '#/keys');
    await page.getByLabel('Console token').fill('open-sesame');
    await page.getByRole('button', { name: 'Sign in' }).click();
    await page.getByLabel('New console token').fill('correct-horse-battery');
    await page.getByRole('button', { name: 'Change token' }).click();
    await expect(page.locator('main')).toContainText('Token changed');
    await page.reload();
    await expect(page.locator('main h1')).toHaveText('Keys');
  });
});

test.describe('on the network without a token', () => {
  test.use({ scenario: 'lan-open' });
  test('warns, and passes axe', async ({ page }) => {
    await go(page, '#/keys');
    await expect(page.locator('main')).toContainText('! no token');
    await expect(page.locator('main')).toContainText('Anyone who reaches 0.0.0.0:8800');
    await settled(page);
    const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
    expect(
      result.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(' | ')}`),
    ).toEqual([]);
  });
});

test.describe('decided by the environment', () => {
  test.use({ scenario: 'env-token' });
  test('shows it and cannot change it', async ({ page }) => {
    await go(page, '#/keys');
    await expect(page.locator('main')).toContainText('XEN_CONSOLE_TOKEN is set in the environment');
    await expect(page.getByRole('radio', { name: /No token/ })).toBeDisabled();
  });
});

test.describe('API keys of the server', () => {
  test('one is added with its own key, shown once, turned off and deleted', async ({ page }) => {
    await go(page, '#/keys');
    const main = page.locator('main');
    const card = page.getByRole('region', { name: 'API keys of the server' });
    await expect(card.getByRole('row', { name: /agent-runner/ })).toContainText('612');
    await card.getByRole('button', { name: 'Add a key' }).click();
    const dialog = page.getByRole('dialog', { name: 'Add an API key' });

    // Wrong ones are named.
    await dialog.getByLabel('Name').fill('agent-runner');
    await dialog.getByLabel('Key', { exact: true }).fill('short');
    await dialog.getByRole('button', { name: 'Add key' }).click();
    await expect(dialog).toContainText('Another key has this name.');
    await expect(dialog).toContainText('Use at least 16 characters.');

    await dialog.getByLabel('Name').fill('night-batch');
    await dialog.getByLabel('Key', { exact: true }).fill('my-own-secret-key-42');
    await dialog.getByRole('button', { name: 'Add key' }).click();
    await expect(dialog).toBeHidden();
    await expect(card).toContainText('Copy it now');
    await expect(card).toContainText('Authorization: Bearer my-own-secret-key-42');
    await card.getByRole('button', { name: 'Done' }).click();
    await expect(main).not.toContainText('my-own-secret-key-42');
    const row = card.getByRole('row', { name: /night-batch/ });
    await expect(row).toContainText('my-own-s…');
    await expect(row).toContainText('never');

    const on = row.getByRole('switch', { name: 'night-batch may use the server' });
    await on.click();
    await expect(on).not.toBeChecked();
    await page.reload();
    await expect(on).not.toBeChecked();

    await row.getByRole('button', { name: 'Delete key night-batch' }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Delete key' }).click();
    await expect(row).toHaveCount(0);
  });

  test('asking every client for one is confirmed, and the last one stays on', async ({ page }) => {
    await go(page, '#/keys');
    const card = page.getByRole('region', { name: 'API keys of the server' });
    const ask = card.getByRole('switch', { name: 'Ask every client for a key' });
    await ask.click();
    const dialog = page.getByRole('dialog', { name: 'Ask every client for a key?' });
    await dialog.getByRole('button', { name: 'Cancel' }).click();
    await expect(ask).not.toBeChecked();
    await ask.click();
    await dialog.getByRole('button', { name: 'Ask for a key' }).click();
    await expect(ask).toBeChecked();
    await expect(card).toContainText('✓ key required');
    for (const name of ['agent-runner', 'docs-qa'])
      await card.getByRole('switch', { name: `${name} may use` }).click();
    await card.getByRole('switch', { name: 'webui may use' }).click();
    await expect(card).toContainText('It is the last key that is on');
    await expect(card.getByRole('switch', { name: 'webui may use' })).toBeChecked();
    await ask.click();
    await expect(card).toContainText('keys optional');
  });

  test('the admin token is put in, applies at the next start, and can be removed', async ({ page }) => {
    await go(page, '#/keys');
    const card = page.getByRole('region', { name: 'Admin token of the server' });
    await expect(card).toContainText('not set');
    await card.getByLabel('Admin token', { exact: true }).fill('my-own-admin-token-7');
    await card.getByRole('button', { name: 'Set admin token' }).click();
    await expect(card).toContainText('✓ set');
    await expect(card).toContainText('The running server still has the earlier one');
    await expect(card.getByLabel('New admin token')).toHaveValue('');
    await card.getByRole('button', { name: 'Remove it' }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Remove token' }).click();
    await expect(card).toContainText('not set');
  });

  test.describe('on a server from before keys', () => {
    test.use({ scenario: 'minimal' });
    test('says so and changes nothing', async ({ page }) => {
      await go(page, '#/keys');
      await expect(page.locator('main')).toContainText('This server does not check API keys yet');
      await expect(page.getByRole('button', { name: 'Add a key' })).toBeDisabled();
    });
  });

  test.describe('set in the environment', () => {
    test.use({ scenario: 'env-token' });
    test('shows the admin token as set and leaves it alone', async ({ page }) => {
      await go(page, '#/keys');
      await expect(page.locator('main')).toContainText('XEN_ADMIN_TOKEN is set in the environment');
      await expect(page.getByRole('button', { name: /admin token$/ })).toHaveCount(0);
    });
  });
});
