import type { Page } from '@playwright/test';
import { KEYS } from '../../src/lib/features.ts';
import { expect, go, test } from './helpers.ts';

async function ask(page: Page, text: string): Promise<void> {
  await page.getByLabel('Message').fill(text);
  await page.getByRole('button', { name: 'Send' }).click();
}

const footer = /first token [\d.]+ s, 64% of the prompt from cache/;

test('answers, and the footer shows speed, cache and cost', async ({ page }) => {
  await go(page, '#/chat');
  await ask(page, 'Why does a bigger KV pool not slow down decode?');
  const answer = page.locator('article');
  await expect(answer).toContainText('longer conversations fill those pages.');
  await expect(answer).toContainText(footer);
  await expect(answer).toContainText(/\d+ tok\/s/);
  await expect(answer).toContainText('118 tokens');
  await expect(answer).toContainText(/~\s\$0\.0+\d+ at today's prices/);
  await expect(answer).toContainText('2.4 tokens per step', { timeout: 5000 });
});

test('typesets the LaTeX of an answer and leaves money as text', async ({ page }) => {
  await go(page, '#/chat');
  await ask(page, 'Show me Euler and a sum');
  const answer = page.locator('article');
  // KaTeX renders all three: the inline $...$, the $$ sum and the \[ ... \] block, each display one on its own line.
  await expect(answer.locator('.katex')).toHaveCount(3, { timeout: 5000 });
  await expect(answer.locator('.mathblock')).toHaveCount(2);
  await expect(answer).toContainText('$5 and $6 stay money');
});

test('typesets the formula the trace explains, whole and coloured by its piece', async ({ page }) => {
  await go(page, '#/chat');
  await page.getByLabel('Show how it was generated').check();
  await ask(page, 'Show me Euler and a sum');
  const answer = page.locator('article');
  await expect(answer.locator('.katex')).toHaveCount(3, { timeout: 5000 });
  await expect(answer.locator('span.draft, span.model').first()).toBeVisible();
  await expect(answer.getByText(/came from accepted drafts/)).toBeVisible();
});

test('copies an answer on a desktop layout too', async ({ page }) => {
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write']);
  await go(page, '#/chat');
  await ask(page, 'Why does a bigger KV pool not slow down decode?');
  const answer = page.locator('article');
  await expect(answer).toContainText('longer conversations fill those pages.');
  await answer.getByRole('button', { name: 'Copy answer' }).click();
  await expect(answer.getByRole('button', { name: /Copied/ })).toBeVisible();
  const clipped = await page.evaluate(() => navigator.clipboard.readText());
  expect(clipped).toContain('longer conversations fill those pages.');
});

test('the footer prices an answer at the token prices when they are in use', async ({ page, request }) => {
  const tariff = (await (await request.get('/api/power/tariff')).json()) as Record<string, unknown>;
  await request.put('/api/power/tariff', {
    headers: { 'X-Xenithium-Console': '1' },
    data: { ...tariff, method: 'tokens', token_prices: { input: 0.5, input_cached: 0.05, output: 2 } },
  });
  await go(page, '#/chat');
  await ask(page, 'What did this cost?');
  await expect(page.locator('article')).toContainText(/\$0\.000\d+ at your token prices/);
  await expect(page.locator('article')).not.toContainText("at today's prices");
});

test('the overlay is off by default, asks for the trace, and never changes the text', async ({ page }) => {
  const bodies: string[] = [];
  page.on('request', (r) => {
    if (r.url().endsWith('/chat/completions')) bodies.push(r.postData() ?? '');
  });
  await go(page, '#/chat');
  await ask(page, 'First');
  await expect(page.locator('article').first()).toContainText(footer);
  expect(bodies[0]).not.toContain('"trace"');
  const plain = await page.locator('article .serif').first().innerText();

  await page.getByLabel('Show how it was generated').check();
  await expect(page.locator('article').first()).toContainText('made without the trace');
  await ask(page, 'Second');
  const second = page.locator('article').nth(1);
  await expect(second).toContainText('41 of 78 words came from accepted drafts');
  await expect(second).toContainText('drafted by MTP and accepted');
  expect(bodies[1]).toContain('"trace":true');
  const squeeze = (t: string) => t.replace(/\s+/g, ' ').trim();
  expect(squeeze(await second.locator('.serif').first().innerText())).toBe(squeeze(plain));
  await expect(second.locator('.draft').first()).toHaveAttribute(
    'title',
    /accepted draft · step 2: 1 of 3 drafts accepted · joint probability 92% · at \d+ ms/,
  );

  await page.reload();
  await expect(page.getByLabel('Show how it was generated')).toBeChecked();
  await expect(page.locator('article').nth(1)).toContainText('41 of 78 words');
});

test('conversations stay in the browser and can be deleted', async ({ page }) => {
  await go(page, '#/chat');
  await ask(page, 'Keep me');
  await expect(page.locator('article')).toContainText(footer);
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Keep me' })).toBeVisible();
  await page.getByRole('button', { name: 'New chat' }).first().click();
  await expect(page.locator('article')).toHaveCount(0);
  await page.getByRole('button', { name: 'Delete Keep me' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Delete' }).click();
  await expect(page.getByText('Conversations stay in this browser.')).toBeVisible();
});

test('settings belong to the chat and wrong ones are named', async ({ page }) => {
  await go(page, '#/chat');
  const t = page.getByLabel('Temperature');
  await t.fill('9');
  await t.blur();
  await expect(page.getByText('Enter a number from 0 to 2.')).toBeVisible();
  await t.fill('0');
  await t.blur();
  await expect(page.locator('main')).toContainText('Greedy: the same prompt gives the same answer');
});

test('an answer cut at its token limit says so', async ({ page }) => {
  await go(page, '#/chat');
  const most = page.getByLabel('Most tokens in a reply');
  await most.fill('12');
  await most.blur();
  await ask(page, 'Why does a bigger KV pool not slow down decode?');
  const answer = page.locator('article');
  await expect(answer).toContainText('The reply stopped at its token limit');
  await expect(answer).not.toContainText('longer conversations fill those pages.');
});

test.describe('live', () => {
  test.use({ scenario: 'serving' });
  test('an answer can be stopped and what came is kept', async ({ page }) => {
    await go(page, '#/chat');
    await ask(page, 'Stop me');
    await expect(page.locator('article')).toContainText('Decode');
    await page.getByRole('button', { name: 'Stop', exact: true }).click();
    await expect(page.locator('article')).toContainText('Stopped.');
    await expect(page.locator('article')).toContainText('Decode');
  });
});

test.describe('stopped server', () => {
  test.use({ scenario: 'stopped' });
  test('says so instead of failing on send', async ({ page }) => {
    await go(page, '#/chat');
    await expect(page.locator('main')).toContainText('The server is stopped.');
    await expect(page.getByRole('button', { name: 'Send' })).toBeDisabled();
  });
});

/** How far the end of the newest message is below what is in view, and whether the page itself scrolls. */
async function view(page: Page) {
  return page.evaluate(() => {
    const log = document.querySelector<HTMLElement>('[role="log"]');
    if (!log) return { below: 9999, page: 9999, scrolls: false };
    return {
      below: Math.round(log.scrollHeight - log.scrollTop - log.clientHeight),
      page: document.documentElement.scrollHeight - window.innerHeight,
      scrolls: log.scrollHeight > log.clientHeight + 40,
    };
  });
}

for (const [where, width, height] of [
  ['a desktop', 1440, 800],
  ['a small laptop', 1100, 640],
  ['a tablet', 768, 900],
  ['a phone', 390, 700],
] as const)
  test(`on ${where} the newest message and the message box are in view without scrolling`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height });
    await go(page, '#/chat');
    for (let i = 0; i < 4; i++) {
      await ask(page, `Question ${i + 1}`);
      await expect(page.locator('article').nth(i)).toContainText(/first token/);
    }
    await expect.poll(async () => (await view(page)).below).toBeLessThanOrEqual(1);
    const v = await view(page);
    expect(v.scrolls).toBe(true);
    expect(v.page).toBeLessThanOrEqual(0);
    await expect(page.getByLabel('Message')).toBeInViewport({ ratio: 1 });
    await expect(page.locator('article').last().locator('.foot')).toBeInViewport();

    // Opened again, the conversation starts at its end.
    await page.reload();
    await expect(page.locator('article')).toHaveCount(4);
    await expect.poll(async () => (await view(page)).below).toBeLessThanOrEqual(1);
  });

test('reading back is not disturbed, and one button returns to the newest message', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 640 });
  await go(page, '#/chat');
  for (let i = 0; i < 3; i++) {
    await ask(page, `Question ${i + 1}`);
    await expect(page.locator('article').nth(i)).toContainText(/first token/);
  }
  const latest = page.getByRole('button', { name: 'Newest message' });
  await expect(latest).toBeHidden();
  const log = page.getByRole('log', { name: 'Conversation' });
  await log.evaluate((n) => n.scrollTo(0, 0));
  await expect(latest).toBeVisible();
  await page.getByLabel('Show how it was generated').check();
  await page.waitForTimeout(300);
  expect(await log.evaluate((n) => n.scrollTop)).toBe(0);
  await latest.click();
  await expect.poll(async () => (await view(page)).below).toBeLessThanOrEqual(1);
  await expect(latest).toBeHidden();
  // Sending goes to the end from anywhere.
  await log.evaluate((n) => n.scrollTo(0, 0));
  await ask(page, 'One more');
  await expect.poll(async () => (await view(page)).below).toBeLessThanOrEqual(1);
});

test('the chat settings open as a drawer where there is no room for them', async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 800 });
  await go(page, '#/chat');
  await page.getByRole('button', { name: 'Chat settings' }).click();
  const drawer = page.getByRole('dialog', { name: 'This chat' });
  await drawer.getByLabel('Temperature').fill('0');
  await drawer.getByLabel('Temperature').blur();
  await expect(drawer).toContainText('Greedy');
  await drawer.getByRole('button', { name: 'Close This chat' }).click();
  await expect(drawer).toBeHidden();
  await expect(page.getByRole('button', { name: 'Chat settings' })).toBeFocused();
});

test('works on a phone', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await go(page, '#/chat');
  await ask(page, 'Why?');
  await expect(page.locator('article')).toContainText(/first token/);
  await page.getByRole('button', { name: 'How it was generated' }).click();
  await ask(page, 'Again?');
  await expect(page.locator('article').nth(1)).toContainText('41 of 78 words');
  await page.locator('article').nth(1).locator('.draft').first().click();
  await expect(page.locator('article').nth(1)).toContainText(/"speed" · accepted draft/);
  await page.getByRole('button', { name: 'Conversations' }).click();
  const drawer = page.getByRole('dialog', { name: 'Chat' });
  await expect(drawer.getByRole('link', { name: 'Keys' })).toHaveCount(KEYS ? 1 : 0);
  await drawer.getByRole('link', { name: 'Serve' }).click();
  await expect(page.locator('main h1:visible')).toHaveText('Serve');
});
