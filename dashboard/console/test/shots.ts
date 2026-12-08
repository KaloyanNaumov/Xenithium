/**
 * Screenshots of every screen against the fake's reference numbers.
 *   npm run build && npm run shots [-- OUT_DIR]
 */
import { spawn } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { chromium, type Page } from '@playwright/test';

const PORT = 8797;
const out = resolve(process.argv[2] ?? 'test-results/shots');

interface Shot {
  name: string;
  hash: string;
  size?: [number, number];
  full?: boolean;
  act?: (page: Page) => Promise<void>;
}

async function ask(page: Page): Promise<void> {
  await page.getByLabel('Message').fill("Why doesn't a bigger KV pool slow down decode?");
  await page.getByRole('button', { name: 'Send' }).click();
  await page.locator('article .foot').last().waitFor();
  await page.waitForTimeout(1800);
}

async function untick(page: Page): Promise<void> {
  await page.getByLabel('Apply Streams at once').uncheck();
  await page.waitForTimeout(600);
}

/** Traces the reference prompt with motion off, then steps the reply on. */
async function trace(page: Page, steps: number): Promise<void> {
  await page.getByRole('group', { name: 'Speed' }).getByRole('button', { name: 'no motion' }).click();
  for (let i = 0; i < steps; i++) {
    await page
      .getByRole('button', { name: /Generate the next words/ })
      .first()
      .click();
    await page.waitForTimeout(400);
  }
}

const PHONE: [number, number] = [390, 844];
const SHOTS: Shot[] = [
  { name: 'serve', hash: '#/serve', full: true },
  { name: 'serve-phone', hash: '#/serve', size: PHONE },
  { name: 'power-and-cost', hash: '#/power', full: true },
  {
    name: 'configure',
    hash: '#/configure?setting=XEN_KV_POOL_TOKENS',
    size: [1440, 900],
    act: (p) => p.getByRole('button', { name: '786,432' }).click(),
  },
  { name: 'presets', hash: '#/presets/qwen38-flash-next?id=bench:151', full: true, act: untick },
  {
    name: 'presets-applied',
    hash: '#/presets/qwen38-flash-next?id=bench:151',
    full: true,
    act: async (p) => {
      await untick(p);
      await p.getByRole('button', { name: 'Apply 2 changes' }).click();
    },
  },
  { name: 'benchmarks', hash: '#/benchmarks', full: true },
  { name: 'lab', hash: '#/lab', full: true },
  { name: 'lab-request-trace', hash: '#/lab/trace', full: true },
  {
    name: 'lab-request-trace-detailed',
    hash: '#/lab/trace',
    full: true,
    act: async (p) => {
      await trace(p, 4);
      await p.getByRole('button', { name: 'Detailed' }).click();
      await p.getByRole('tab', { name: 'Think it through' }).click();
    },
  },
  {
    name: 'lab-request-trace-guesses',
    hash: '#/lab/trace',
    full: true,
    act: async (p) => {
      await trace(p, 4);
      await p.getByRole('tab', { name: 'Check the guesses' }).click();
    },
  },
  {
    name: 'lab-request-trace-full',
    hash: '#/lab/trace',
    size: [1440, 1300],
    act: async (p) => {
      await trace(p, 4);
      await p.getByRole('group', { name: 'View' }).getByRole('button', { name: 'Full picture' }).click();
    },
  },
  {
    name: 'lab-request-trace-full-attention',
    hash: '#/lab/trace',
    size: [1440, 1300],
    act: async (p) => {
      await trace(p, 4);
      await p.getByRole('group', { name: 'View' }).getByRole('button', { name: 'Full picture' }).click();
      await p.locator('body').press('a');
    },
  },
  { name: 'chat', hash: '#/chat', size: [1440, 900], act: ask },
  {
    name: 'chat-how-it-was-generated',
    hash: '#/chat',
    size: [1440, 900],
    act: async (p) => {
      await p.getByLabel('Show how it was generated').check();
      await ask(p);
    },
  },
  { name: 'chat-phone', hash: '#/chat', size: PHONE, act: ask },
  { name: 'logs', hash: '#/logs' },
  {
    name: 'configure-max-context',
    hash: '#/configure?setting=XEN_MAX_CONTEXT',
    full: true,
    act: (p) => p.getByRole('button', { name: '1,048,576', exact: true }).click(),
  },
  {
    name: 'configure-prefix-cache',
    hash: '#/configure?setting=XEN_PREFIX_CACHE',
    act: (p) => p.getByLabel('Custom Prefix cache, GiB').fill('36'),
  },
  {
    name: 'power-token-prices',
    hash: '#/power',
    full: true,
    act: async (p) => {
      await p.getByLabel('Work out cost from my token prices').check();
      const card = p.getByRole('region', { name: 'Token prices' });
      for (const [name, value] of [
        ['Input', '0.50'],
        ['Input, cached', '0.05'],
        ['Output', '2'],
      ] as const) {
        await card.getByLabel(name, { exact: true }).fill(value);
        await card.getByLabel(name, { exact: true }).blur();
        await p.waitForTimeout(300);
      }
    },
  },
  {
    name: 'benchmarks-run',
    hash: '#/benchmarks',
    act: (p) => p.getByRole('button', { name: 'Run a benchmark' }).click(),
  },
  {
    name: 'benchmarks-new-preset',
    hash: '#/benchmarks',
    act: async (p) => {
      await p.getByRole('button', { name: 'Run a benchmark' }).click();
      await p.getByRole('button', { name: 'New benchmark preset' }).click();
      await p.getByLabel('Name').fill('Long agents');
    },
  },
  { name: 'power-calendar', hash: '#/power/calendar', full: true },
  { name: 'power-calendar-day', hash: '#/power/calendar?day=2026-11-18', full: true },
  { name: 'power-calendar-phone', hash: '#/power/calendar', size: PHONE, full: true },
  {
    name: 'keys',
    hash: '#/keys',
    full: true,
    act: async (p) => {
      await p.getByRole('button', { name: 'Add a key' }).click();
      const dialog = p.getByRole('dialog', { name: 'Add an API key' });
      await dialog.getByLabel('Name').fill('night-batch');
      await dialog.getByRole('button', { name: 'Generate' }).click();
      await dialog.getByRole('button', { name: 'Add key' }).click();
    },
  },
  {
    name: 'keys-add',
    hash: '#/keys',
    act: async (p) => {
      await p.getByRole('button', { name: 'Add a key' }).click();
      await p.getByRole('dialog').getByLabel('Name').fill('night-batch');
    },
  },
  {
    name: 'chat-long',
    hash: '#/chat',
    size: [1440, 900],
    act: async (p) => {
      for (let i = 0; i < 3; i++) await ask(p);
    },
  },
  { name: 'alerts', hash: '#/serve', act: (p) => p.getByRole('button', { name: '1 alert' }).click() },
  { name: 'console-settings', hash: '#/console', full: true },
];

mkdirSync(out, { recursive: true });
const server = spawn(
  process.execPath,
  ['test/fake-server.ts', '--port', String(PORT), '--dist', 'dist', '--scenario', 'reference'],
  { env: { ...process.env, TZ: 'UTC' }, stdio: ['ignore', 'pipe', 'inherit'] },
);
await new Promise((r) => server.stdout.once('data', r));
const browser = await chromium.launch();
try {
  for (const s of SHOTS) {
    await fetch(`http://127.0.0.1:${PORT}/__fake/scenario`, {
      method: 'POST',
      body: JSON.stringify({ scenario: 'reference' }),
    });
    const [width, height] = s.size ?? [1440, 1000];
    const context = await browser.newContext({
      viewport: { width, height },
      locale: 'en-US',
      timezoneId: 'UTC',
    });
    const page = await context.newPage();
    await page.goto(`http://127.0.0.1:${PORT}/${s.hash}`);
    await page.waitForTimeout(2000);
    await s.act?.(page);
    await page.waitForTimeout(900);
    await page.screenshot({ path: resolve(out, `${s.name}.png`), fullPage: s.full ?? false });
    await context.close();
    console.log(s.name);
  }
} finally {
  await browser.close();
  server.kill();
}
