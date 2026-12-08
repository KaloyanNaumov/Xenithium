import { describe, expect, it } from 'vitest';
import type { EngineTick, HistoryPoint } from '../api/types.ts';
import { order, splitText, type AlertView } from './alerts.ts';
import { href, parseHash, samePage } from './route.ts';
import { backfill, loopShares, mergeTicks, push, rateOver, WINDOW_MS } from './history.ts';

const point = (t_ms: number, over: Partial<HistoryPoint> = {}): HistoryPoint => ({
  t_ms,
  gen_tok_s: 1,
  step_ms_p50: 11,
  decode_floor_ms: 8.9,
  running: 1,
  loop_s: { prefill: 1, restore: 0, decode: 2, idle: 1 },
  ...over,
});

const tick = (t_ms: number, gen: number, p50: number | null): EngineTick => ({
  schema: 'xenithium.tick/1',
  t_ms,
  interval_ms: 500,
  step_ms: p50 === null ? null : { p50, p95: p50 },
  decode_floor_ms: null,
  tokens_per_step: null,
  gen_tok_s: gen,
  prompt_tok_s: 0,
  prompt_cached_tok_s: 0,
  loop_s: { prefill: 0.1, restore: 0, decode: 0.3, idle: 0.1 },
  kv: { pool_tokens: 1, used_tokens: 0, lent_tokens: 0 },
  queue: { running: 3, waiting: 0 },
  slots: [],
});

describe('history', () => {
  it('weighs each tick by the time it covers', () => {
    const long = { ...tick(1, 100, 10), interval_ms: 1500 };
    const short = { ...tick(2, 500, 10), interval_ms: 500 };
    expect(mergeTicks([long, short])?.gen_tok_s).toBe(200);
    expect(rateOver([long, short])).toBe(200);
  });
  it('rates the newest ticks that cover the window', () => {
    const ticks = Array.from({ length: 20 }, (_, i) => tick(i, i < 10 ? 1000 : 1200, 10));
    expect(rateOver(ticks, 5000)).toBe(1200);
    expect(rateOver(ticks, 10_000)).toBe(1100);
    expect(rateOver([])).toBeNull();
  });
  it('merges the ticks between two redraws', () => {
    const p = mergeTicks([tick(1, 100, 10), tick(2, 200, null)]);
    expect(p).toMatchObject({ t_ms: 2, gen_tok_s: 150, step_ms_p50: 10, running: 3 });
    expect(p?.loop_s.decode).toBeCloseTo(0.6);
    expect(mergeTicks([])).toBeNull();
    expect(mergeTicks([tick(1, 0, null)])?.step_ms_p50).toBeNull();
  });
  it('keeps fifteen minutes', () => {
    const pts = push([point(0), point(10)], point(WINDOW_MS + 5));
    expect(pts.map((p) => p.t_ms)).toEqual([10, WINDOW_MS + 5]);
  });
  it('replaces a point at the same time instead of repeating it', () => {
    expect(push([point(5, { gen_tok_s: 1 })], point(5, { gen_tok_s: 9 }))).toEqual([
      point(5, { gen_tok_s: 9 }),
    ]);
  });
  it('starts over when the clock goes back', () => {
    expect(push([point(100)], point(50)).map((p) => p.t_ms)).toEqual([50]);
  });
  it('fills only what is missing, in time order', () => {
    const old = [1, 2, 3, 4, 5, 6].map((n) => point(n * 10_000));
    const merged = backfill(old, [point(21_000), point(61_500)]);
    expect(merged.map((p) => p.t_ms)).toEqual([10_000, 21_000, 30_000, 40_000, 50_000, 61_500]);
  });
  it('splits loop time', () => {
    expect(loopShares([point(1), point(2)])).toEqual({ prefill: 0.25, restore: 0, decode: 0.5, idle: 0.25 });
    expect(loopShares([])).toBeNull();
  });
});

describe('alerts', () => {
  it('takes the first sentence as what happened', () => {
    expect(
      splitText('KV pool reached 94%, and 2 requests waited 4 s. Long runs filled it. Raise it.'),
    ).toEqual({
      title: 'KV pool reached 94%, and 2 requests waited 4 s',
      rest: 'Long runs filled it. Raise it.',
    });
    expect(splitText('One sentence only.')).toEqual({ title: 'One sentence only', rest: '' });
  });
  it('does not stop at a decimal point', () => {
    expect(splitText('Needs 2.3 GiB more. Lower it.').title).toBe('Needs 2.3 GiB more');
  });
  it('puts errors first, then the newest', () => {
    const a = (id: string, level: 'warn' | 'error', at_ms: number): AlertView => ({
      id,
      level,
      at_ms,
      code: '',
      title: '',
      text: '',
      setting: null,
      source: 'engine',
    });
    expect(order([a('1', 'warn', 1), a('2', 'warn', 5), a('3', 'error', 0)]).map((x) => x.id)).toEqual([
      '3',
      '2',
      '1',
    ]);
  });
});

describe('routes', () => {
  it('opens Serve for anything unknown', () => {
    expect(parseHash('').screen).toBe('serve');
    expect(parseHash('#/nowhere').screen).toBe('serve');
  });
  it('reads back what it wrote', () => {
    const r = parseHash(href('presets', 'a/b c', { id: 'bench:151' }));
    expect(r).toMatchObject({ screen: 'presets', arg: 'a/b c' });
    expect(r.query.get('id')).toBe('bench:151');
  });
  it('survives a mangled link', () => expect(parseHash('#/presets/%E0%A4').arg).toBeNull());
  it('keeps another model or another query on the same page', () => {
    const at = (hash: string) => parseHash(hash);
    expect(samePage(at('#/configure/a'), at('#/configure/b'))).toBe(true);
    expect(samePage(at('#/presets/a'), at('#/presets/b?id=x'))).toBe(true);
    expect(samePage(at('#/configure/a'), at('#/configure/a?setting=XEN_SLOTS'))).toBe(true);
    expect(samePage(at('#/configure/a'), at('#/presets/a'))).toBe(false);
    expect(samePage(at('#/lab'), at('#/lab/trace'))).toBe(false);
  });
});
