import { describe, expect, it } from 'vitest';
import type {
  BenchRun,
  Catalogue,
  Machine,
  Model,
  Plan,
  Preset,
  SavedSettings,
  SettingDef,
  Tariff,
} from '../api/types.ts';
import * as bench from './bench.ts';
import * as cost from './cost.ts';
import * as presets from './presets.ts';
import * as settings from './settings.ts';

/* ---------- fixtures ---------- */

function def(key: string, over: Partial<SettingDef> = {}): SettingDef {
  return {
    key,
    name: key,
    group: 'G',
    type: 'int',
    unit: null,
    values: ['1', '2', '4'],
    custom: false,
    folder_list: false,
    min: null,
    max: null,
    default: '4',
    help: '',
    gives: 'Speed',
    takes: '',
    output: '',
    memory: '',
    inexact_values: [],
    labels: {},
    format: null,
    role: null,
    relevant: true,
    irrelevant_reason: null,
    depends_on_checkpoint: false,
    in_plan: true,
    restart: true,
    ...over,
  };
}

const catalogue: Catalogue = {
  groups: ['G'],
  settings: [
    def('XEN_SLOTS', { name: 'Streams at once', values: ['1', '2', '4', '8', '16'], default: '4' }),
    def('XEN_MAX_CONTEXT', {
      name: 'Max context',
      values: ['131072', '262144'],
      custom: true,
      min: 1024,
      max: 262144,
      default: '262144',
      unit: 'tokens',
    }),
    def('XEN_KV', {
      name: 'KV precision',
      type: 'enum',
      values: ['bf16', 'int8', 'int8-v4'],
      default: 'int8',
      inexact_values: ['int8', 'int8-v4'],
      output: 'int8 and int8-v4 change output slightly',
    }),
    def('XEN_PREFIX_CACHE', { name: 'Prefix cache', type: 'bool', values: ['on', 'off'], default: 'on' }),
    def('XEN_DRAFTER', {
      name: 'Drafter',
      type: 'enum',
      values: ['MTP', 'DSpine b16'],
      default: 'MTP',
      depends_on_checkpoint: true,
    }),
    def('XEN_DRAFTER_TREE', {
      name: 'Draft tree',
      values: ['0', '7'],
      default: '0',
      relevant: false,
      irrelevant_reason: 'this model drafts chains',
    }),
    def('XEN_RESERVE_GIB', {
      name: 'VRAM kept free',
      type: 'float',
      values: ['0.5', '1'],
      default: '0.5',
      unit: 'GiB',
    }),
  ],
  aliases: { XEN_BATCH: 'XEN_SLOTS' },
  removed: { XEN_USE_GRAPH: 'no longer read' },
};

const model: Model = {
  id: 'm',
  arch: 'qwen3x',
  path: '~/models/m',
  settings_file: 'models/m.env',
  weights_id: '7d2f9c41e08b',
  size_gb: 41,
  max_context_tokens: 262144,
  cards: 4,
  servable: true,
  reason: null,
};

const machine: Machine = {
  hostname: 'h',
  cards: Array.from({ length: 4 }, (_, index) => ({
    index,
    name: 'Intel Arc Pro B70',
    short: 'B70',
    pci: '',
    vram_gib: 32,
    usable_gib: 31,
    read_gb_s: 604,
    power_cap_w: 220,
  })),
  ram_gib: 251,
  engine: { version: '0.9.0', commit: '9e542a1' },
};

function plan(pool: number, over: Partial<Plan> = {}): Plan {
  return {
    loads: true,
    cards: [
      {
        index: 0,
        usable_gib: 31,
        free_gib: 9,
        parts: [
          { id: 'reserve', label: 'Kept free', gib: 0.5 },
          { id: 'kv_pool', label: 'KV pool', gib: 6.1 },
          { id: 'weights', label: 'Weights', gib: 11.2 },
          { id: 'lent', label: 'Lent', gib: 0 },
        ],
      },
    ],
    kv: { pool_tokens: pool, per_card_gib: 6.1, contexts: pool / 262144 },
    host: { pinned_gib: 1, free_gib: 1, prefix_cache_gib: 1 },
    experts: null,
    problems: [],
    command: '',
    ...over,
  };
}

function preset(over: Partial<Preset> = {}): Preset {
  return {
    id: 'p',
    source: 'import',
    name: 'P',
    description: null,
    tag: null,
    file_name: 'p.json',
    saved_at_ms: null,
    run_id: null,
    hidden: false,
    foreign_model: null,
    model: { id: 'm', weights_id: '7d2f9c…' },
    machine: { cards: 4, gpu: 'Arc Pro B70' },
    engine: null,
    settings: {},
    results: null,
    ...over,
  };
}

/* ---------- settings ---------- */

describe('setting values', () => {
  const slots = settings.find(catalogue, 'XEN_SLOTS')!;
  const ctx = settings.find(catalogue, 'XEN_MAX_CONTEXT')!;
  const cache = settings.find(catalogue, 'XEN_PREFIX_CACHE')!;
  const reserve = settings.find(catalogue, 'XEN_RESERVE_GIB')!;

  it('treats differently written values as equal', () => {
    expect(settings.equal(ctx, '262,144', '262144')).toBe(true);
    expect(settings.equal(cache, 'true', 'on')).toBe(true);
    expect(settings.normalise(cache, false)).toBe('off');
  });
  it('says why a value is invalid', () => {
    expect(settings.invalid(slots, '4')).toBeNull();
    expect(settings.invalid(slots, '3')).toBe('3 is not a value of this setting. It takes 1, 2, 4, 8, 16.');
    expect(settings.invalid(ctx, '524288')).toBe('524,288 is more than this model supports (262,144).');
    expect(settings.invalid(ctx, '5')).toContain('below the smallest value');
    expect(settings.invalid(ctx, 'abc')).toContain('not a number');
    expect(settings.invalid(ctx, '2048.5')).toContain('not a whole number');
    expect(settings.invalid(ctx, '')).not.toBeNull();
  });
  it('takes a number or a word the setting knows', () => {
    const cacheGib = def('XEN_PREFIX_CACHE', {
      type: 'float',
      unit: 'GiB',
      values: ['off', '8', '24'],
      default: '24',
      custom: true,
      min: 1,
      labels: { off: 'off' },
      format: 'on, {} GiB host RAM',
    });
    for (const ok of ['off', '8', '24', '36', '12.5']) expect(settings.invalid(cacheGib, ok)).toBeNull();
    expect(settings.invalid(cacheGib, 'lots')).toBe('"lots" is not a number. Enter a number, or off.');
    expect(settings.invalid(cacheGib, '0')).toContain('below the smallest value');
    expect(settings.display(cacheGib, '36')).toBe('on, 36 GiB host RAM');
    expect(settings.display(cacheGib, 'off')).toBe('off');
  });
  it('lists values this model cannot take', () => {
    const long = def('XEN_MAX_CONTEXT', {
      values: ['262144', '524288', '1048576'],
      default: '262144',
      custom: true,
      max: 262144,
      unit: 'tokens',
    });
    expect(settings.outOfReach(long)).toEqual(['524288', '1048576']);
    expect(settings.outOfReach({ ...long, max: 1048576 })).toEqual([]);
  });
  it('shows values with their unit', () => {
    expect(settings.display(ctx, '262144')).toBe('262,144');
    expect(settings.display(reserve, '0.5')).toBe('0.5 GiB');
    expect(settings.display(def('X', { labels: { all: 'all 512' } }), 'all')).toBe('all 512');
  });
  it('lists changes against defaults too', () => {
    const c = settings.changes(catalogue, {}, { XEN_SLOTS: '16', XEN_MAX_CONTEXT: '262,144' });
    expect(c).toEqual([{ key: 'XEN_SLOTS', name: 'Streams at once', from: '4', to: '16' }]);
    expect(settings.changeText(catalogue, c[0]!)).toBe('Streams at once 4 → 16');
  });
  it('finds what changes output', () => {
    expect(settings.inexact(catalogue, {}).map((s) => s.key)).toEqual(['XEN_KV']);
    expect(settings.inexact(catalogue, { XEN_KV: 'bf16' })).toEqual([]);
  });
});

describe('preset label', () => {
  const saved = (applied: { ticked: number; total: number } | null, name = 'Run 151'): SavedSettings => ({
    model_id: 'm',
    file: '',
    version: 1,
    saved_at_ms: 0,
    values: {},
    preset: { id: 'x', name, applied },
  });
  it('names partial applies and later edits', () => {
    expect(settings.presetLabel(saved(null, 'Balanced'), 0)).toBe('Balanced');
    expect(settings.presetLabel(saved(null, 'Balanced'), 1)).toBe('Balanced + 1 change');
    expect(settings.presetLabel(saved({ ticked: 2, total: 3 }), 0)).toBe('Run 151, 2 of 3 changes');
    expect(settings.presetLabel(saved({ ticked: 3, total: 3 }), 0)).toBe('Run 151');
    expect(settings.presetLabel({ ...saved(null), preset: null }, 0)).toBe('No preset');
  });
});

describe('problems', () => {
  it('puts errors before warnings and skips settings the model does not read', () => {
    const p = plan(524288, {
      problems: [{ level: 'warning', setting: 'XEN_KV', text: 'w', fixes: [] }],
    });
    const got = settings.problems(catalogue, { XEN_SLOTS: '3', XEN_DRAFTER_TREE: '99' }, p);
    expect(got.map((x) => [x.level, x.setting])).toEqual([
      ['error', 'XEN_SLOTS'],
      ['warning', 'XEN_KV'],
    ]);
  });
});

describe('plan display', () => {
  it('orders the bar weights to reserve, drops empty parts, puts free before the reserve', () => {
    const segs = settings.planSegments(plan(1).cards[0]!);
    expect(segs.map((s) => s.id)).toEqual(['weights', 'kv_pool', 'free', 'reserve']);
  });
  it('sums up in words', () => {
    expect(settings.planSummary(plan(786432))).toEqual({
      level: 'ok',
      text: 'Loads · 786,432 tokens of KV, 3.0 × max context',
    });
    const refused = plan(0, {
      loads: false,
      problems: [{ level: 'error', setting: null, text: 'Will not load: too big.', fixes: [] }],
    });
    expect(settings.planSummary(refused)).toEqual({ level: 'error', text: 'Will not load: too big.' });
  });
  it('knows when one bar stands for every card', () => {
    const a = plan(1);
    const two = { ...a, cards: [a.cards[0]!, { ...a.cards[0]!, index: 1 }] };
    expect(settings.cardsAlike(two)).toBe(true);
    const odd = { ...a, cards: [a.cards[0]!, { ...a.cards[0]!, index: 1, parts: [] }] };
    expect(settings.cardsAlike(odd)).toBe(false);
  });
  it('always has four price rows, and "Nothing." for an empty one', () => {
    const rows = settings.priceRows(def('X', { in_plan: false }), '4', null, null);
    expect(rows).toEqual({ gives: 'Speed.', takes: 'Nothing.', output: 'Nothing.', memory: 'Nothing.' });
  });
  it('adds what the plan says', () => {
    const now = plan(786432);
    now.cards[0]!.free_gib = 5.9;
    const rows = settings.priceRows(def('X'), '4', now, plan(524288));
    expect(rows.takes).toBe('3.1 GiB more VRAM on every card. 5.9 GiB stays free.');
    expect(rows.memory).toBe('Pool 6.1 GiB per card, 786,432 tokens, 3.0 × max context.');
    expect(rows.gives).toContain('3.0 full contexts at once instead of 2.0');
  });
  it('says when a value does and does not change output', () => {
    const kv = settings.find(catalogue, 'XEN_KV')!;
    expect(settings.priceRows(kv, 'int8', null, null).output).toBe(
      'int8 and int8-v4 change output slightly.',
    );
    expect(settings.priceRows(kv, 'bf16', null, null).output).toMatch(/^Nothing at this value\./);
  });
  it('builds the value table', () => {
    const d = def('XEN_KV_POOL_TOKENS', { values: ['1', '2'], unit: 'tokens' });
    const rows = settings.valueTable(
      d,
      [
        { value: '524288', plan: plan(524288) },
        { value: '786432', plan: plan(786432) },
        {
          value: '1048576',
          plan: plan(0, {
            loads: false,
            problems: [
              { level: 'error', setting: null, text: 'Will not load: needs 2.6 GiB more.', fixes: [] },
            ],
          }),
        },
      ],
      '786432',
      '524288',
    );
    expect(rows.map((r) => r.versus)).toEqual(['saved', '+50%', '−100%']);
    expect(rows[1]).toMatchObject({ current: true, label: '786,432', refused: null });
    expect(rows[2]!.refused).toBe('will not load: needs 2.6 GiB more.');
  });
});

/* ---------- presets ---------- */

describe('reading preset files', () => {
  it('needs only model and settings', () => {
    const r = presets.parsePresetFile(
      '{"model":"m","settings":{"XEN_SLOTS":2,"XEN_PREFIX_CACHE":true}}',
      'old.json',
    );
    expect(r).toMatchObject({
      ok: true,
      file: {
        kind: 'preset',
        name: 'old',
        model: { id: 'm' },
        settings: { XEN_SLOTS: '2', XEN_PREFIX_CACHE: 'on' },
      },
    });
  });
  it('reads a benchmark result through its server_config', () => {
    const r = presets.parsePresetFile(
      JSON.stringify({
        format: 'xenithium.bench/1',
        server_config: {
          model: { id: 'm', weights_id: 'abc' },
          settings: [
            { key: 'XEN_SLOTS', value: '8', source: 'file' },
            { key: 'XEN_KV', value: 'int8', source: 'default' },
          ],
        },
        results: { corpus: 'code+docs', decode_1_stream_tok_s: 158, all_streams_8_tok_s: 540 },
      }),
      'b.json',
    );
    expect(r).toMatchObject({
      ok: true,
      file: { kind: 'bench', model: { id: 'm' }, settings: { XEN_SLOTS: '8' } },
    });
    if (r.ok)
      expect(r.file.results?.streams).toEqual([
        { streams: 1, all_tok_s: 158 },
        { streams: 8, all_tok_s: 540 },
      ]);
  });
  it('says what is wrong', () => {
    expect(presets.parsePresetFile('{', 'x.json')).toMatchObject({
      ok: false,
      title: 'x.json is not valid JSON',
    });
    expect(presets.parsePresetFile('[]', 'x.json')).toMatchObject({ ok: false });
    expect(presets.parsePresetFile('{"model":"m"}', 'old-setup.json')).toMatchObject({
      ok: false,
      title: 'old-setup.json has no "settings" object',
    });
    expect(presets.parsePresetFile('{"format":"xenithium.bench/1"}', 'b.json')).toMatchObject({ ok: false });
  });
  it('exports what it imports', () => {
    const p = preset({ name: 'Agent fleet, 128K', settings: { XEN_SLOTS: '16' }, source: 'user' });
    const file = presets.toPresetFile(p, { model, machine });
    const back = presets.parsePresetFile(JSON.stringify(file), 'f.json');
    expect(back).toMatchObject({
      ok: true,
      file: { name: 'Agent fleet, 128K', settings: { XEN_SLOTS: '16' } },
    });
    expect(presets.exportFileName(p.name)).toBe('agent-fleet-128k.preset.json');
  });
});

describe('comparing a preset with the current settings', () => {
  const current = { XEN_SLOTS: '4' };

  it('lists only real changes, in catalogue order', () => {
    const d = presets.diffPreset(
      preset({ settings: { XEN_KV: 'bf16', XEN_SLOTS: '8', XEN_PREFIX_CACHE: 'true' } }),
      model,
      catalogue,
      current,
    );
    expect(d.rows.map((r) => [r.key, r.from, r.to])).toEqual([
      ['XEN_SLOTS', '4', '8'],
      ['XEN_KV', 'int8', 'bf16'],
    ]);
    expect(d.rows[1]).toMatchObject({ becomesExact: true, changesOutput: false });
  });
  it('maps renamed keys, and skips removed, unknown and unread ones with a reason', () => {
    const d = presets.diffPreset(
      preset({ settings: { XEN_BATCH: '8', XEN_USE_GRAPH: '1', XEN_NEW: '1', XEN_DRAFTER_TREE: '7' } }),
      model,
      catalogue,
      current,
    );
    expect(d.renamed).toEqual([{ from: 'XEN_BATCH', to: 'XEN_SLOTS' }]);
    expect(d.rows.map((r) => r.key)).toEqual(['XEN_SLOTS']);
    expect(d.skipped.map((s) => s.key)).toEqual(['XEN_USE_GRAPH', 'XEN_NEW', 'XEN_DRAFTER_TREE']);
    expect(d.skipped[2]!.reason).toBe('this model drafts chains');
  });
  it('does not apply a key twice when an alias repeats it', () => {
    const d = presets.diffPreset(
      preset({ settings: { XEN_SLOTS: '8', XEN_BATCH: '2' } }),
      model,
      catalogue,
      current,
    );
    expect(d.rows).toHaveLength(1);
    expect(d.skipped[0]!.reason).toBe('the file sets XEN_SLOTS twice');
  });
  it('skips checkpoint-bound values from another build', () => {
    const d = presets.diffPreset(
      preset({ model: { id: 'm', weights_id: 'ffffffffffff' }, settings: { XEN_DRAFTER: 'DSpine b16' } }),
      model,
      catalogue,
      current,
    );
    expect(d.sameWeights).toBe(false);
    expect(d.rows).toHaveLength(0);
    expect(d.skipped).toHaveLength(1);
  });
  it('locks invalid values and leaves them out', () => {
    const d = presets.diffPreset(
      preset({ settings: { XEN_MAX_CONTEXT: '524288', XEN_SLOTS: '8' } }),
      model,
      catalogue,
      current,
    );
    const ticks = presets.defaultTicks(d);
    expect(ticks).toEqual({ XEN_SLOTS: true, XEN_MAX_CONTEXT: false });
    expect(presets.withTicked(d, { ...ticks, XEN_MAX_CONTEXT: true }, current)).toEqual({ XEN_SLOTS: '8' });
  });
  it('matches shortened weight ids', () => {
    expect(presets.weightsMatch('7d2f9c…', '7d2f9c41e08b')).toBe(true);
    expect(presets.weightsMatch('aaaaaa', '7d2f9c41e08b')).toBe(false);
    expect(presets.weightsMatch(null, '7d2f9c41e08b')).toBeNull();
    expect(presets.weightsMatch('7d', '7d2f9c41e08b')).toBeNull();
  });
});

describe('preset checks', () => {
  const ctx = { model, machine, catalogue, current: { XEN_SLOTS: '4' } };
  const run = (p: Preset, pl: Plan | null = plan(524288)) => {
    const d = presets.diffPreset(p, model, catalogue, ctx.current);
    return presets.checks(p, d, presets.defaultTicks(d), ctx, pl, plan(524288));
  };
  it('passes a preset from this machine', () => {
    const c = run(preset({ settings: { XEN_SLOTS: '8' } }));
    expect(c.every((x) => x.level === 'ok')).toBe(true);
    expect(c.map((x) => x.text)).toContain('Made on the same cards, 4 × Arc Pro B70.');
    expect(c.map((x) => x.text)).toContain('Fits: the KV pool stays at 524,288 tokens.');
  });
  it('warns about other cards, other builds and changed output', () => {
    const c = run(
      preset({
        machine: { cards: 2, gpu: 'Arc Pro B60' },
        model: { id: 'm', weights_id: 'ffffff00' },
        settings: { XEN_KV: 'int8-v4' },
      }),
    );
    const warnings = c.filter((x) => x.level === 'warning').map((x) => x.text);
    expect(warnings[0]).toContain('another build');
    expect(warnings[1]).toContain('Made on 2 × Arc Pro B60');
  });
  it('flags a change between two inexact values: replies differ again', () => {
    const c = run(preset({ settings: { XEN_KV: 'int8-v4' } }));
    expect(c.at(-1)).toEqual({ level: 'warning', text: 'Changes output: KV precision int8-v4.' });
  });
  it('says when the result is exact', () => {
    const c = run(preset({ settings: { XEN_KV: 'bf16' } }));
    expect(c.at(-1)).toEqual({ level: 'ok', text: 'Bit-exact: output matches a plain run.' });
  });
  it('flags a change from exact to inexact', () => {
    const p = preset({ settings: { XEN_KV: 'int8' } });
    const d = presets.diffPreset(p, model, catalogue, { XEN_KV: 'bf16' });
    const c = presets.checks(
      p,
      d,
      presets.defaultTicks(d),
      { ...ctx, current: { XEN_KV: 'bf16' } },
      null,
      null,
    );
    expect(c.at(-1)).toEqual({ level: 'warning', text: 'Changes output: KV precision int8.' });
  });
  it('blocks another model and a plan that refuses', () => {
    const foreign = preset({ foreign_model: 'other' });
    expect(run(foreign)[0]!.level).toBe('error');
    expect(presets.blocked(foreign, null)).not.toBeNull();
    expect(presets.blocked(preset(), plan(0, { loads: false }))).toBe('Will not load with these changes.');
    expect(presets.blocked(preset(), plan(1))).toBeNull();
  });
});

/* ---------- cost ---------- */

describe('cost maths', () => {
  const prices = { prompt_read: 0.0056, prompt_cached: 0.00012, output: 0.043 };
  it('totals boards and host, and has no total without the boards', () => {
    expect(cost.totalWatts(535, 120)).toBe(655);
    expect(cost.totalWatts(535, null)).toBe(535);
    expect(cost.totalWatts(null, 120)).toBeNull();
  });
  it('prices read, cached and output tokens apart', () => {
    const c = cost.requestCost(
      {
        prompt_tokens: 1_000_000,
        completion_tokens: 1_000_000,
        prompt_tokens_details: { cached_tokens: 500_000 },
      },
      prices,
    );
    expect(c).toBeCloseTo(0.0028 + 0.00006 + 0.043, 8);
  });
  it('never counts more cached tokens than the prompt has', () => {
    const c = cost.requestCost(
      { prompt_tokens: 100, completion_tokens: 0, prompt_tokens_details: { cached_tokens: 500 } },
      prices,
    );
    expect(c).toBeCloseTo((100 * 0.00012) / 1e6, 12);
  });
  it('is unknown when a price it needs is unknown', () => {
    expect(
      cost.requestCost({ prompt_tokens: 10, completion_tokens: 1 }, { ...prices, output: null }),
    ).toBeNull();
    expect(
      cost.requestCost({ prompt_tokens: 10, completion_tokens: 0 }, { ...prices, prompt_cached: null }),
    ).toBeCloseTo(5.6e-8, 12);
  });
  it('uses the price list only when it is chosen and complete', () => {
    const today = { prices_per_1m: prices };
    const tariff: Tariff = {
      price_per_kwh: 0.15,
      currency: 'USD',
      daily_budget: null,
      off_peak: { enabled: false, price_per_kwh: 0, from: '23:00', to: '07:00' },
      include_host: true,
      host_estimate_w: 120,
      method: 'tokens',
      token_prices: { input: 0.5, input_cached: 0.05, output: 2 },
    };
    expect(cost.pricesInUse(tariff, today)).toEqual({ prompt_read: 0.5, prompt_cached: 0.05, output: 2 });
    expect(cost.pricesInUse({ ...tariff, method: 'energy' }, today)).toBe(prices);
    const half = { ...tariff, token_prices: { input: 0.5, input_cached: null, output: null } };
    expect(cost.pricesInUse(half, today)).toBe(prices);
  });
  it('charges cached input as input when it has no price of its own, and keeps a price of 0', () => {
    expect(cost.listPrices({ input: 0.5, input_cached: null, output: 2 })?.prompt_cached).toBe(0.5);
    expect(cost.listPrices({ input: 0.5, input_cached: 0, output: 2 })?.prompt_cached).toBe(0);
    expect(cost.listPrices({ input: null, input_cached: 0, output: 2 })).toBeNull();
  });
  it('splits a token cost the way price lists are', () => {
    const c = cost.tokenCost(
      { prompt_read: 2_000_000, prompt_cached: 4_000_000, output: 1_000_000 },
      { prompt_read: 0.5, prompt_cached: 0.05, output: 2 },
    );
    expect(c.input).toBeCloseTo(1, 9);
    expect(c.input_cached).toBeCloseTo(0.2, 9);
    expect(c.output).toBeCloseTo(2, 9);
    expect(c.total).toBeCloseTo(3.2, 9);
  });
  it('compares the cache with reading', () => {
    expect(cost.cacheAdvantage(prices)).toBeCloseTo(46.7, 1);
    expect(cost.cacheAdvantage({ ...prices, prompt_cached: 0 })).toBeNull();
    expect(cost.cachedShare(0, 0)).toBeNull();
  });
  it('judges the budget', () => {
    expect(cost.budgetState(null, 2, 'USD').kind).toBe('early');
    expect(cost.budgetState(1.6, null, 'USD').kind).toBe('none');
    expect(cost.budgetState(1.62, 2, 'USD')).toMatchObject({
      kind: 'on-track',
      text: 'About $1.62 by midnight at this pace, within the $2.00 budget.',
    });
    expect(cost.budgetState(2.4, 2, 'USD')).toMatchObject({
      kind: 'over',
      title: 'At this pace today costs about $2.40, over the $2.00 budget',
    });
  });
  it('reads amounts', () => {
    expect(cost.parseAmount('$0.15')).toBe(0.15);
    expect(cost.parseAmount('0,15')).toBe(0.15);
    expect(cost.parseAmount('-1')).toBeNull();
    expect(cost.parseAmount('abc')).toBeNull();
  });
  it('takes percentiles by nearest rank', () => {
    expect(cost.percentile([], 0.95)).toBeNull();
    expect(cost.percentile([5], 0.95)).toBe(5);
    expect(cost.percentile([1, 2, 3, 4], 0.5)).toBe(2);
    expect(
      cost.percentile(
        Array.from({ length: 100 }, (_, i) => i + 1),
        0.95,
      ),
    ).toBe(95);
  });
});

/* ---------- benchmarks ---------- */

function run(id: number, streams: [number, number][], over: Partial<BenchRun> = {}): BenchRun {
  return {
    id,
    name: `Run ${id}`,
    preset: null,
    imported: false,
    file_name: null,
    model: { id: 'm', weights_id: 'w' },
    corpus: { id: 'code-docs', name: 'code + docs', size: 'medium', hash: 'h' },
    bench: null,
    machine: { cards: 4, gpu: 'Arc Pro B70', power_cap_w: 220 },
    engine: { version: null, commit: '9e542a1' },
    settings_hash: null,
    settings: { XEN_MTP_DEPTH: '3' },
    finished_at_ms: 0,
    exact: false,
    results: {
      streams: streams.map(([n, t]) => ({ streams: n, all_tok_s: t, per_stream_tok_s: t / n })),
      tokens_per_step: 2.31,
      accepted_per_step: 1.31,
      ttft_p95_s: 0.86,
      energy_cost_per_1m_output: 0.043,
    },
    ...over,
  };
}

describe('comparing runs', () => {
  const a = run(150, [
    [1, 187],
    [4, 590],
    [16, 1690],
  ]);
  const b = run(
    151,
    [
      [1, 198],
      [4, 612],
      [16, 1648],
    ],
    { settings: { XEN_MTP_DEPTH: '2' } },
  );

  it('lists everything that differs', () => {
    const c = bench.compare(a, b);
    expect(c.settings).toEqual([{ key: 'XEN_MTP_DEPTH', a: '3', b: '2' }]);
    expect(c.checks.map((x) => x.ok)).toEqual([true, true, true]);
    expect(c.checks[1]!.same).toBe('Same cards and cap, 4 × B70 at 220 W');
    expect(c.fair).toBe(true);
  });
  it('gives a verdict', () => {
    expect(bench.compare(a, b).verdict).toBe(
      'B is faster for up to 4 streams and 2% slower at 16. Pick B for interactive use and keep A for the agent fleet.',
    );
  });
  it('never calls a run faster on another corpus or machine', () => {
    const other = { ...b, corpus: { ...b.corpus, id: 'synthetic', hash: 'x' } };
    const c = bench.compare(a, other);
    expect(c.fair).toBe(false);
    expect(c.verdict).toMatch(/^No verdict/);
    expect(c.verdict).not.toMatch(/faster than|is faster/);
    const cards = bench.compare(a, { ...b, machine: { ...b.machine, cards: 2, gpu: 'Arc Pro B60' } });
    expect(cards.verdict).toMatch(/^No verdict/);
  });
  it('never calls a run faster on other prompt or reply lengths', () => {
    const work = (output_tokens: number, repeats = 1) => ({
      name: 'x',
      prompt_tokens: 2048,
      output_tokens,
      repeats,
    });
    const x = { ...a, bench: work(256) };
    const other = bench.compare(x, { ...b, bench: work(512) });
    expect(other.fair).toBe(false);
    expect(other.verdict).toMatch(/^No verdict: the runs used different prompt or reply lengths/);
    expect(other.checks.some((c) => !c.ok && c.differ.includes('512-token replies'))).toBe(true);
    expect(bench.compare(x, { ...b, bench: work(256, 3) }).fair).toBe(true);
    const unknown = bench.compare(x, b);
    expect(unknown.fair).toBe(false);
    expect(unknown.checks.map((c) => c.differ)).toContain(
      'One run does not record its prompt and reply lengths',
    );
  });
  it('shows acceptance beside speed', () => {
    const labels = bench.compare(a, b).measures.map((m) => m.label);
    expect(labels).toContain('Tokens per step');
    expect(labels).toContain('Accepted drafts per step');
  });
  it('words every case', () => {
    const v = (cs: number[]) =>
      bench.verdict(
        cs.map((change, i) => ({ streams: 2 ** i, change })),
        true,
        true,
      );
    expect(v([0.002, -0.004])).toBe('No difference: every stream count is within 1%.');
    expect(v([0.06, 0.02])).toBe('B is faster at every stream count, by 2% to 6%.');
    expect(v([-0.05, -0.05])).toBe('B is slower at every stream count, by 5%.');
    expect(v([0.06, 0])).toBe('B is 6% faster at 1 stream and the same otherwise.');
    expect(v([-0.06, 0.04])).toContain('Keep A for interactive use');
    expect(v([0.05, -0.05, 0.05])).toMatch(/^Mixed/);
    expect(v([])).toMatch(/^No verdict/);
  });
});
