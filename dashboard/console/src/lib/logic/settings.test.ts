import { describe, expect, it } from 'vitest';
import type { Catalogue, Plan, PlanExperts, SettingDef } from '../api/types.ts';
import * as settings from './settings.ts';

function def(key: string, group: string, over: Partial<SettingDef> = {}): SettingDef {
  return {
    key,
    name: key,
    group,
    type: 'int',
    unit: null,
    values: ['1', '2', '4'],
    custom: false,
    folder_list: false,
    min: null,
    max: null,
    default: '4',
    help: '',
    gives: '',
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

const unread = { relevant: false, irrelevant_reason: 'this model has none' };

const catalogue: Catalogue = {
  groups: ['Capacity and memory', 'Speculative decoding', 'Trained page selection', 'Adapters'],
  settings: [
    def('XEN_SLOTS', 'Capacity and memory', { name: 'Streams at once', help: 'Requests decoded together.' }),
    def('XEN_KV', 'Capacity and memory', { name: 'KV precision', gives: 'Room for more tokens.' }),
    def('XEN_HOT', 'Capacity and memory', { name: 'Hot experts in VRAM', ...unread }),
    def('XEN_DRAFTER_TREE', 'Speculative decoding', { name: 'Draft tree' }),
    def('XEN_QSA_TOPK', 'Trained page selection', { name: 'Pages kept', ...unread }),
    def('XEN_QSA_LAYERS', 'Trained page selection', { name: 'Layers selecting', ...unread }),
    def('XEN_LORA', 'Adapters', { name: 'Adapter', ...unread }),
  ],
  aliases: {},
  removed: {},
};

describe('settings by category', () => {
  it('splits each group into what the model reads and what it does not, in catalogue order', () => {
    const groups = settings.settingGroups(catalogue, '');
    expect(groups.map((g) => g.name)).toEqual(catalogue.groups);
    const capacity = groups[0]!;
    expect(capacity.read.map((d) => d.key)).toEqual(['XEN_SLOTS', 'XEN_KV']);
    expect(capacity.unread.map((d) => d.key)).toEqual(['XEN_HOT']);
    expect(groups[2]!.read).toEqual([]);
  });

  it('a search keeps the groups with a hit, matching name, key, help and what it gives', () => {
    expect(settings.settingGroups(catalogue, 'streams').map((g) => g.name)).toEqual(['Capacity and memory']);
    expect(settings.settingGroups(catalogue, 'xen_drafter').map((g) => g.name)).toEqual([
      'Speculative decoding',
    ]);
    expect(settings.settingGroups(catalogue, 'decoded together')[0]!.read.map((d) => d.key)).toEqual([
      'XEN_SLOTS',
    ]);
    expect(settings.settingGroups(catalogue, 'room tokens')[0]!.read.map((d) => d.key)).toEqual(['XEN_KV']);
    expect(settings.settingGroups(catalogue, 'nothing like it')).toEqual([]);
  });

  it('names the groups this model reads nothing of, with their sizes', () => {
    const none = settings.settingGroups(catalogue, '').filter((g) => g.read.length === 0);
    expect(settings.unreadGroupsText(none)).toBe('Trained page selection (2), Adapters (1)');
  });

  it('counts the changed settings of a group, however a value is written', () => {
    const defs = settings.settingGroups(catalogue, '')[0]!.read;
    expect(settings.changedCount(defs, { XEN_SLOTS: '2' }, {})).toBe(1);
    expect(settings.changedCount(defs, { XEN_SLOTS: '4' }, {})).toBe(0);
    expect(settings.changedCount(defs, { XEN_SLOTS: '2', XEN_KV: '1' }, { XEN_SLOTS: '2' })).toBe(1);
  });
});

describe('a plan the server refuses', () => {
  const refused: Plan = {
    loads: false,
    cards: [],
    kv: { pool_tokens: 0, per_card_gib: 0, contexts: 0 },
    host: { pinned_gib: 0, free_gib: 0, prefix_cache_gib: 0 },
    experts: null,
    problems: [
      {
        level: 'error',
        setting: 'XEN_KV',
        text: 'Will not load: --kv int8-v4h: one of int8, bf16, int8-v4',
        fixes: [],
      },
    ],
    command: '',
  };

  it('is told apart from a plan that ran and does not fit', () => {
    expect(settings.refusedBeforePlanning(refused)).toBe(true);
    const tight: Plan = {
      ...refused,
      cards: [{ index: 0, usable_gib: 31, free_gib: 0, parts: [] }],
    };
    expect(settings.refusedBeforePlanning(tight)).toBe(false);
    expect(settings.refusedBeforePlanning({ ...tight, loads: true, problems: [] })).toBe(false);
  });

  it('sums up as its reason', () => {
    expect(settings.planSummary(refused)).toEqual({
      level: 'error',
      text: 'Will not load: --kv int8-v4h: one of int8, bf16, int8-v4',
    });
  });
});

// Qwen4-35B-A3B on one card with its shipped preset, as --plan sized it: 2,066 of the 10,240 experts stay cold.
function oneCardMoe(over: Partial<PlanExperts> = {}, pool = 1048576): Plan {
  return {
    loads: true,
    cards: [
      {
        index: 0,
        usable_gib: 31.85,
        free_gib: 0.0,
        parts: [
          { id: 'weights', label: 'Weights', gib: 2.65 },
          { id: 'other', label: 'Hot experts', gib: 12.35 },
          { id: 'kv_pool', label: 'KV pool', gib: 9.37 },
        ],
      },
    ],
    kv: { pool_tokens: pool, per_card_gib: (9.37 * pool) / 1048576, contexts: pool / 262144 },
    host: { pinned_gib: 8.07, free_gib: 55.6, prefix_cache_gib: 4 },
    experts: {
      total: 10240,
      moe_layers: 40,
      hot: 8174,
      hot_most: 8174,
      hot_asked: null,
      card_mib_each: 1.55,
      host_mib_each: 1.55,
      hot_gib: 12.35,
      cold_gib: 3.12,
      cold_most: 10240,
      pool_holds: 2066,
      ...over,
    },
    problems: [],
    command: '',
  };
}

describe('the experts of a MoE plan', () => {
  it('says where they sit, what one costs, and what KV lending lends back', () => {
    const lines = settings.expertLines(oneCardMoe(), true);
    const text = (label: string) => lines.find((l) => l.label === label)?.text ?? '';
    expect(text('Routed experts')).toContain('10,240 (40 layers × 256)');
    expect(text('In VRAM (hot)')).toContain('8,174, 12.4 GiB per card. Auto');
    expect(text('In host RAM (cold)')).toContain('2,066, 3.1 GiB pinned');
    expect(text('KV lending')).toContain('up to 2,066 of the 2,066 cold experts');
    expect(text('Room to move')).toContain('up to 8,174 more can leave VRAM');
    expect(text('1,000 to host RAM')).toContain('Frees 1.51 GiB of VRAM on every card');
    expect(settings.expertLines(oneCardMoe(), false).some((l) => l.label === 'KV lending')).toBe(false);
  });

  it('names a pinned count and what would fit', () => {
    const text = settings.expertLines(oneCardMoe({ hot: 6000, hot_asked: 6000 }), false)[1]!.text;
    expect(text).toContain('set to 6,000; up to 8,174 would fit');
  });

  it('prices a move by the plan: VRAM freed, host RAM pinned, KV tokens the VRAM would hold', () => {
    const m = settings.expertMove(oneCardMoe(), 1000);
    expect(m.hot).toBe(7174);
    expect(m.vramGib).toBeCloseTo(1.5137, 3);
    expect(m.hostGib).toBeCloseTo(1.5137, 3);
    expect(m.kvTokens).toBeGreaterThan(169000);
    expect(m.kvTokens).toBeLessThan(170000);
  });

  it('moves no more than the host RAM pins', () => {
    expect(settings.expertsMovable(oneCardMoe().experts!)).toBe(8174);
    expect(settings.expertsMovable(oneCardMoe({ cold_most: 3066 }).experts!)).toBe(1000);
    expect(settings.expertsMovable(oneCardMoe({ cold_most: 1000 }).experts!)).toBe(0);
  });

  it('shows in the price card and the value table', () => {
    const d = def('XEN_KV_POOL_TOKENS', 'Capacity and memory');
    const rows = settings.priceRows(d, '1048576', oneCardMoe(), oneCardMoe({ hot: 10240 }));
    expect(rows.memory).toContain(
      'Experts in VRAM 8,174 of 10,240 (2,066 fewer than saved), 3.1 GiB of host RAM',
    );
    const table = settings.valueTable(d, [{ value: '1048576', plan: oneCardMoe() }], '1048576', '1048576');
    expect(table[0]!.experts).toBe('8,174');
  });
});

describe('the plan at a glance', () => {
  it('gives each figure and how far it moved from the saved plan', () => {
    const saved = oneCardMoe({ hot: 10240 }, 655360);
    const facts = settings.glanceFacts(oneCardMoe(), saved);
    const fact = (id: string) => facts.find((x) => x.id === id);
    expect(fact('pool')).toMatchObject({ value: '1,048,576 tokens', delta: '+60%' });
    expect(fact('contexts')).toMatchObject({ value: '4.0', delta: '+1.5' });
    expect(fact('experts')).toMatchObject({ value: '8,174 of 10,240', delta: '−2,066' });
    expect(fact('host')?.value).toBe('8.1 GiB of 56 GiB free');
  });

  it('compares with nothing without a saved plan, and has no experts on a dense model', () => {
    const facts = settings.glanceFacts({ ...oneCardMoe(), experts: null }, null);
    expect(facts.every((x) => x.delta === null)).toBe(true);
    expect(facts.some((x) => x.id === 'experts')).toBe(false);
  });
});
