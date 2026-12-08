import { describe, expect, it } from 'vitest';
import type { Catalogue, Plan, SettingDef } from '../api/types.ts';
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
    def('XEN_HOT_EXPERTS', 'Capacity and memory', { name: 'Hot experts in VRAM', ...unread }),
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
    expect(capacity.unread.map((d) => d.key)).toEqual(['XEN_HOT_EXPERTS']);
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
