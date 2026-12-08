import { describe, expect, it } from 'vitest';
import type { ModelShape, TraceLayer, TraceStep, TraceStepDetail, TraceTokens } from '../api/types.ts';
import {
  attentionOf,
  chances,
  chip,
  contextAt,
  gridColumns,
  laneColumns,
  groupsPerCore,
  kernelFor,
  kernelTime,
  layerAt,
  moveAt,
  nearestLayer,
  perfetto,
  prose,
  replyWords,
  rulerParts,
  shortName,
  stepTitle,
} from './trace.ts';

const step = (
  n: number,
  out: [string, 'draft' | 'model'][],
  phase: TraceStep['phase'] = 'decode',
): TraceStep => ({
  step: n,
  phase,
  t_ms: n * 12,
  step_ms: 11.4,
  capture_ms: 0.2,
  decode_floor_ms: 8.9,
  streams: 8,
  rows_total: 30,
  rows: [],
  drafts: [],
  out: out.map(([text, source], i) => ({ token_id: i, text, source })),
});

describe('the words of a trace', () => {
  it('shows spaces and line breaks so tokens can be told apart', () => {
    expect(prose(' pool')).toBe('pool');
    expect(chip(' pool')).toBe('·pool');
    expect(chip('\n')).toBe('⏎');
    expect(chip('')).toBe('␠');
  });
  it('builds the reply, marking confirmed guesses and the newest step', () => {
    const steps = [
      step(1, [[' Decode', 'model']], 'prefill'),
      step(2, [
        [' speed', 'draft'],
        [' depends', 'model'],
      ]),
    ];
    expect(replyWords(steps, 2)).toEqual([
      { text: ' Decode', guessed: false, fresh: false },
      { text: ' speed', guessed: true, fresh: true },
      { text: ' depends', guessed: false, fresh: true },
    ]);
    expect(replyWords(steps, 1)).toHaveLength(1);
  });
  it('names each step by what it wrote', () => {
    expect(stepTitle(step(1, [[' a', 'model']], 'prefill'))).toMatch(/reading your prompt/);
    expect(
      stepTitle(
        step(4, [
          [' a', 'draft'],
          [' b', 'model'],
        ]),
      ),
    ).toBe('Step 4 of the reply: the next 2 words');
    expect(stepTitle(step(5, [[' a', 'model']]))).toBe('Step 5 of the reply: the next word');
  });
  it('knows the text at every position, cached ones unnamed', () => {
    const tokens: TraceTokens = {
      cached_tokens: 2,
      prompt: [
        { id: 1, text: 'Why' },
        { id: 2, text: '?' },
      ],
    };
    expect(contextAt(tokens, [step(1, [[' Decode', 'model']], 'prefill')], 1)).toEqual([
      null,
      null,
      'Why',
      '?',
      ' Decode',
    ]);
  });
});

describe('the climb through the layers', () => {
  it('moves from looking back to the cards combining', () => {
    expect([0, 0.4, 0.6, 0.9].map(moveAt)).toEqual(['look', 'notes', 'ask', 'share']);
    expect(layerAt(0, 48)).toBe(1);
    expect(layerAt(0.5, 48)).toBe(25);
    expect(layerAt(1, 48)).toBe(48);
  });
  it('finds the nearest layer of a kind', () => {
    const shape = {
      layers: [{ kind: 'gdn' }, { kind: 'gdn' }, { kind: 'gdn' }, { kind: 'attention' }],
    } as ModelShape;
    expect(nearestLayer(shape, 2, 'attention')).toBe(4);
    expect(nearestLayer(shape, 4, 'gdn')).toBe(3);
    expect(nearestLayer({ layers: [{ kind: 'gdn' }] } as ModelShape, 1, 'attention')).toBeNull();
  });
  it('sums attention over heads and divides by their number', () => {
    const layer: TraceLayer = {
      layer: 4,
      kind: 'attention',
      residual_rms: [1],
      router: null,
      attention: {
        kv_pages_read: 1,
        heads: [
          {
            head: 0,
            card: 0,
            rows: [
              {
                keys: [
                  [0, 0.6],
                  [2, 0.4],
                ],
              },
            ],
          },
          { head: 1, card: 0, rows: [{ keys: [[2, 1]] }] },
        ],
      },
    };
    expect(attentionOf(layer, 0, 3)).toEqual([0.3, 0, 0.7]);
    expect(attentionOf({ ...layer, attention: null }, 0, 3)).toBeNull();
  });
});

describe('chances from the stored scores', () => {
  const top: [number, string, number][] = [
    [1, ' a', 3],
    [2, ' b', 2],
    [3, ' c', 0],
  ];
  it('sum to one over what top-p keeps, and mark the engine pick', () => {
    const c = chances(top, 0, 1, 'p', 0.95);
    expect(c.filter((x) => x.kept).reduce((a, x) => a + x.p, 0)).toBeCloseTo(1, 6);
    expect(c[0]!.picked).toBe(true);
    expect(c[0]!.p).toBeGreaterThan(c[1]!.p);
  });
  it('cut long shots with top-p and top-k', () => {
    expect(chances(top, 0, 1, 'p', 0.5).map((x) => x.kept)).toEqual([true, false, false]);
    expect(chances(top, 0, 1, 'k', 2).map((x) => x.kept)).toEqual([true, true, false]);
  });
  it('spread out with a higher temperature, sharpen with a lower one', () => {
    const hot = chances(top, 0, 2, 'p', 1)[0]!.p;
    const cold = chances(top, 0, 0.3, 'p', 1)[0]!.p;
    expect(cold).toBeGreaterThan(hot);
  });
});

describe('the cards', () => {
  it('lay out cores in one row up to 10, then rows of 8, then rows of 16', () => {
    expect(gridColumns(32)).toBe(16);
    expect(gridColumns(20)).toBe(16);
    expect(gridColumns(16)).toBe(8);
    expect(gridColumns(8)).toBe(8);
    expect(gridColumns(10)).toBe(10);
    expect(gridColumns(60)).toBe(16);
  });
  it('lay out bigger tiles in the lane in rows of 8 or 10', () => {
    expect(laneColumns(32)).toBe(8);
    expect(laneColumns(20)).toBe(10);
    expect(laneColumns(8)).toBe(8);
    expect(laneColumns(60)).toBe(8);
  });
  it('deal work-groups out evenly', () => {
    expect(groupsPerCore(10, 4)).toEqual([3, 3, 2, 2]);
    expect(groupsPerCore(2, 4)).toEqual([1, 1, 0, 0]);
  });
  it('drop the driver noise from card names', () => {
    expect(shortName('Intel(R) Arc(TM) Pro B70 Graphics')).toBe('Arc Pro B70');
  });

  const detail: TraceStepDetail = {
    schema: 'xenithium.trace-step/1',
    step: 2,
    level: 'full',
    layers: [],
    scores: [],
    embedding: null,
    busy: [],
    kernels: [
      {
        card: 0,
        kernels: [
          {
            name: 'embed_lookup',
            layer: null,
            kind: 'other',
            start_us: 0,
            end_us: 4,
            work_groups: 8,
            work_group_size: 256,
            bytes_read: 0,
            floor_us: null,
          },
          {
            name: 'expert_gemv_int4',
            layer: 1,
            kind: 'weights',
            start_us: 5,
            end_us: 77,
            work_groups: 320,
            work_group_size: 256,
            bytes_read: 39_772_000,
            floor_us: 65.85,
          },
          {
            name: 'paged_attention_int8',
            layer: 1,
            kind: 'kv',
            start_us: 78,
            end_us: 113,
            work_groups: 128,
            work_group_size: 256,
            bytes_read: 1,
            floor_us: 29,
          },
          {
            name: 'trace_tap',
            layer: 1,
            kind: 'capture',
            start_us: 114,
            end_us: 118,
            work_groups: 4,
            work_group_size: 64,
            bytes_read: 0,
            floor_us: null,
          },
          {
            name: 'lm_head_gemv_int4',
            layer: null,
            kind: 'weights',
            start_us: 120,
            end_us: 240,
            work_groups: 512,
            work_group_size: 256,
            bytes_read: 1,
            floor_us: 112,
          },
        ],
      },
    ],
  };
  it('find a kernel and its time against its floor', () => {
    const k = kernelFor(detail, 0, 'expert_gemv_int4', 1)!;
    const t = kernelTime(k);
    expect(t.us).toBe(72);
    expect(t.ratio).toBeCloseTo(1.093, 3);
    expect(kernelFor(detail, 1, 'expert_gemv_int4', 1)).toBeNull();
  });
  it('split card 1 into parts for the ruler, without the capture kernels', () => {
    const parts = rulerParts(detail);
    expect(parts.map((p) => p.part)).toEqual(['embed', 1, 'scores']);
    expect(parts[1]).toMatchObject({ weights: 72, kv: 35, other: 0, end_us: 113 });
  });
  it('export kernels as trace events, one process per card', () => {
    const out = perfetto([step(2, [[' a', 'model']])], [detail], []) as {
      traceEvents: { ph: string; ts?: number; pid: number }[];
    };
    const x = out.traceEvents.filter((e) => e.ph === 'X');
    expect(x).toHaveLength(5);
    expect(x[1]!.ts).toBe(24_005);
    expect(out.traceEvents.some((e) => e.ph === 'M' && e.pid === 1)).toBe(true);
  });
});
