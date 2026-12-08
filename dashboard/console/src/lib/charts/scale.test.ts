import { describe, expect, it } from 'vitest';
import { niceScale, ticks } from './scale.ts';

describe('axis scale', () => {
  it('rounds up to a readable top', () => {
    expect(niceScale(1790)).toEqual({ top: 2000, step: 500 });
    expect(niceScale(12.8)).toEqual({ top: 15, step: 5 });
    expect(niceScale(198)).toEqual({ top: 250, step: 50 });
  });
  it('always leaves room above the data', () => {
    for (const m of [0.003, 1, 9.99, 100, 999, 1000, 123456]) {
      const { top, step } = niceScale(m);
      expect(top).toBeGreaterThan(m);
      expect(top / step).toBeLessThanOrEqual(6);
    }
  });
  it('survives nothing to show', () => {
    expect(niceScale(0)).toEqual({ top: 1, step: 1 });
    expect(niceScale(NaN)).toEqual({ top: 1, step: 1 });
  });
  it('lists ticks without float noise', () => {
    expect(ticks(0.6, 0.2)).toEqual([0, 0.2, 0.4, 0.6]);
  });
});
