import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CoalescedTask } from './coalesce.ts';

describe('CoalescedTask', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  /** A task whose runs are counted and that finishes when its promise is resolved */
  function rig(minGapMs: number) {
    let runs = 0;
    let finish: () => void = () => {};
    const task = new CoalescedTask(
      () => {
        runs++;
        return new Promise<void>((resolve) => (finish = resolve));
      },
      minGapMs,
      () => Date.now(),
    );
    return { task, runs: () => runs, finish: () => finish() };
  }

  it('runs a first ask at once', async () => {
    const r = rig(5000);
    r.task.request();
    await vi.advanceTimersByTimeAsync(0);
    expect(r.runs()).toBe(1);
  });

  it('turns a storm of asks into one run per gap, and keeps the last ask', async () => {
    const r = rig(5000);
    r.task.request();
    await vi.advanceTimersByTimeAsync(0);
    r.finish();
    for (let i = 0; i < 10_000; i++) r.task.request();
    await vi.advanceTimersByTimeAsync(4999);
    expect(r.runs()).toBe(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(r.runs()).toBe(2);
  });

  it('runs once more after a run that was asked again while under way', async () => {
    const r = rig(0);
    r.task.request();
    await vi.advanceTimersByTimeAsync(0);
    r.task.request();
    r.task.request();
    await vi.advanceTimersByTimeAsync(100);
    expect(r.runs()).toBe(1);
    r.finish();
    await vi.advanceTimersByTimeAsync(0);
    expect(r.runs()).toBe(2);
  });

  it('drops a waiting run on cancel', async () => {
    const r = rig(5000);
    r.task.request();
    await vi.advanceTimersByTimeAsync(0);
    r.finish();
    r.task.request();
    r.task.cancel();
    await vi.advanceTimersByTimeAsync(10_000);
    expect(r.runs()).toBe(1);
  });
});
