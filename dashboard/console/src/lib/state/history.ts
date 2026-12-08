/** Fifteen minutes of engine ticks, kept in the browser. Longer history comes from the console backend. */
import type { EngineTick, HistoryPoint } from '../api/types.ts';

export const WINDOW_MS = 15 * 60_000;

/** Ticks that arrived between two redraws, as one point. */
export function mergeTicks(ticks: EngineTick[]): HistoryPoint | null {
  const last = ticks.at(-1);
  if (!last) return null;
  const stepped = ticks.filter((t) => t.step_ms !== null);
  const sum = (pick: (t: EngineTick) => number) => ticks.reduce((s, t) => s + pick(t), 0);
  return {
    t_ms: last.t_ms,
    gen_tok_s: sum((t) => t.gen_tok_s) / ticks.length,
    step_ms_p50:
      stepped.length > 0 ? stepped.reduce((s, t) => s + (t.step_ms?.p50 ?? 0), 0) / stepped.length : null,
    decode_floor_ms: last.decode_floor_ms,
    running: last.queue.running,
    loop_s: {
      prefill: sum((t) => t.loop_s.prefill),
      restore: sum((t) => t.loop_s.restore),
      decode: sum((t) => t.loop_s.decode),
      idle: sum((t) => t.loop_s.idle),
    },
  };
}

/** Adds a point in time order and drops what left the window. */
export function push(points: HistoryPoint[], p: HistoryPoint): HistoryPoint[] {
  const start = p.t_ms - WINDOW_MS;
  const kept = points.filter((x) => x.t_ms >= start && x.t_ms < p.t_ms);
  kept.push(p);
  return kept;
}

/**
 * Fills what this page did not receive (before it opened, or while its tab was hidden) from the
 * backend's history, which is thinner. Points closer than gapMs to one already here are left out.
 */
export function backfill(older: HistoryPoint[], points: HistoryPoint[], gapMs = 5000): HistoryPoint[] {
  const near = (t: number) => points.some((p) => Math.abs(p.t_ms - t) < gapMs);
  const missing = older.filter((p) => !near(p.t_ms));
  return [...missing, ...points].sort((x, y) => x.t_ms - y.t_ms);
}

export function loopShares(points: HistoryPoint[]): HistoryPoint['loop_s'] | null {
  const s = { prefill: 0, restore: 0, decode: 0, idle: 0 };
  for (const p of points) {
    s.prefill += p.loop_s.prefill;
    s.restore += p.loop_s.restore;
    s.decode += p.loop_s.decode;
    s.idle += p.loop_s.idle;
  }
  const total = s.prefill + s.restore + s.decode + s.idle;
  if (total <= 0) return null;
  return {
    prefill: s.prefill / total,
    restore: s.restore / total,
    decode: s.decode / total,
    idle: s.idle / total,
  };
}
