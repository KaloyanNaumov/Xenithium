/** Axis steps people can read: 0 to a round top in at most five intervals. */
export function niceScale(max: number, intervals = 5): { top: number; step: number } {
  if (!Number.isFinite(max) || max <= 0) return { top: 1, step: 1 };
  const raw = (max * 1.05) / intervals;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const m = raw / pow;
  const unit = m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10;
  const step = unit * pow;
  return { top: Math.ceil((max * 1.05) / step) * step, step };
}

export function ticks(top: number, step: number): number[] {
  const n = Math.round(top / step);
  return Array.from({ length: n + 1 }, (_, i) => Number((i * step).toPrecision(12)));
}
