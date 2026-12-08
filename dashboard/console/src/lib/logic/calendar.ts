/**
 * The calendar of days. Dates are local "YYYY-MM-DD" and months "YYYY-MM", as the backend writes them;
 * the arithmetic is done in UTC on those, so clock changes never move a day.
 */
import type { PowerDay } from '../api/types.ts';

const MONTHS = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
];
/** 0 is Sunday, as in Date */
const WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];

const pad = (n: number): string => String(n).padStart(2, '0');

function utc(date: string): Date {
  const [y = 1970, m = 1, d = 1] = date.split('-').map(Number);
  return new Date(Date.UTC(y, m - 1, d));
}

function text(d: Date): string {
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
}

/** A day that exists, or null: for links someone typed. */
export function parseDate(s: string | null): string | null {
  return s !== null && /^\d{4}-\d{2}-\d{2}$/.test(s) && text(utc(s)) === s ? s : null;
}

/** The local day of a moment */
export function dateOf(msEpoch: number): string {
  const d = new Date(msEpoch);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

export function monthOf(date: string): string {
  return date.slice(0, 7);
}

export function addDays(date: string, n: number): string {
  const d = utc(date);
  d.setUTCDate(d.getUTCDate() + n);
  return text(d);
}

export function addMonths(month: string, n: number): string {
  const d = utc(`${month}-01`);
  d.setUTCMonth(d.getUTCMonth() + n);
  return monthOf(text(d));
}

export function lastOf(month: string): string {
  return addDays(`${addMonths(month, 1)}-01`, -1);
}

/** The weeks of a month. Days of the months around it are null. */
export function weeks(month: string, firstDay: number): (string | null)[][] {
  const first = `${month}-01`;
  const lead = (utc(first).getUTCDay() - firstDay + 7) % 7;
  const days = Number(lastOf(month).slice(8));
  const cells: (string | null)[] = [
    ...Array<null>(lead).fill(null),
    ...Array.from({ length: days }, (_, i) => `${month}-${pad(i + 1)}`),
  ];
  while (cells.length % 7 !== 0) cells.push(null);
  return Array.from({ length: cells.length / 7 }, (_, i) => cells.slice(i * 7, i * 7 + 7));
}

export function weekdays(firstDay: number): { short: string; long: string }[] {
  return Array.from({ length: 7 }, (_, i) => {
    const long = WEEKDAYS[(firstDay + i) % 7] ?? '';
    return { short: long.slice(0, 3), long };
  });
}

/** The week's first day where the browser is: 0 Sunday, 1 Monday, 6 Saturday. Monday when it does not say. */
export function firstWeekday(locale: string): number {
  try {
    const l = new Intl.Locale(locale) as Intl.Locale & {
      getWeekInfo?: () => { firstDay: number };
      weekInfo?: { firstDay: number };
    };
    const day = l.getWeekInfo?.().firstDay ?? l.weekInfo?.firstDay;
    return day === undefined ? 1 : day % 7;
  } catch {
    return 1;
  }
}

/** "November 2026" */
export function monthTitle(month: string): string {
  return `${MONTHS[Number(month.slice(5, 7)) - 1] ?? ''} ${month.slice(0, 4)}`;
}

/** "Wednesday, November 18" */
export function dayTitle(date: string): string {
  const d = utc(date);
  return `${WEEKDAYS[d.getUTCDay()] ?? ''}, ${MONTHS[d.getUTCMonth()] ?? ''} ${d.getUTCDate()}`;
}

/** Where an arrow key goes: the next day on that side that has figures, or null. */
export function step(from: string, key: string, has: (date: string) => boolean, limit = 62): string | null {
  const by = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 }[key];
  if (by === undefined) return null;
  let at = from;
  for (let i = 0; i < limit; i += Math.abs(by)) {
    at = addDays(at, by);
    if (has(at)) return at;
  }
  return null;
}

export interface MonthTotals {
  cost: number;
  energy_cost: number;
  energy_kwh: number;
  requests: number;
  /** Days with figures, the running one included */
  days: number;
  /** Over finished days only: today's is not a whole day yet */
  average: number | null;
  highest: PowerDay | null;
  /** Days whose electricity went over the budget */
  over: number;
}

export function monthTotals(days: PowerDay[], today: string, budget: number | null): MonthTotals {
  const sum = (fn: (d: PowerDay) => number) => days.reduce((s, d) => s + fn(d), 0);
  const done = days.filter((d) => d.date !== today);
  return {
    cost: sum((d) => d.cost),
    energy_cost: sum((d) => d.energy_cost),
    energy_kwh: sum((d) => d.energy_kwh),
    requests: sum((d) => d.requests),
    days: days.length,
    average: done.length === 0 ? null : done.reduce((s, d) => s + d.cost, 0) / done.length,
    highest: days.reduce<PowerDay | null>((top, d) => (top === null || d.cost > top.cost ? d : top), null),
    over: days.filter((d) => overBudget(d, budget)).length,
  };
}

/** The budget is for electricity, whatever prices the tokens. */
export function overBudget(d: PowerDay, budget: number | null): boolean {
  return budget !== null && budget > 0 && d.energy_cost > budget;
}
