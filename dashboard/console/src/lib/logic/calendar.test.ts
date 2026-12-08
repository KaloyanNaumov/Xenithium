import { describe, expect, it } from 'vitest';
import type { PowerDay } from '../api/types.ts';
import * as c from './calendar.ts';

const day = (date: string, cost: number, over: Partial<PowerDay> = {}): PowerDay => ({
  date,
  energy_kwh: cost * 6,
  cost,
  energy_cost: cost,
  token_cost: null,
  requests: 10,
  complete: true,
  ...over,
});

describe('months and days', () => {
  it('lays a month out in whole weeks, from the week day the place starts with', () => {
    const monday = c.weeks('2026-11', 1);
    expect(monday).toHaveLength(6); // November 2026 starts on a Sunday
    expect(monday[0]).toEqual([null, null, null, null, null, null, '2026-11-01']);
    expect(monday.at(-1)?.[0]).toBe('2026-11-30');
    const sunday = c.weeks('2026-11', 0);
    expect(sunday).toHaveLength(5);
    expect(sunday[0]?.[0]).toBe('2026-11-01');
    expect(sunday.flat().filter(Boolean)).toHaveLength(30);
  });
  it('knows leap years and year ends', () => {
    expect(c.lastOf('2028-02')).toBe('2028-02-29');
    expect(c.addMonths('2026-12', 1)).toBe('2027-01');
    expect(c.addMonths('2026-01', -1)).toBe('2025-12');
    expect(c.addDays('2026-12-31', 1)).toBe('2027-01-01');
    // The night clocks change: still the next day.
    expect(c.addDays('2026-10-25', 1)).toBe('2026-10-26');
  });
  it('names them', () => {
    expect(c.monthTitle('2026-11')).toBe('November 2026');
    expect(c.dayTitle('2026-11-18')).toBe('Wednesday, November 18');
    expect(c.weekdays(1).map((d) => d.short)).toEqual(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']);
  });
  it('takes only days that exist from a link', () => {
    expect(c.parseDate('2026-11-18')).toBe('2026-11-18');
    for (const bad of ['2026-02-30', '2026-13-01', '18.11.2026', '', null])
      expect(c.parseDate(bad)).toBeNull();
  });
  it('starts the week on Monday when the browser does not say', () => {
    expect(c.firstWeekday('not a locale')).toBe(1);
    expect(c.firstWeekday('de-DE')).toBe(1);
  });
});

describe('moving by arrow keys', () => {
  const has = (d: string) => d >= '2026-11-02' && d <= '2026-11-24' && d !== '2026-11-08';
  it('goes by days and weeks, and over days without figures', () => {
    expect(c.step('2026-11-18', 'ArrowLeft', has)).toBe('2026-11-17');
    expect(c.step('2026-11-18', 'ArrowUp', has)).toBe('2026-11-11');
    expect(c.step('2026-11-09', 'ArrowLeft', has)).toBe('2026-11-07');
    expect(c.step('2026-11-24', 'ArrowRight', has)).toBeNull();
    expect(c.step('2026-11-18', 'Enter', has)).toBeNull();
  });
});

describe('the month in numbers', () => {
  it('leaves the running day out of the average, and counts days over the budget', () => {
    const t = c.monthTotals(
      [day('2026-11-22', 1), day('2026-11-23', 3), day('2026-11-24', 0.5)],
      '2026-11-24',
      2,
    );
    expect(t.cost).toBeCloseTo(4.5);
    expect(t.average).toBe(2);
    expect(t.highest?.date).toBe('2026-11-23');
    expect(t.over).toBe(1);
    expect(t.days).toBe(3);
  });
  it('judges the budget by electricity, not by token prices', () => {
    expect(c.overBudget(day('2026-11-22', 9, { energy_cost: 1 }), 2)).toBe(false);
    expect(c.overBudget(day('2026-11-22', 9), null)).toBe(false);
  });
  it('says nothing about a month without figures', () => {
    expect(c.monthTotals([], '2026-11-24', 2)).toMatchObject({ average: null, highest: null, days: 0 });
  });
});
