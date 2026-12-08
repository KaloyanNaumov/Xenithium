import { describe, expect, it } from 'vitest';
import * as f from './format.ts';

describe('numbers', () => {
  it('groups thousands and uses a real minus sign', () => {
    expect(f.int(1138915)).toBe('1,138,915');
    expect(f.int(-1200)).toBe('−1,200');
    expect(f.int(-0)).toBe('0');
    expect(f.fixed(-2.5, 1)).toBe('−2.5');
  });
  it('shows a dash for what is unknown, never 0', () => {
    for (const bad of [null, undefined, NaN, Infinity]) {
      expect(f.int(bad)).toBe('-');
      expect(f.ms(bad)).toBe('-');
      expect(f.money(bad)).toBe('-');
      expect(f.change(bad)).toBe('-');
    }
    expect(f.estimate(f.money(null))).toBe('-');
  });
  it('keeps the unit in the same string', () => {
    expect(f.ms(11.4)).toBe('11.4 ms');
    expect(f.gib(17.6)).toBe('17.6 GiB');
    expect(f.tokens(319812)).toBe('319,812 tok');
    expect(f.tokPerSec(1690.4)).toBe('1,690 tok/s');
    expect(f.watts(655)).toBe('655 W');
    expect(f.kwh(6.948)).toBe('6.95 kWh');
    expect(f.seconds(860)).toBe('0.86 s');
    expect(f.seconds(12400)).toBe('12.4 s');
  });
});

describe('ratios and changes', () => {
  it('writes ratios to a floor', () => expect(f.ratio(1.283)).toBe('1.28 ×'));
  it('signs changes', () => {
    expect(f.change(0.06)).toBe('+6%');
    expect(f.change(-0.02)).toBe('−2%');
    expect(f.change(0.001)).toBe('0%');
    expect(f.change(-0.001)).toBe('0%');
  });
  it('has no relative change without a base', () => {
    expect(f.relative(0, 5)).toBeNull();
    expect(f.relative(null, 5)).toBeNull();
    expect(f.relative(187, 198)).toBeCloseTo(0.0588, 3);
  });
});

describe('money', () => {
  it('shows cents from ten cents up', () => {
    expect(f.money(1.04)).toBe('$1.04');
    expect(f.money(0.2)).toBe('$0.20');
    expect(f.money(1234.5)).toBe('$1,234.50');
  });
  it('shows two significant digits below that', () => {
    expect(f.money(0.097)).toBe('$0.097');
    expect(f.money(0.043)).toBe('$0.043');
    expect(f.money(0.0056)).toBe('$0.0056');
    expect(f.money(0.00012)).toBe('$0.00012');
    expect(f.money(0.0000048)).toBe('$0.0000048');
    expect(f.money(0.05)).toBe('$0.05');
    expect(f.money(0.001)).toBe('$0.001');
    expect(f.money(0.0001)).toBe('$0.0001');
  });
  it('does not grow a digit when rounding carries', () => {
    expect(f.money(0.0996)).toBe('$0.10');
    expect(f.money(0.00997)).toBe('$0.01');
  });
  it('knows the currencies and zero', () => {
    expect(f.money(0)).toBe('$0.00');
    expect(f.money(2, 'EUR')).toBe('€2.00');
    expect(f.money(2, 'AZN')).toBe('₼2.00');
    expect(f.money(-0.5)).toBe('−$0.50');
  });
});

describe('compact counts', () => {
  it('uses M for millions', () => {
    expect(f.compact(19_900_000)).toBe('19.9M');
    expect(f.compact(612)).toBe('612');
    expect(f.compact(12_400)).toBe('12.4K');
  });
  it('writes context lengths in K', () => {
    expect(f.contextK(262144)).toBe('256K');
    expect(f.contextK(5000)).toBe('5,000');
  });
});

describe('time', () => {
  it('writes durations', () => {
    expect(f.duration(11_520)).toBe('3 h 12 min');
    expect(f.duration(95)).toBe('1 min 35 s');
    expect(f.duration(71)).toBe('1 min 11 s');
    expect(f.duration(2280)).toBe('38 min');
    expect(f.duration(360)).toBe('6 min');
    expect(f.duration(90_000)).toBe('1 d 1 h');
  });
  it('writes when something happened', () => {
    const now = new Date(2026, 10, 22, 15, 30).getTime();
    expect(f.when(now - 5_000, now)).toBe('now');
    expect(f.when(new Date(2026, 10, 22, 15, 2).getTime(), now)).toBe('15:02');
    expect(f.when(new Date(2026, 10, 21, 23, 59).getTime(), now)).toBe('yesterday');
    expect(f.when(new Date(2026, 10, 20, 23, 59).getTime(), now)).toBe('Nov 20');
  });
});

describe('estimates and words', () => {
  it('starts estimates with ~', () => expect(f.estimate('$1.62')).toBe('~ $1.62'));
  it('agrees in number', () => {
    expect(f.plural(1, 'change')).toBe('1 change');
    expect(f.plural(2, 'change')).toBe('2 changes');
  });
  it('names clients', () => {
    expect(f.clientName('chat@local')).toBe('Chat, this machine');
    expect(f.clientName('chat@192.168.1.20')).toBe('Chat, 192.168.1.20');
    expect(f.clientName('bench')).toBe('Benchmark');
    expect(f.clientName('lab')).toBe('Lab');
    expect(f.clientName('agent-runner')).toBe('agent-runner');
    expect(f.clientName('10.0.0.7')).toBe('10.0.0.7');
    expect(f.clientName(null)).toBe('-');
  });
  it('names the cards', () => {
    expect(f.cardsText([{ name: 'Intel Arc Pro B70' }, { name: 'Intel Arc Pro B70' }])).toBe(
      '2 × Arc Pro B70',
    );
    expect(f.cardsText([])).toBe('no cards');
  });
});
