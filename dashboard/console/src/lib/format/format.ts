/**
 * Numbers as the console writes them: tabular, with units in the same string, a real minus sign,
 * and "~" in front of estimates.
 */
import type { Currency } from '../api/types.ts';

export const MINUS = '−';
export const DASH = '-';
const NBSP = String.fromCharCode(160);

const cache = new Map<string, Intl.NumberFormat>();

function nf(min: number, max: number): Intl.NumberFormat {
  const key = `${min}:${max}`;
  let f = cache.get(key);
  if (!f) {
    f = new Intl.NumberFormat('en-US', { minimumFractionDigits: min, maximumFractionDigits: max });
    cache.set(key, f);
  }
  return f;
}

function usable(n: number | null | undefined): n is number {
  return typeof n === 'number' && Number.isFinite(n);
}

function withMinus(s: string): string {
  return s.startsWith('-') ? MINUS + s.slice(1) : s;
}

/** 1234.5 → "1,235" */
export function int(n: number | null | undefined): string {
  return usable(n) ? withMinus(nf(0, 0).format(n === 0 ? 0 : n)) : DASH;
}

/** Fixed digits: fixed(2.306, 2) → "2.31" */
export function fixed(n: number | null | undefined, digits: number): string {
  return usable(n) ? withMinus(nf(digits, digits).format(n)) : DASH;
}

export function tokens(n: number | null | undefined): string {
  return usable(n) ? `${int(n)} tok` : DASH;
}

export function tokPerSec(n: number | null | undefined): string {
  return usable(n) ? `${int(n)} tok/s` : DASH;
}

export function gib(n: number | null | undefined, digits = 1): string {
  return usable(n) ? `${fixed(n, digits)} GiB` : DASH;
}

/** "11.4 ms", "860 ms" → "0.86 s" from one second down to 100 ms is a caller's choice; see seconds(). */
export function ms(n: number | null | undefined, digits = 1): string {
  return usable(n) ? `${fixed(n, digits)} ms` : DASH;
}

/** Milliseconds shown as seconds: 860 → "0.86 s", 12_400 → "12.4 s" */
export function seconds(milliseconds: number | null | undefined): string {
  if (!usable(milliseconds)) return DASH;
  const s = milliseconds / 1000;
  return `${fixed(s, s < 10 ? 2 : 1)} s`;
}

export function watts(n: number | null | undefined): string {
  return usable(n) ? `${int(n)} W` : DASH;
}

export function kwh(n: number | null | undefined): string {
  return usable(n) ? `${fixed(n, 2)} kWh` : DASH;
}

export function celsius(n: number | null | undefined): string {
  return usable(n) ? `${int(n)} °C` : DASH;
}

/** "1.28 × floor", without the word: ratio(1.283) → "1.28 ×" */
export function ratio(n: number | null | undefined, digits = 2): string {
  return usable(n) ? `${fixed(n, digits)} ×` : DASH;
}

/** A share: percent(0.61) → "61%" */
export function percent(share: number | null | undefined, digits = 0): string {
  return usable(share) ? `${fixed(share * 100, digits)}%` : DASH;
}

/** A change: change(0.06) → "+6%", change(-0.02) → "−2%", no change → "0%" */
export function change(share: number | null | undefined, digits = 0): string {
  if (!usable(share)) return DASH;
  const scaled = share * 100;
  const s = fixed(Math.abs(scaled), digits);
  if (Number(s.replace(/,/g, '')) === 0) return `${s}%`;
  return `${scaled > 0 ? '+' : MINUS}${s}%`;
}

/** Relative change from a to b, null when there is nothing to compare with. */
export function relative(a: number | null | undefined, b: number | null | undefined): number | null {
  return usable(a) && usable(b) && a !== 0 ? b / a - 1 : null;
}

/** 19_900_000 → "19.9M", 3_400 → "3.4K" */
export function compact(n: number | null | undefined): string {
  if (!usable(n)) return DASH;
  const a = Math.abs(n);
  if (a >= 1e9) return `${fixed(n / 1e9, 1)}B`;
  if (a >= 1e6) return `${fixed(n / 1e6, 1)}M`;
  if (a >= 1e4) return `${fixed(n / 1e3, 1)}K`;
  return int(n);
}

/** Context lengths in powers of two: 262144 → "256K" */
export function contextK(n: number): string {
  return n % 1024 === 0 ? `${int(n / 1024)}K` : int(n);
}

const SYMBOL: Record<Currency, string> = { USD: '$', EUR: '€', AZN: '₼' };

/** Two decimals from ten cents up; below that, two significant digits: $1.04, $0.043, $0.00012 */
export function money(amount: number | null | undefined, currency: Currency = 'USD'): string {
  if (!usable(amount)) return DASH;
  const a = Math.abs(amount);
  const sign = amount < 0 ? MINUS : '';
  const sym = SYMBOL[currency];
  if (a === 0) return `${sign}${sym}0.00`;
  if (a >= 0.1) return `${sign}${sym}${nf(2, 2).format(a)}`;
  // Digits after the point so that two significant ones remain, after rounding.
  let digits = 1 - Math.floor(Math.log10(a));
  if (Number(a.toFixed(digits)) >= 10 ** (2 - digits)) digits -= 1;
  // A price of 0.05 reads $0.05, not $0.050.
  const text = a.toFixed(Math.min(digits, 12)).replace(/(\.\d\d\d*?)0+$/, '$1');
  return `${sign}${sym}${text}`;
}

export function currencySymbol(currency: Currency): string {
  return SYMBOL[currency];
}

/** Estimates start with "~": estimate("$1.62") → "~ $1.62" */
export function estimate(text: string): string {
  return text === DASH ? DASH : `~${NBSP}${text}`;
}

/** "1 change", "2 changes" */
export function plural(n: number, one: string, many = `${one}s`): string {
  return `${int(n)} ${n === 1 ? one : many}`;
}

/** 11_520 s → "3 h 12 min", 95 s → "1 min 35 s" */
export function duration(totalSeconds: number | null | undefined): string {
  if (!usable(totalSeconds)) return DASH;
  const s = Math.max(0, Math.floor(totalSeconds));
  const d = Math.floor(s / 86_400);
  const h = Math.floor((s % 86_400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return `${d} d ${h} h`;
  if (h > 0) return `${h} h ${m} min`;
  if (m > 0) return m >= 10 || s % 60 === 0 ? `${m} min` : `${m} min ${s % 60} s`;
  return `${s} s`;
}

const pad = (n: number): string => String(n).padStart(2, '0');

/** Local clock time, 24 hours: "15:22" */
export function clock(msEpoch: number): string {
  const d = new Date(msEpoch);
  return `${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function clockSeconds(msEpoch: number): string {
  return `${clock(msEpoch)}:${pad(new Date(msEpoch).getSeconds())}`;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** "Nov 22" */
export function day(msEpoch: number): string {
  const d = new Date(msEpoch);
  return `${MONTHS[d.getMonth()] ?? ''} ${d.getDate()}`;
}

/** "Nov 22, 18:40" */
export function dayClock(msEpoch: number): string {
  return `${day(msEpoch)}, ${clock(msEpoch)}`;
}

/** "now", "15:02", "yesterday", "Nov 22" */
export function when(msEpoch: number, nowMs: number): string {
  if (nowMs - msEpoch < 60_000) return 'now';
  const a = new Date(msEpoch);
  const b = new Date(nowMs);
  const midnight = new Date(b.getFullYear(), b.getMonth(), b.getDate()).getTime();
  if (a.getTime() >= midnight) return clock(msEpoch);
  const before = new Date(b.getFullYear(), b.getMonth(), b.getDate() - 1).getTime();
  return a.getTime() >= before ? 'yesterday' : day(msEpoch);
}

/** "4 × Arc Pro B70" from card names */
export function cardsText(cards: { name: string }[]): string {
  const name = cards[0]?.name.replace(/^Intel /, '');
  return name ? `${cards.length} × ${name}` : 'no cards';
}

/** A client as the requests log names it, in words: "chat@local" → "Chat, this machine" */
export function clientName(client: string | null | undefined): string {
  if (!client) return DASH;
  if (client === 'bench') return 'Benchmark';
  if (client === 'lab') return 'Lab';
  const chat = /^chat@(.+)$/.exec(client)?.[1];
  if (!chat) return client;
  return chat === 'local' ? 'Chat, this machine' : `Chat, ${chat}`;
}
