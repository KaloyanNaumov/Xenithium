/** Cost maths. The console backend computes prices; the app multiplies them by a request's tokens. */
import type {
  Currency,
  ListPrices,
  PowerQuarter,
  PowerToday,
  Tariff,
  TokenPrices,
  Usage,
} from '../api/types.ts';
import * as f from '../format/format.ts';

/** One request's cost: its prompt, cached and output tokens times today's three prices per 1M. */
export function requestCost(usage: Usage, prices: TokenPrices): number | null {
  const cached = Math.min(usage.prompt_tokens_details?.cached_tokens ?? 0, usage.prompt_tokens);
  const read = usage.prompt_tokens - cached;
  const parts: [number, number | null][] = [
    [read, prices.prompt_read],
    [cached, prices.prompt_cached],
    [usage.completion_tokens, prices.output],
  ];
  let sum = 0;
  for (const [tokens, price] of parts) {
    if (tokens === 0) continue;
    if (price === null) return null; // part of the cost is unknown, so the total is
    sum += (tokens * price) / 1e6;
  }
  return sum;
}

/** The operator's price list as three usable prices, or null while input or output is missing. */
export function listPrices(p: ListPrices): TokenPrices | null {
  if (p.input === null || p.output === null) return null;
  return { prompt_read: p.input, prompt_cached: p.input_cached ?? p.input, output: p.output };
}

/** The prices requests are charged at: the operator's when chosen and complete, else electricity. */
export function pricesInUse(tariff: Tariff, today: Pick<PowerToday, 'prices_per_1m'>): TokenPrices {
  return (tariff.method === 'tokens' ? listPrices(tariff.token_prices) : null) ?? today.prices_per_1m;
}

export interface TokenCost {
  input: number;
  input_cached: number;
  output: number;
  total: number;
}

/** Today's tokens at given prices, split as price lists are. */
export function tokenCost(
  tokens: { prompt_read: number; prompt_cached: number; output: number },
  prices: TokenPrices,
): TokenCost {
  const at = (n: number, price: number | null) => (n * (price ?? 0)) / 1e6;
  const input = at(tokens.prompt_read, prices.prompt_read);
  const input_cached = at(tokens.prompt_cached, prices.prompt_cached);
  const output = at(tokens.output, prices.output);
  return { input, input_cached, output, total: input + input_cached + output };
}

/** Share of a prompt that came from the prefix cache. */
export function cachedShare(promptTokens: number, cachedTokens: number): number | null {
  return promptTokens > 0 ? Math.min(1, cachedTokens / promptTokens) : null;
}

/** How many times cheaper the cache is than reading. */
export function cacheAdvantage(prices: TokenPrices): number | null {
  const { prompt_read: read, prompt_cached: cached } = prices;
  return read !== null && cached !== null && cached > 0 ? read / cached : null;
}

export type BudgetState =
  | { kind: 'early' }
  | { kind: 'none' }
  | { kind: 'on-track'; title: string; text: string }
  | { kind: 'over'; title: string; text: string };

/** The line over the tiles. Over budget only alerts: it never stops serving. */
export function budgetState(
  projected: number | null,
  budget: number | null,
  currency: Currency,
): BudgetState {
  if (projected === null) return { kind: 'early' };
  if (budget === null || budget <= 0) return { kind: 'none' };
  const p = f.money(projected, currency);
  const b = f.money(budget, currency);
  return projected > budget
    ? {
        kind: 'over',
        title: `At this pace today costs about ${p}, over the ${b} budget`,
        text: 'Lower one of these in Configure, or leave it: serving continues either way.',
      }
    : {
        kind: 'on-track',
        title: 'On track',
        text: `About ${p} by midnight at this pace, within the ${b} budget.`,
      };
}

export function quarterWatts(q: PowerQuarter): number {
  return q.prefill_w + q.restore_w + q.decode_w + q.idle_w + q.host_w;
}

/** Boards + host. Null when the boards' counters are not readable: the host alone would pass for the total. */
export function totalWatts(boards: number | null, host: number | null): number | null {
  return boards === null ? null : boards + (host ?? 0);
}

/** Reads "$0.15", "0,15" or "0.15". Null when it is not an amount. */
export function parseAmount(text: string): number | null {
  const t = text.replace(/[^\d.,-]/g, '').replace(',', '.');
  if (t === '' || !/^\d*\.?\d+$/.test(t)) return null;
  const n = Number(t);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

/** The value at rank p (0 to 1) of a list, by nearest rank. Null when empty. */
export function percentile(values: number[], p: number): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1))] ?? null;
}
