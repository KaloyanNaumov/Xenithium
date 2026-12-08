/** A simulated day on four cards: the design's own model. */
import type {
  PowerDay,
  PowerDayDetail,
  PowerDays,
  PowerHour,
  PowerQuarter,
  PowerToday,
  Tariff,
} from '../../src/lib/api/types.ts';
import { addDays, dateOf } from '../../src/lib/logic/calendar.ts';
import { listPrices, tokenCost } from '../../src/lib/logic/cost.ts';

const N = 96;
const CARDS = 4;
const IDLE = 34;
const DEC = 172;
const PF = 214;
const RS = 74;
const READ = 7200;
const RESTORE = 150_000;
const OUT = 560;
const PROMPT = 2600;
const DECFRAC = 0.72;
const HIT = 0.65;

function rng(seed: number): () => number {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The load of a day by quarter hour: `level` is how busy the day is, 1 for a usual week day. */
function loadOf(seed: number, level: number): number[] {
  const random = rng(seed);
  return Array.from({ length: N }, (_, i) => {
    const h = i / 4;
    const b =
      h < 7
        ? 0.04
        : h < 9
          ? 0.1 + (h - 7) * 0.3
          : h < 13
            ? 0.8
            : h < 14
              ? 0.45
              : h < 18.5
                ? 0.84
                : h < 22
                  ? 0.35 - (h - 18.5) * 0.08
                  : 0.06;
    return Math.max(0.02, Math.min(0.92, b * level + (random() - 0.5) * 0.14));
  });
}

const LOAD = loadOf(17, 1);

const kwh = (w: number) => (w * 0.25) / 1000;

function quarter(i: number, host: number, day = LOAD) {
  const load = day[i] ?? 0;
  const out = load * 900 * OUT;
  const prompt = load * 900 * PROMPT;
  const read = prompt * (1 - HIT);
  const cached = prompt * HIT;
  let fPf = read / READ / 900;
  let fRs = cached / RESTORE / 900;
  let fDec = load * DECFRAC;
  const busy = fPf + fRs + fDec;
  if (busy > 0.98) {
    const k = 0.98 / busy;
    fPf *= k;
    fRs *= k;
    fDec *= k;
  }
  const fIdle = 1 - fPf - fRs - fDec;
  return {
    out,
    read,
    cached,
    fPf,
    fRs,
    fDec,
    fIdle,
    pf: CARDS * fPf * PF,
    rs: CARDS * fRs * RS,
    dec: CARDS * fDec * DEC,
    idle: CARDS * fIdle * IDLE,
    host,
  };
}

const minutesOf = (hhmm: string) => {
  const [h, m] = hhmm.split(':').map(Number);
  return (h ?? 0) * 60 + (m ?? 0);
};

export function priceAt(tariff: Tariff, quarterIndex: number): number {
  const { off_peak: o } = tariff;
  if (!o.enabled) return tariff.price_per_kwh;
  const t = quarterIndex * 15;
  const from = minutesOf(o.from);
  const to = minutesOf(o.to);
  const inside = from <= to ? t >= from && t < to : t >= from || t < to;
  return inside ? o.price_per_kwh : tariff.price_per_kwh;
}

export function powerToday(nowMs: number, tariff: Tariff): PowerToday {
  const d = new Date(nowMs);
  const dayStart = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const now = Math.max(1, Math.min(N, Math.floor((nowMs - dayStart) / 900_000)));
  const host = tariff.include_host ? tariff.host_estimate_w : 0;
  const q = Array.from({ length: N }, (_, i) => quarter(i, host));
  let energy = 0;
  let spent = 0;
  let all = 0;
  const e = { prefill: 0, restore: 0, decode: 0, idle: 0, host: 0 };
  const c = { prefill: 0, restore: 0, decode: 0, idle: 0 };
  const t = { prompt_read: 0, prompt_cached: 0, output: 0 };
  let ePf = 0;
  let eRs = 0;
  q.forEach((x, i) => {
    const p = priceAt(tariff, i);
    const w = x.pf + x.rs + x.dec + x.idle + x.host;
    all += kwh(w) * p;
    if (i >= now) return;
    energy += kwh(w);
    spent += kwh(w) * p;
    e.prefill += kwh(x.pf);
    e.restore += kwh(x.rs);
    e.decode += kwh(x.dec);
    e.idle += kwh(x.idle);
    e.host += kwh(x.host);
    // host energy is shared by the same time split as the loop
    c.prefill += kwh(x.pf + host * x.fPf) * p;
    c.restore += kwh(x.rs + host * x.fRs) * p;
    c.decode += kwh(x.dec + host * x.fDec) * p;
    c.idle += kwh(x.idle + host * x.fIdle) * p;
    ePf += kwh(x.pf + host * x.fPf);
    eRs += kwh(x.rs + host * x.fRs);
    t.prompt_read += x.read;
    t.prompt_cached += x.cached;
    t.output += x.out;
  });
  const per = (money: number, tokens: number) => (tokens > 0 ? (money / tokens) * 1e6 : null);
  const prices = {
    prompt_read: per(c.prefill, t.prompt_read),
    prompt_cached: per(c.restore, t.prompt_cached),
    output: per(c.decode, t.output),
  };
  // The operator's own prices, used only when chosen and complete.
  const list = tariff.method === 'tokens' ? listPrices(tariff.token_prices) : null;
  const whole = { prompt_read: 0, prompt_cached: 0, output: 0 };
  for (const x of q) {
    whole.prompt_read += x.read;
    whole.prompt_cached += x.cached;
    whole.output += x.out;
  }
  const byTokens = list ? tokenCost(t, list) : null;
  const tooEarly = now < 32;
  const energyProjected = tooEarly ? null : all;
  const last = q[now - 1] ?? quarter(0, host);
  const boards = last.pf + last.rs + last.dec + last.idle;
  const quarters: PowerQuarter[] = q.map((x, index) => ({
    index,
    start_ms: dayStart + index * 900_000,
    projected: index >= now,
    prefill_w: x.pf,
    restore_w: x.rs,
    decode_w: x.dec,
    idle_w: x.idle,
    host_w: x.host,
    price_per_kwh: priceAt(tariff, index),
  }));
  const clients: [string, number, number][] = [
    ['agent-runner', 612, 0.581],
    ['docs-qa', 301, 0.27],
    ['webui', 371, 0.149],
  ];
  return {
    day_start_ms: dayStart,
    now_ms: nowMs,
    currency: tariff.currency,
    boards_w: boards,
    host_w: tariff.include_host ? host : null,
    host_source: 'estimate',
    energy_kwh: energy,
    method: list ? 'tokens' : 'energy',
    cost: byTokens ? byTokens.total : spent,
    cost_projected: list ? (tooEarly ? null : tokenCost(whole, list).total) : energyProjected,
    energy_cost: spent,
    energy_cost_projected: energyProjected,
    token_cost: byTokens,
    requests: 1284,
    energy_split_kwh: e,
    idle_cost: c.idle,
    prices_per_1m: prices,
    tokens: t,
    cache_saved: {
      cost: (t.prompt_cached * ((prices.prompt_read ?? 0) - (prices.prompt_cached ?? 0))) / 1e6,
      energy_kwh: t.prompt_read > 0 ? t.prompt_cached * (ePf / t.prompt_read) - eRs : 0,
    },
    quarters,
    cards: [1.03, 0.99, 1.01, 0.97].map((share, index) => ({
      index,
      now_w: (boards / CARDS) * share,
      cap_w: 220,
      today_kwh: ((energy - e.host) / CARDS) * share,
      temp_c: Math.round(48 + (boards / CARDS / 10) * share),
      counter_ok: true,
    })),
    clients: clients.map(([client, requests, share]) => {
      const energyCost = share * tokenCost(t, prices).total;
      return {
        client,
        requests,
        prompt_read: t.prompt_read * share,
        prompt_cached: t.prompt_cached * share,
        output: t.output * share,
        cost: byTokens ? share * byTokens.total : energyCost,
        energy_cost: energyCost,
      };
    }),
  };
}

export function powerHour(nowMs: number, boards: number, host: number | null): PowerHour {
  const r = rng(5);
  return {
    points: Array.from({ length: 360 }, (_, i) => ({
      t_ms: nowMs - (359 - i) * 10_000,
      boards_w: Math.round(boards * (1 + (r() - 0.5) * 0.14 + 0.05 * Math.sin(i / 22))),
      host_w: host,
    })),
  };
}

/** What past days were paid at: the log keeps each day's own price, whatever the tariff says now. */
const PAID = 0.15;
const DAYS_KEPT = 72;
const CLIENTS: [string, number][] = [
  ['agent-runner', 0.581],
  ['docs-qa', 0.27],
  ['webui', 0.149],
];

/** Days the machine was off, counted back from today, and one the console missed a part of */
const OFF = [16, 17, 45];
const PARTLY = 15;

function ago(date: string, today: string): number {
  return Math.round((Date.parse(today) - Date.parse(date)) / 86_400_000);
}

/** A past day, or null when the log has none. Busier on week days, and it grows over the weeks. */
export function powerDay(
  date: string,
  nowMs: number,
  tariff: Tariff,
  kept = DAYS_KEPT,
): PowerDayDetail | null {
  const today = dateOf(nowMs);
  const back = ago(date, today);
  if (back === 0) {
    const t = powerToday(nowMs, tariff);
    const { day_start_ms, currency, method, energy_split_kwh, idle_cost, tokens, quarters, clients } = t;
    return {
      date,
      energy_kwh: t.energy_kwh,
      cost: t.cost,
      energy_cost: t.energy_cost,
      token_cost: t.token_cost?.total ?? null,
      requests: t.requests,
      complete: true,
      ...{ day_start_ms, currency, method, energy_split_kwh, idle_cost, tokens, quarters, clients },
    };
  }
  if (back < 0 || back > kept || OFF.includes(back)) return null;
  const [y = 0, m = 1, d = 1] = date.split('-').map(Number);
  const start = new Date(y, m - 1, d);
  const weekend = [0, 6].includes(start.getDay());
  const random = rng(1000 + back);
  const level = (weekend ? 0.42 : 1.04) * (1 - back / 260) * (0.82 + random() * 0.4);
  const load = loadOf(2000 + back, level);
  const host = tariff.include_host ? tariff.host_estimate_w : 0;
  const from = back === PARTLY ? 44 : 0;
  const q = Array.from({ length: N }, (_, i) => quarter(i, host, load));
  const measured = q.slice(from);
  const sum = (fn: (x: (typeof q)[number]) => number) => measured.reduce((s, x) => s + fn(x), 0);
  const split = {
    prefill: sum((x) => kwh(x.pf)),
    restore: sum((x) => kwh(x.rs)),
    decode: sum((x) => kwh(x.dec)),
    idle: sum((x) => kwh(x.idle)),
    host: sum((x) => kwh(x.host)),
  };
  const energy = split.prefill + split.restore + split.decode + split.idle + split.host;
  const tokens = {
    prompt_read: sum((x) => x.read),
    prompt_cached: sum((x) => x.cached),
    output: sum((x) => x.out),
  };
  const list = tariff.method === 'tokens' ? listPrices(tariff.token_prices) : null;
  const tokenTotal = list ? tokenCost(tokens, list).total : null;
  const cost = tokenTotal ?? energy * PAID;
  const requests = Math.round(1900 * level * (measured.length / N));
  const serving = energy - split.idle - split.host;
  return {
    date,
    day_start_ms: start.getTime(),
    currency: tariff.currency,
    method: list ? 'tokens' : 'energy',
    energy_kwh: energy,
    cost,
    energy_cost: energy * PAID,
    token_cost: tokenTotal,
    requests,
    complete: from === 0,
    energy_split_kwh: split,
    idle_cost: split.idle * PAID,
    tokens,
    quarters: q.map((x, index) => ({
      index,
      start_ms: start.getTime() + index * 900_000,
      projected: false,
      prefill_w: index < from ? 0 : x.pf,
      restore_w: index < from ? 0 : x.rs,
      decode_w: index < from ? 0 : x.dec,
      idle_w: index < from ? 0 : x.idle,
      host_w: index < from ? 0 : x.host,
      price_per_kwh: PAID,
    })),
    clients: CLIENTS.map(([client, share]) => ({
      client,
      requests: Math.round(requests * share),
      prompt_read: tokens.prompt_read * share,
      prompt_cached: tokens.prompt_cached * share,
      output: tokens.output * share,
      cost: (tokenTotal ?? serving * PAID) * share,
      energy_cost: serving * PAID * share,
    })),
  };
}

export function powerDays(
  from: string,
  to: string,
  nowMs: number,
  tariff: Tariff,
  kept = DAYS_KEPT,
): PowerDays {
  const today = dateOf(nowMs);
  const days: PowerDay[] = [];
  for (let date = from; date <= to && date <= today; date = addDays(date, 1)) {
    const d = powerDay(date, nowMs, tariff, kept);
    if (!d) continue;
    const { energy_kwh, cost, energy_cost, token_cost, requests, complete } = d;
    days.push({ date, energy_kwh, cost, energy_cost, token_cost, requests, complete });
  }
  const list = tariff.method === 'tokens' ? listPrices(tariff.token_prices) : null;
  return {
    today,
    first_date: addDays(today, -kept),
    currency: tariff.currency,
    method: list ? 'tokens' : 'energy',
    days,
  };
}
