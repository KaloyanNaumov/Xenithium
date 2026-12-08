/**
 * The request trace's arithmetic: what the screen derives from its events and step details, and nothing it
 * invents. Every function here is pure, so it is unit tested (trace.test.ts).
 */
import type {
  Device,
  KernelKind,
  ModelShape,
  TraceKernel,
  TraceLayer,
  TraceRequest,
  TraceStep,
  TraceStepDetail,
  TraceTokens,
} from '../api/types.ts';

/* ---------- the seven stops ---------- */

export const STOPS = [
  { id: 'read', short: 'Read the words', title: 'Read your words', tech: 'tokenizer · prefix cache', dur: 5 },
  {
    id: 'num',
    short: 'Turn into numbers',
    title: 'Turn each piece into numbers',
    tech: 'embedding lookup',
    dur: 5,
  },
  { id: 'think', short: 'Think it through', title: 'Think it through, layer by layer', tech: '', dur: 14 },
  {
    id: 'score',
    short: 'Score every word',
    title: 'Score every possible next word',
    tech: 'final norm · LM head',
    dur: 5,
  },
  {
    id: 'pick',
    short: 'Pick the next word',
    title: 'Pick the next word',
    tech: 'temperature · top-p · sampling',
    dur: 6,
  },
  {
    id: 'check',
    short: 'Check the guesses',
    title: "Check the helper's guesses",
    tech: 'speculative decoding · MTP drafter',
    dur: 6,
  },
  {
    id: 'add',
    short: 'Add to the reply',
    title: 'Add the words to the reply',
    tech: 'detokenize · stream to the client',
    dur: 4,
  },
] as const;

export type StopId = (typeof STOPS)[number]['id'];
export type Move = 'look' | 'notes' | 'ask' | 'share';

/** Seconds a whole step takes to play at calm speed */
export const PLAY_S = STOPS.reduce((a, s) => a + s.dur, 0);

/** Which move of a layer the "think" stop shows at progress p. */
export const moveAt = (p: number): Move =>
  p < 0.3 ? 'look' : p < 0.55 ? 'notes' : p < 0.85 ? 'ask' : 'share';

/** The layer the "think" stop has climbed to at progress p, 1-based. */
export const layerAt = (p: number, layers: number): number =>
  Math.max(1, Math.min(layers, 1 + Math.floor(p * layers)));

/** The closest layer of a kind at or below `layer`, else above it; 1-based, null when the model has none. */
export function nearestLayer(shape: ModelShape, layer: number, kind: TraceLayer['kind']): number | null {
  for (let l = layer; l >= 1; l--) if (shape.layers[l - 1]?.kind === kind) return l;
  for (let l = layer + 1; l <= shape.layers.length; l++) if (shape.layers[l - 1]?.kind === kind) return l;
  return null;
}

/* ---------- text ---------- */

/** A token as prose: line breaks as ⏎, a leading space dropped. */
export const prose = (t: string): string => t.replace(/\n/g, '⏎').replace(/^ /, '');
/** A token as a chip: line breaks as ⏎, a leading space as ·, so a word and its spaced form differ. */
export const chip = (t: string): string => t.replace(/\n/g, '⏎').replace(/^ /, '·') || '␠';

/** The step's title in the guided view. */
export function stepTitle(step: TraceStep): string {
  if (step.phase !== 'decode')
    return `Step ${step.step} of the reply: reading your prompt and choosing the first word`;
  const n = step.out.length;
  return `Step ${step.step} of the reply: ${n > 1 ? `the next ${n} words` : 'the next word'}`;
}

export interface ReplyWord {
  text: string;
  /** Guessed by the drafter and confirmed by the model */
  guessed: boolean;
  /** Written by the step being looked at */
  fresh: boolean;
}

/** The reply after `count` steps; the words of step `count` are fresh. */
export function replyWords(steps: TraceStep[], count: number): ReplyWord[] {
  const out: ReplyWord[] = [];
  steps.slice(0, count).forEach((s, i) => {
    for (const o of s.out) out.push({ text: o.text, guessed: o.source === 'draft', fresh: i === count - 1 });
  });
  return out;
}

/** Text at every position the step can see, cached positions as null. */
export function contextAt(tokens: TraceTokens, steps: TraceStep[], index: number): (string | null)[] {
  const out: (string | null)[] = Array.from({ length: tokens.cached_tokens }, () => null);
  for (const t of tokens.prompt) out.push(t.text);
  for (const s of steps.slice(0, index)) for (const o of s.out) out.push(o.text);
  return out;
}

/* ---------- what the layers did ---------- */

/** One row's attention in one layer, summed over heads and divided by their number: weight per position. */
export function attentionOf(layer: TraceLayer, row: number, positions: number): number[] | null {
  const a = layer.attention;
  if (!a || a.heads.length === 0) return null;
  const w = Array.from({ length: positions }, () => 0);
  for (const h of a.heads)
    for (const [pos, weight] of h.rows[row]?.keys ?? []) if (pos >= 0 && pos < positions) w[pos]! += weight;
  return w.map((v) => v / a.heads.length);
}

/** One head's attention for one row, weight per position. */
export function headAttention(
  layer: TraceLayer,
  head: number,
  row: number,
  positions: number,
): number[] | null {
  const h = layer.attention?.heads.find((x) => x.head === head);
  if (!h) return null;
  const w = Array.from({ length: positions }, () => 0);
  for (const [pos, weight] of h.rows[row]?.keys ?? []) if (pos >= 0 && pos < positions) w[pos] = weight;
  return w;
}

export interface Chance {
  id: number;
  text: string;
  logit: number;
  /** After temperature, before the cut */
  p0: number;
  /** After the cut: 0 when cut */
  p: number;
  kept: boolean;
  picked: boolean;
}

/**
 * The step's stored top scores as chances, at any temperature and cut. This is a "what if": it never
 * re-runs the model and never changes the pick, which is the engine's.
 */
export function chances(
  top: [number, string, number][],
  pick: number | null,
  temperature: number,
  mode: 'p' | 'k',
  value: number,
): Chance[] {
  if (top.length === 0) return [];
  const t = Math.max(0.05, temperature);
  const mx = top[0]![2];
  const e = top.map(([, , z]) => Math.exp((z - mx) / t));
  const sum = e.reduce((a, b) => a + b, 0);
  let acc = 0;
  const kept = e.map((v, i) => {
    const keep = mode === 'k' ? i < Math.max(1, Math.round(value)) : acc < value || i === 0;
    acc += v / sum;
    return keep;
  });
  const keptSum = e.reduce((a, v, i) => a + (kept[i] ? v : 0), 0);
  return top.map(([id, text, logit], i) => ({
    id,
    text,
    logit,
    p0: e[i]! / sum,
    p: kept[i] ? e[i]! / keptSum : 0,
    kept: kept[i]!,
    picked: i === pick,
  }));
}

/* ---------- the cards ---------- */

export type KernelRole = 'weights' | 'kv' | 'other';

/** Colour role of a kernel: what it reads. */
export function roleOf(kind: KernelKind | null): KernelRole {
  return kind === 'weights' ? 'weights' : kind === 'kv' ? 'kv' : 'other';
}

/** A card's kernel by name, in a layer or outside the layers. */
export function kernelFor(
  detail: TraceStepDetail | null,
  card: number,
  name: string,
  layer: number | null,
): TraceKernel | null {
  const list = detail?.kernels.find((k) => k.card === card)?.kernels ?? [];
  return list.find((k) => k.name === name && (layer === null || k.layer === layer)) ?? null;
}

/** What a moment of the step runs on the cards, found by the kernel's kind and name rather than one name. */
export interface Part {
  /** Kernel kind, and a pattern its name matches */
  kind: KernelKind;
  name: RegExp;
  /** The kernel runs in a layer of this kind, or outside the layers */
  layer: TraceLayer['kind'] | 'any' | null;
}

export const PARTS = {
  embed: { kind: 'other', name: /embed/, layer: null },
  look: { kind: 'kv', name: /attention/, layer: 'attention' },
  notes: { kind: 'other', name: /gdn|state|scan/, layer: 'gdn' },
  ask: { kind: 'weights', name: /expert|ffn/, layer: 'any' },
  share: { kind: 'exchange', name: /./, layer: 'any' },
  score: { kind: 'weights', name: /lm_head|logits/, layer: null },
  pick: { kind: 'other', name: /sampl/, layer: null },
  check: { kind: 'weights', name: /draft|mtp/, layer: null },
} as const satisfies Record<string, Part>;
export type PartId = keyof typeof PARTS;

/** The longest kernel of a part on one card, in one layer or outside the layers. */
export function partKernel(
  detail: TraceStepDetail | null,
  card: number,
  part: PartId,
  layer: number | null,
): TraceKernel | null {
  const p: Part = PARTS[part];
  const list = detail?.kernels.find((k) => k.card === card)?.kernels ?? [];
  let best: TraceKernel | null = null;
  for (const k of list) {
    if (k.kind !== p.kind || !p.name.test(k.name)) continue;
    if (p.layer === null ? k.layer !== null : k.layer !== layer) continue;
    if (!best || k.end_us - k.start_us > best.end_us - best.start_us) best = k;
  }
  return best;
}

/** The full picture's parts that run kernels, and how to find them: kind, name, and which match in a layer. */
const STAGE_KERNELS: Record<string, { kind: KernelKind[]; name: RegExp; inLayer: boolean; nth?: number }> = {
  emb: { kind: ['other'], name: /embed/, inLayer: false },
  n1: { kind: ['other'], name: /norm/, inLayer: true, nth: 0 },
  qkv: { kind: ['weights'], name: /qkv|gdn_in|in_proj/, inLayer: true },
  kvw: { kind: ['kv', 'other'], name: /kv_write|state_update/, inLayer: true },
  att: { kind: ['kv', 'other'], name: /attention|conv_scan|gdn_scan/, inLayer: true },
  o: { kind: ['weights'], name: /o_gemv|out_proj|gdn_out/, inLayer: true },
  x1: { kind: ['exchange'], name: /./, inLayer: true, nth: 0 },
  n2: { kind: ['other'], name: /norm/, inLayer: true, nth: 1 },
  rt: { kind: ['other', 'weights'], name: /router|up_gate|ffn_up/, inLayer: true },
  ff: { kind: ['weights'], name: /expert|ffn_down|ffn_gemv/, inLayer: true },
  x2: { kind: ['exchange'], name: /./, inLayer: true, nth: 1 },
  lm: { kind: ['weights'], name: /lm_head|logits/, inLayer: false },
  pr: { kind: ['other'], name: /sampl/, inLayer: false },
  ver: { kind: ['weights', 'other'], name: /draft|mtp/, inLayer: false },
};

/** The kernel a part of the full picture runs on one card, or null when it runs none there. */
export function stageKernel(
  detail: TraceStepDetail | null,
  card: number,
  stage: string,
  layer: number,
): TraceKernel | null {
  const spec = STAGE_KERNELS[stage];
  if (!spec) return null;
  const list = (detail?.kernels.find((k) => k.card === card)?.kernels ?? []).filter(
    (k) =>
      spec.kind.includes(k.kind) &&
      spec.name.test(k.name) &&
      (spec.inLayer ? k.layer === layer : k.layer === null),
  );
  if (spec.nth !== undefined) return list[spec.nth] ?? null;
  return list.reduce<TraceKernel | null>(
    (a, k) => (!a || k.end_us - k.start_us > a.end_us - a.start_us ? k : a),
    null,
  );
}

export interface KernelTime {
  us: number;
  /** Time against its floor, for kernels bound by memory */
  ratio: number | null;
  mib: number;
}

export function kernelTime(k: TraceKernel): KernelTime {
  const us = k.end_us - k.start_us;
  return {
    us,
    ratio: k.floor_us && k.floor_us > 0 ? us / k.floor_us : null,
    mib: k.bytes_read / 1048576,
  };
}

/** Tiles per row of a card's core grid: one row up to 10 cores, then rows of 8, then rows of 16. */
export function gridColumns(cores: number): number {
  if (cores <= 10) return Math.max(1, cores);
  if (cores <= 16) return 8;
  return 16;
}

/** Tiles per row in the full picture's lane, where tiles are big enough to show engines: rows of 8 or 10. */
export function laneColumns(cores: number): number {
  if (cores <= 10) return Math.max(1, cores);
  return cores % 10 === 0 && cores <= 40 ? 10 : 8;
}

/**
 * Work-groups each core runs, ~ modelled from the launch shape: the hardware does not report work per
 * core, so they are dealt out evenly, the first cores taking the remainder.
 */
export function groupsPerCore(workGroups: number, cores: number): number[] {
  const base = Math.floor(workGroups / cores);
  const extra = workGroups % cores;
  return Array.from({ length: cores }, (_, i) => base + (i < extra ? 1 : 0));
}

/** Matrix engines per core: from the device, or none drawn when the generation is unknown. */
export const xmxOf = (d: Device): number => d.xmx_per_core ?? 0;

/** "4 × Arc Pro B70", from the cards' own names. */
export function shortName(name: string): string {
  return name
    .replace(/Intel\(R\)\s*/i, '')
    .replace(/\(TM\)/gi, '')
    .replace(/\s*Graphics$/i, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/* ---------- the step's ruler ---------- */

export interface RulerPart {
  /** A layer number, or the name of a part outside the layers */
  part: number | 'embed' | 'scores' | 'sample' | 'drafter';
  start_us: number;
  end_us: number;
  /** µs reading weights, KV, and the rest */
  weights: number;
  kv: number;
  other: number;
}

/** Card 1's timeline in parts: before the layers, each layer, then scores, sampling and the drafter. */
export function rulerParts(detail: TraceStepDetail | null): RulerPart[] {
  const list = (detail?.kernels.find((k) => k.card === 0)?.kernels ?? []).filter((k) => k.kind !== 'capture');
  const parts = new Map<string, RulerPart>();
  for (const k of list) {
    const part: RulerPart['part'] =
      k.layer !== null
        ? k.layer
        : k.name.startsWith('embed')
          ? 'embed'
          : k.name.startsWith('lm_head')
            ? 'scores'
            : k.name.startsWith('sample')
              ? 'sample'
              : 'drafter';
    const key = String(part);
    const p = parts.get(key) ?? { part, start_us: k.start_us, end_us: k.end_us, weights: 0, kv: 0, other: 0 };
    p.start_us = Math.min(p.start_us, k.start_us);
    p.end_us = Math.max(p.end_us, k.end_us);
    p[roleOf(k.kind)] += k.end_us - k.start_us;
    parts.set(key, p);
  }
  return [...parts.values()].sort((a, b) => a.start_us - b.start_us);
}

/* ---------- exports ---------- */

export interface TraceFile {
  format: 'xenithium.trace/1';
  exported_at_ms: number;
  request: TraceRequest;
  tokens: TraceTokens;
  steps: TraceStep[];
  details: TraceStepDetail[];
  devices: Device[];
}

/**
 * Kernels as Chrome trace events, which Perfetto opens: one process per card, one track per kernel kind,
 * steps laid end to end. Capture kernels are kept and named as such.
 */
export function perfetto(steps: TraceStep[], details: TraceStepDetail[], devices: Device[]): object {
  const events: object[] = [];
  const name = (i: number) =>
    devices[i] ? `Card ${i + 1} · ${shortName(devices[i].name)}` : `Card ${i + 1}`;
  const cards = new Set<number>();
  for (const d of details) {
    const s = steps.find((x) => x.step === d.step);
    if (!s) continue;
    const base = s.t_ms * 1000;
    for (const c of d.kernels) {
      cards.add(c.card);
      for (const k of c.kernels)
        events.push({
          name: k.name,
          cat: k.kind,
          ph: 'X',
          pid: c.card + 1,
          tid: k.kind === 'capture' ? 2 : k.kind === 'exchange' ? 3 : 1,
          ts: base + k.start_us,
          dur: k.end_us - k.start_us,
          args: {
            step: d.step,
            layer: k.layer,
            work_groups: k.work_groups,
            bytes_read: k.bytes_read,
            floor_us: k.floor_us,
          },
        });
    }
  }
  for (const c of cards) {
    events.push({ name: 'process_name', ph: 'M', pid: c + 1, args: { name: name(c) } });
    events.push({ name: 'thread_name', ph: 'M', pid: c + 1, tid: 1, args: { name: 'kernels' } });
    events.push({ name: 'thread_name', ph: 'M', pid: c + 1, tid: 2, args: { name: 'trace capture' } });
    events.push({ name: 'thread_name', ph: 'M', pid: c + 1, tid: 3, args: { name: 'PCIe exchange' } });
  }
  return { traceEvents: events, displayTimeUnit: 'ms' };
}
