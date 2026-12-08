/** Settings and the memory plan: what the catalogue, the saved file and the plan say, put into words. */
import type {
  Catalogue,
  Plan,
  PlanExperts,
  PlanPartId,
  PlanProblem,
  SavedSettings,
  SettingDef,
  SettingValues,
} from '../api/types.ts';
import * as f from '../format/format.ts';
import { token } from '../../design/tokens.gen.ts';

export interface Change {
  key: string;
  name: string;
  from: string;
  to: string;
}

export function find(catalogue: Catalogue, key: string): SettingDef | undefined {
  return catalogue.settings.find((s) => s.key === key);
}

/** The file's value, or the default when the file does not set it. */
export function valueOf(def: SettingDef, values: SettingValues): string {
  return values[def.key] ?? def.default;
}

/** Same value for the engine, however it is written: "786,432" and "786432", "True" and "on". */
export function normalise(def: SettingDef, raw: unknown): string {
  if (typeof raw === 'boolean') return raw ? 'on' : 'off';
  const text = String(raw).trim();
  if (def.type === 'int' || def.type === 'float') {
    const n = text.replace(/[,_\s]/g, '');
    return n !== '' && Number.isFinite(Number(n)) ? String(Number(n)) : text;
  }
  if (def.type === 'bool') {
    if (/^(1|true|yes|on)$/i.test(text)) return 'on';
    if (/^(0|false|no|off)$/i.test(text)) return 'off';
  }
  return text;
}

export function equal(def: SettingDef, a: string, b: string): boolean {
  return normalise(def, a) === normalise(def, b);
}

/** Why a value cannot be used, in the interface's voice, or null. */
export function invalid(def: SettingDef, raw: string): string | null {
  const v = normalise(def, raw);
  if (v === normalise(def, def.default)) return null;
  const listed = def.values.some((x) => normalise(def, x) === v);
  if (!listed && !def.custom)
    return `${display(def, v)} is not a value of this setting. It takes ${list(def)}.`;
  if (def.type === 'int' || def.type === 'float') {
    const n = Number(v);
    if (v === '' || !Number.isFinite(n)) {
      if (listed) return null; // a word the setting knows, like "off"
      const words = def.values.filter((x) => !Number.isFinite(Number(x)));
      const or = words.length > 0 ? `, or ${words.join(' or ')}` : '';
      return `"${raw}" is not a number. Enter ${def.type === 'int' ? 'a whole number' : 'a number'}${or}.`;
    }
    if (def.type === 'int' && !Number.isInteger(n)) return `${f.fixed(n, 2)} is not a whole number.`;
    if (def.min !== null && n < def.min) return `${f.int(n)} is below the smallest value, ${f.int(def.min)}.`;
    if (def.max !== null && n > def.max)
      return def.unit === 'tokens'
        ? `${f.int(n)} is more than this model supports (${f.int(def.max)}).`
        : `${f.int(n)} is above the largest value, ${f.int(def.max)}.`;
  }
  if (v === '') return 'Enter a value.';
  return null;
}

/** Listed values this model cannot take: shown, so it is clear they exist, but not selectable. */
export function outOfReach(def: SettingDef): string[] {
  return def.values.filter((v) => invalid(def, v) !== null);
}

function list(def: SettingDef): string {
  return def.values.map((v) => display(def, v)).join(', ');
}

/** A value as the list shows it: grouped digits, unit, or the catalogue's own words. */
export function display(def: SettingDef, value: string): string {
  const label = def.labels[value];
  if (label) return label;
  if ((def.type === 'int' || def.type === 'float') && value !== '' && Number.isFinite(Number(value))) {
    const n = Number(value);
    const text = Number.isInteger(n) ? f.int(n) : value;
    if (def.format) return def.format.replace('{}', text);
    return def.unit && def.unit !== 'tokens' ? `${text} ${def.unit}` : text;
  }
  return value;
}

export function changesOutput(def: SettingDef, value: string): boolean {
  return def.inexact_values.includes(normalise(def, value));
}

/** Settings whose current value changes output. */
export function inexact(catalogue: Catalogue, values: SettingValues): SettingDef[] {
  return catalogue.settings.filter((s) => s.relevant && changesOutput(s, valueOf(s, values)));
}

/** What differs between two sets of values, in catalogue order. */
export function changes(catalogue: Catalogue, from: SettingValues, to: SettingValues): Change[] {
  return catalogue.settings
    .filter((s) => !equal(s, valueOf(s, from), valueOf(s, to)))
    .map((s) => ({ key: s.key, name: s.name, from: valueOf(s, from), to: valueOf(s, to) }));
}

export function changeText(catalogue: Catalogue, c: Change): string {
  const def = find(catalogue, c.key);
  return def ? `${c.name} ${display(def, c.from)} → ${display(def, c.to)}` : `${c.key} ${c.from} → ${c.to}`;
}

/** "Balanced", "Balanced + 1 change", "Run 151, 2 of 3 changes" */
export function presetLabel(saved: SavedSettings, edits: number): string {
  if (!saved.preset) return edits > 0 ? f.plural(edits, 'unsaved change') : 'No preset';
  const { name, applied } = saved.preset;
  const base =
    applied && applied.ticked < applied.total
      ? `${name}, ${applied.ticked} of ${applied.total} changes`
      : name;
  return edits > 0 ? `${base} + ${f.plural(edits, 'change')}` : base;
}

/* ---------- the settings, by category ---------- */

/** One catalogue group, as the category cards show it. */
export interface SettingGroup {
  name: string;
  /** Its settings this model reads, in catalogue order */
  read: SettingDef[];
  /** Its settings this model does not read: a launch passes them at their defaults */
  unread: SettingDef[];
}

/** One row of a category card. */
export interface SettingRow {
  def: SettingDef;
  /** The value as the row shows it */
  shown: string;
  changed: boolean;
  problem: 'error' | 'warning' | null;
}

/** A setting matches a search when every word is in its name, key, help or what it gives. */
export function matches(def: SettingDef, query: string): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const text = `${def.name} ${def.key} ${def.help} ${def.gives}`.toLowerCase();
  return words.every((w) => text.includes(w));
}

/** The catalogue's groups with their settings that match the search; a group without a match is left out. */
export function settingGroups(catalogue: Catalogue, query: string): SettingGroup[] {
  return catalogue.groups
    .map((name) => {
      const hits = catalogue.settings.filter((d) => d.group === name && matches(d, query));
      return { name, read: hits.filter((d) => d.relevant), unread: hits.filter((d) => !d.relevant) };
    })
    .filter((g) => g.read.length + g.unread.length > 0);
}

/** How many of these settings the draft changes from the saved file. */
export function changedCount(defs: SettingDef[], values: SettingValues, saved: SettingValues): number {
  return defs.filter((d) => !equal(d, valueOf(d, values), valueOf(d, saved))).length;
}

/** "Trained page selection (18), Adapters (1)": groups this model reads nothing of, with how many settings each holds. */
export function unreadGroupsText(groups: SettingGroup[]): string {
  return groups.map((g) => `${g.name} (${f.int(g.unread.length)})`).join(', ');
}

/* ---------- problems ---------- */

export interface Problem extends PlanProblem {
  source: 'value' | 'plan';
}

/** Invalid values first, then what the plan refuses or would cut. */
export function problems(catalogue: Catalogue, values: SettingValues, plan: Plan | null): Problem[] {
  const out: Problem[] = [];
  for (const s of catalogue.settings) {
    if (!s.relevant) continue;
    const why = invalid(s, valueOf(s, values));
    if (why) out.push({ level: 'error', setting: s.key, text: why, fixes: [], source: 'value' });
  }
  for (const p of plan?.problems ?? []) out.push({ ...p, source: 'plan' });
  return out.sort((a, b) => Number(a.level === 'warning') - Number(b.level === 'warning'));
}

/* ---------- plan ---------- */

/** Part colours follow the data roles: weights, decode, KV, other. */
export const PART_COLOUR: Record<PlanPartId, string> = {
  weights: token['data-weights-prompts'],
  drafter: token['data-decode-model'],
  buffers: token['data-other'],
  kv_pool: token['data-kv-cache'],
  prefix_staging: token['data-tint-kv-parked'],
  lent: token['data-kv-cache-soft'],
  reserve: token['data-tint-reserve'],
  other: token['data-other-soft'],
};

const PART_ORDER: PlanPartId[] = [
  'weights',
  'drafter',
  'buffers',
  'other',
  'kv_pool',
  'prefix_staging',
  'lent',
];

export interface PlanSegment {
  id: string;
  label: string;
  value: number;
  colour: string;
  outlined?: boolean;
}

/** One card's VRAM left to right, with the free part and the reserve last. */
export function planSegments(card: Plan['cards'][number]): PlanSegment[] {
  const segs: PlanSegment[] = PART_ORDER.flatMap((id) =>
    card.parts
      .filter((p) => p.id === id && p.gib > 0)
      .map((p) => ({ id: p.id, label: p.label, value: p.gib, colour: PART_COLOUR[p.id] })),
  );
  if (card.free_gib > 0)
    segs.push({
      id: 'free',
      label: 'Free',
      value: card.free_gib,
      colour: token['line-soft'],
      outlined: true,
    });
  for (const p of card.parts.filter((x) => x.id === 'reserve' && x.gib > 0))
    segs.push({ id: p.id, label: p.label, value: p.gib, colour: PART_COLOUR.reserve });
  return segs;
}

/** The card with the least room: what the plan's words are about. */
export function tightest(plan: Plan): Plan['cards'][number] | undefined {
  return plan.cards.reduce<Plan['cards'][number] | undefined>(
    (best, c) => (best === undefined || c.free_gib < best.free_gib ? c : best),
    undefined,
  );
}

/** True when every card is split the same way, so one bar stands for all. */
export function cardsAlike(plan: Plan): boolean {
  const key = (c: Plan['cards'][number]) =>
    c.usable_gib + '|' + c.parts.map((p) => `${p.id}:${p.gib.toFixed(2)}`).join(',');
  return new Set(plan.cards.map(key)).size <= 1;
}

/** The server refused the values before it planned (a value it does not take, a checkpoint it cannot read): a plan that
 * does not load and has no cards to draw. Its one problem says why. */
export function refusedBeforePlanning(plan: Plan): boolean {
  return !plan.loads && plan.cards.length === 0;
}

export function planSummary(plan: Plan): { level: 'ok' | 'warning' | 'error'; text: string } {
  const err = plan.problems.find((p) => p.level === 'error');
  if (!plan.loads || err) return { level: 'error', text: err?.text ?? 'Will not load.' };
  const text = `${f.int(plan.kv.pool_tokens)} tokens of KV, ${f.ratio(plan.kv.contexts, 1)} max context`;
  const warnings = plan.problems.length;
  return warnings > 0
    ? { level: 'warning', text: `Loads with ${f.plural(warnings, 'warning')} · ${text}` }
    : { level: 'ok', text: `Loads · ${text}` };
}

/* ---------- the plan at a glance (the bar at the bottom) ---------- */

/** One figure of the bar: what the plan gives, and how far it moved from the saved settings' plan. */
export interface GlanceFact {
  id: string;
  label: string;
  value: string;
  /** "+60%", "−1,024": null when unchanged or nothing to compare with */
  delta: string | null;
}

/** A whole-number change with its sign, or null for none: +2,048, −512. */
function signedInt(n: number): string | null {
  if (Math.round(n) === 0) return null;
  return n > 0 ? `+${f.int(n)}` : f.int(n);
}

function shareDelta(from: number, to: number): string | null {
  const d = f.relative(from, to);
  return d === null || Math.abs(d) < 0.005 ? null : f.change(d);
}

/** The figures a user checks after each edit, without scrolling up to the plan: the KV pool, how many full contexts
 * it holds, the experts in VRAM (MoE), the free VRAM on the tightest card and the pinned host RAM. */
export function glanceFacts(plan: Plan, saved: Plan | null): GlanceFact[] {
  const base = saved && saved.loads ? saved : null;
  const card = tightest(plan);
  const was = base ? tightest(base) : undefined;
  const out: GlanceFact[] = [
    {
      id: 'pool',
      label: 'KV pool',
      value: `${f.int(plan.kv.pool_tokens)} tokens`,
      delta: base ? shareDelta(base.kv.pool_tokens, plan.kv.pool_tokens) : null,
    },
    {
      id: 'contexts',
      label: 'Full contexts at once',
      value: f.fixed(plan.kv.contexts, 1),
      delta:
        base && Math.abs(plan.kv.contexts - base.kv.contexts) >= 0.05
          ? `${plan.kv.contexts > base.kv.contexts ? '+' : '−'}${f.fixed(Math.abs(plan.kv.contexts - base.kv.contexts), 1)}`
          : null,
    },
  ];
  const e = plan.experts;
  if (e)
    out.push({
      id: 'experts',
      label: 'Experts in VRAM',
      value: e.hot >= e.total ? `all ${f.int(e.total)}` : `${f.int(e.hot)} of ${f.int(e.total)}`,
      delta: base?.experts ? signedInt(e.hot - base.experts.hot) : null,
    });
  out.push({
    id: 'free',
    label: plan.cards.length > 1 ? 'Free VRAM, tightest card' : 'Free VRAM',
    value: f.gib(card?.free_gib),
    delta:
      card && was && Math.abs(card.free_gib - was.free_gib) >= 0.05
        ? `${card.free_gib > was.free_gib ? '+' : '−'}${f.gib(Math.abs(card.free_gib - was.free_gib))}`
        : null,
  });
  out.push({
    id: 'host',
    label: 'Host RAM pinned',
    value: `${f.gib(plan.host.pinned_gib)} of ${f.gib(plan.host.free_gib, 0)} free`,
    delta:
      base && Math.abs(plan.host.pinned_gib - base.host.pinned_gib) >= 0.05
        ? `${plan.host.pinned_gib > base.host.pinned_gib ? '+' : '−'}${f.gib(Math.abs(plan.host.pinned_gib - base.host.pinned_gib))}`
        : null,
  });
  return out;
}

/* ---------- the experts of a MoE model ---------- */

/** The step the expert calculator moves by: about four experts per layer on a 40-layer model. */
export const EXPERT_STEP = 1000;
/** The setting that pins the hot-expert count (empty or 0 asks for auto). */
export const HOT_EXPERTS_KEY = 'XEN_HOT';
/** The setting whose `on` lends the KV pool's free pages to cold experts. */
export const KV_LEND_KEY = 'XEN_KV_LEND';
const MIB_PER_GIB = 1024;

/** Hot (VRAM) and cold (host RAM) experts as one bar, in experts: the hot part in the VRAM bar's hot-expert colour,
 * the cold part outlined, as RAM outside the cards. */
export function expertSegments(e: PlanExperts): PlanSegment[] {
  return [
    { id: 'hot', label: 'In VRAM', value: e.hot, colour: PART_COLOUR.other },
    { id: 'cold', label: 'In host RAM', value: e.total - e.hot, colour: token['line-soft'], outlined: true },
  ];
}

/** The most experts that can still move from VRAM to host RAM: every hot one, as far as the host RAM pins them. */
export function expertsMovable(e: PlanExperts): number {
  const room = e.cold_most === null ? e.total : e.cold_most;
  return Math.max(0, Math.min(e.hot, room - (e.total - e.hot)));
}

/** What moving `n` experts from VRAM to host RAM (n < 0: back) does, at this plan's KV bytes per token. */
export interface ExpertMove {
  /** The XEN_HOT value that asks for it */
  hot: number;
  vramGib: number;
  hostGib: number;
  /** KV tokens the freed VRAM would hold, or null when the pool's size per token is unknown */
  kvTokens: number | null;
}

export function expertMove(plan: Plan, n: number): ExpertMove {
  const e = plan.experts;
  if (!e) return { hot: 0, vramGib: 0, hostGib: 0, kvTokens: null };
  const vramGib = (n * e.card_mib_each) / MIB_PER_GIB;
  const perGib = plan.kv.per_card_gib > 0 ? plan.kv.pool_tokens / plan.kv.per_card_gib : null;
  return {
    hot: e.hot - n,
    vramGib,
    hostGib: (n * e.host_mib_each) / MIB_PER_GIB,
    kvTokens: perGib === null ? null : Math.floor(vramGib * perGib),
  };
}

export interface ExpertLine {
  label: string;
  text: string;
}

/** The experts in words: how many there are, where they sit, what one costs on each side, and the room left on each
 * side. `lending`: KV lending is on (its free pages hold cold experts until the pool needs them). */
export function expertLines(plan: Plan, lending: boolean): ExpertLine[] {
  const e = plan.experts;
  if (!e) return [];
  const cold = e.total - e.hot;
  const perLayer =
    e.moe_layers > 0 ? ` (${f.int(e.moe_layers)} layers × ${f.int(e.total / e.moe_layers)})` : '';
  const lines: ExpertLine[] = [
    {
      label: 'Routed experts',
      text: `${f.int(e.total)}${perLayer}; each takes ${f.fixed(e.card_mib_each, 2)} MiB of VRAM on every card when hot, ${f.fixed(e.host_mib_each, 2)} MiB of host RAM when cold.`,
    },
    {
      label: 'In VRAM (hot)',
      text: `${f.int(e.hot)}, ${f.gib(e.hot_gib)} per card. ${
        e.hot_asked === null
          ? 'Auto: as many as the VRAM left after the KV pool holds.'
          : `Hot experts in VRAM is set to ${f.int(e.hot_asked)}; up to ${f.int(e.hot_most)} would fit.`
      }`,
    },
    {
      label: 'In host RAM (cold)',
      text:
        cold === 0
          ? 'None: every expert stays in VRAM.'
          : `${f.int(cold)}, ${f.gib(e.cold_gib)} pinned. A step that needs one reads it over PCIe, which is slower.`,
    },
  ];
  if (lending && cold > 0 && e.pool_holds > 0)
    lines.push({
      label: 'KV lending',
      text: `On: until conversations fill the KV pool, its free pages hold up to ${f.int(e.pool_holds)} of the ${f.int(cold)} cold experts in VRAM.`,
    });
  const movable = expertsMovable(e);
  lines.push({
    label: 'Room to move',
    text:
      e.cold_most === null
        ? `Up to ${f.int(movable)} more can go to host RAM; its free size is unknown here.`
        : `Host RAM can pin ${f.int(Math.min(e.cold_most, e.total))} cold experts, so up to ${f.int(movable)} more can leave VRAM.`,
  });
  if (e.card_mib_each > 0) {
    const m = expertMove(plan, EXPERT_STEP);
    lines.push({
      label: `${f.int(EXPERT_STEP)} to host RAM`,
      text: `Frees ${f.gib(m.vramGib, 2)} of VRAM on every card${
        m.kvTokens === null ? '' : ` (room for about ${f.int(m.kvTokens)} KV tokens)`
      } and pins ${f.gib(m.hostGib, 2)} more host RAM.`,
    });
  }
  return lines;
}

/* ---------- price card and value table ---------- */

export interface PriceRows {
  gives: string;
  takes: string;
  output: string;
  memory: string;
}

/** A missing row says "nothing"; it never disappears. */
function orNothing(text: string): string {
  return text.trim() === '' ? 'Nothing.' : text;
}

function sentence(text: string): string {
  const t = text.trim();
  return t === '' || /[.!?]$/.test(t) ? t : `${t}.`;
}

/** The four rows for one value, with what the plan says about it when it has run. */
export function priceRows(def: SettingDef, value: string, plan: Plan | null, saved: Plan | null): PriceRows {
  const rows: PriceRows = {
    gives: orNothing(sentence(def.gives)),
    takes: orNothing(sentence(def.takes)),
    output: changesOutput(def, value)
      ? sentence(def.output)
      : def.inexact_values.length > 0
        ? `Nothing at this value. ${sentence(def.output)}`
        : orNothing(sentence(def.output)),
    memory: orNothing(sentence(def.memory)),
  };
  if (!plan || !def.in_plan) return rows;
  rows.memory = plan.loads
    ? `Pool ${f.gib(plan.kv.per_card_gib)} per card, ${f.int(plan.kv.pool_tokens)} tokens, ${f.ratio(plan.kv.contexts, 1)} max context.`
    : (plan.problems.find((p) => p.level === 'error')?.text ?? 'Will not load.');
  if (plan.loads && plan.experts) {
    const e = plan.experts;
    const moved = saved?.loads && saved.experts ? e.hot - saved.experts.hot : 0;
    rows.memory += ` Experts in VRAM ${f.int(e.hot)} of ${f.int(e.total)}${
      moved === 0 ? '' : ` (${f.int(Math.abs(moved))} ${moved > 0 ? 'more' : 'fewer'} than saved)`
    }, ${f.gib(e.cold_gib)} of host RAM for the rest.`;
  }
  const now = tightest(plan);
  const was = saved ? tightest(saved) : undefined;
  if (now && was && plan.loads) {
    const d = was.free_gib - now.free_gib;
    if (Math.abs(d) >= 0.05)
      rows.takes = `${rows.takes === 'Nothing.' ? '' : `${rows.takes} `}${f.gib(Math.abs(d))} ${d > 0 ? 'more' : 'less'} VRAM on every card. ${f.gib(now.free_gib)} stays free.`;
  }
  if (saved && plan.loads && Math.abs(plan.kv.contexts - saved.kv.contexts) >= 0.05)
    rows.gives = `${rows.gives === 'Nothing.' ? '' : `${rows.gives} `}Room for ${f.fixed(plan.kv.contexts, 1)} full contexts at once instead of ${f.fixed(saved.kv.contexts, 1)}.`;
  return rows;
}

export interface ValueRow {
  value: string;
  label: string;
  current: boolean;
  saved: boolean;
  perCard: string;
  pool: string;
  free: string;
  /** Experts in VRAM with this value (MoE), else null */
  experts: string | null;
  versus: string;
  refused: string | null;
}

/** Each value of a setting and the pool it would give. Values that would not load say why. */
export function valueTable(
  def: SettingDef,
  variants: { value: string; plan: Plan }[],
  current: string,
  savedValue: string,
): ValueRow[] {
  const base = variants.find((v) => equal(def, v.value, savedValue))?.plan;
  return variants.map(({ value, plan }) => {
    const isSaved = equal(def, value, savedValue);
    const d = base ? f.relative(base.kv.pool_tokens, plan.kv.pool_tokens) : null;
    const free = tightest(plan)?.free_gib ?? null;
    const err = plan.problems.find((p) => p.level === 'error');
    return {
      value,
      label: display(def, value),
      current: equal(def, value, current),
      saved: isSaved,
      perCard: f.gib(plan.kv.per_card_gib),
      pool: f.int(plan.kv.pool_tokens),
      free: f.gib(free),
      experts: plan.experts ? f.int(plan.experts.hot) : null,
      versus: isSaved ? 'saved' : d === null ? f.DASH : Math.abs(d) < 0.005 ? 'same' : f.change(d),
      refused: plan.loads
        ? null
        : (err?.text.replace(/^Will not load: /, 'will not load: ') ?? 'will not load'),
    };
  });
}
