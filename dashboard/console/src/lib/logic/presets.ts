/** Preset files, and what applying one would change. */
import type {
  Catalogue,
  Machine,
  Model,
  Plan,
  Preset,
  PresetFile,
  PresetMachine,
  PresetResults,
  SettingDef,
  SettingValues,
} from '../api/types.ts';
import * as f from '../format/format.ts';
import { changesOutput, display, equal, find, inexact, invalid, normalise, valueOf } from './settings.ts';

/* ---------- reading a file ---------- */

export interface ParsedFile {
  kind: 'preset' | 'bench';
  name: string;
  model: { id: string; arch: string | null; weights_id: string | null } | null;
  machine: PresetMachine | null;
  engine: { version: string | null; commit: string | null } | null;
  settings: SettingValues;
  results: PresetResults | null;
}

export type ParseResult = { ok: true; file: ParsedFile } | { ok: false; title: string; text: string };

type Json = Record<string, unknown>;

const isObject = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v);
const str = (v: unknown): string | null => (typeof v === 'string' && v !== '' ? v : null);
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

function scalar(v: unknown): string | null {
  if (typeof v === 'string') return v;
  if (typeof v === 'number' && Number.isFinite(v)) return String(v);
  if (typeof v === 'boolean') return v ? 'on' : 'off';
  return null;
}

/** Settings as an object, or as the config endpoint's list of {key, value, resolved}. */
function readSettings(raw: unknown): SettingValues | null {
  if (Array.isArray(raw)) {
    const out: SettingValues = {};
    for (const e of raw) {
      if (!isObject(e)) continue;
      const key = str(e.key);
      const value = scalar(e.value);
      if (key && value !== null && e.source !== 'default') out[key] = value;
    }
    return Object.keys(out).length > 0 ? out : null;
  }
  if (!isObject(raw)) return null;
  const out: SettingValues = {};
  for (const [k, v] of Object.entries(raw)) {
    const value = scalar(v);
    if (value !== null) out[k] = value;
  }
  return out;
}

function readResults(raw: unknown): PresetResults | null {
  if (!isObject(raw)) return null;
  const streams: PresetResults['streams'] = [];
  if (Array.isArray(raw.streams)) {
    for (const s of raw.streams) {
      const n = isObject(s) ? num(s.streams) : null;
      const r = isObject(s) ? num(s.all_tok_s) : null;
      if (n !== null && r !== null) streams.push({ streams: n, all_tok_s: r });
    }
  }
  const one = num(raw.decode_1_stream_tok_s);
  if (one !== null && !streams.some((s) => s.streams === 1)) streams.push({ streams: 1, all_tok_s: one });
  for (const [k, v] of Object.entries(raw)) {
    const m = /^all_streams_(\d+)_tok_s$/.exec(k);
    const r = num(v);
    if (m && r !== null) streams.push({ streams: Number(m[1]), all_tok_s: r });
  }
  streams.sort((a, b) => a.streams - b.streams);
  return {
    corpus: str(raw.corpus) ?? 'unknown corpus',
    run_id: num(raw.run_id),
    tokens_per_step: num(raw.tokens_per_step),
    streams,
  };
}

/** Reads a preset or a benchmark result. Only model and settings are needed. */
export function parsePresetFile(text: string, fileName: string): ParseResult {
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch (e) {
    const why = e instanceof Error ? e.message : 'unreadable';
    return { ok: false, title: `${fileName} is not valid JSON`, text: `${why}. Nothing was imported.` };
  }
  if (!isObject(json))
    return {
      ok: false,
      title: `${fileName} is not a preset`,
      text: 'A preset file is one JSON object. Nothing was imported.',
    };

  const server = isObject(json.server_config) ? json.server_config : null;
  const settings = readSettings(json.settings) ?? readSettings(server?.settings);
  if (!settings || Object.keys(settings).length === 0) {
    const bench = typeof json.format === 'string' && json.format.startsWith('xenithium.bench/');
    return {
      ok: false,
      title: `${fileName} has no "settings" object`,
      text: bench
        ? 'This benchmark did not record its server settings ("server_config"), so there is nothing to apply. Choose another file.'
        : 'A preset or benchmark file lists its settings under "settings", so there is nothing to apply. Choose another file.',
    };
  }
  const m = json.model ?? server?.model;
  const modelId = isObject(m) ? str(m.id) : str(m);
  const machine = isObject(json.machine) ? json.machine : null;
  const gpu = machine ? str(machine.gpu) : null;
  const engine = isObject(json.engine) ? json.engine : null;
  return {
    ok: true,
    file: {
      kind: typeof json.format === 'string' && json.format.includes('.bench/') ? 'bench' : 'preset',
      name: str(json.name) ?? fileName.replace(/\.json$/i, ''),
      model: modelId
        ? {
            id: modelId,
            arch: isObject(m) ? str(m.arch) : null,
            weights_id: isObject(m) ? (str(m.weights_id) ?? str(m.weights_sha256)) : null,
          }
        : null,
      machine:
        machine && gpu !== null
          ? { cards: num(machine.cards) ?? 1, gpu, vram_gib: num(machine.vram_gib) }
          : null,
      engine: engine ? { version: str(engine.version), commit: str(engine.commit) } : null,
      settings,
      results: readResults(json.results),
    },
  };
}

/** The exported file: the format import reads. */
export function toPresetFile(p: Preset, fallback: { model: Model; machine: Machine }): PresetFile {
  const { model, machine } = fallback;
  const gpu = machine.cards[0];
  return {
    format: 'xenithium.preset/1',
    name: p.name,
    model: p.model ?? { id: model.id, arch: model.arch, weights_id: model.weights_id },
    machine:
      p.machine ??
      (gpu ? { cards: model.cards, gpu: gpu.name.replace(/^Intel /, ''), vram_gib: gpu.vram_gib } : null),
    engine: p.engine ?? machine.engine,
    settings: p.settings,
    ...(p.results ? { results: p.results } : {}),
  };
}

export function exportFileName(name: string): string {
  const slug = name
    .toLowerCase()
    .replace(/[^\p{L}\p{N}.]+/gu, '-')
    .replace(/^-+|-+$/g, '');
  return `${slug || 'preset'}.preset.json`;
}

/* ---------- comparing with the current settings ---------- */

export interface PresetRow {
  key: string;
  def: SettingDef;
  from: string;
  to: string;
  /** Why the row is locked, or null */
  bad: string | null;
  /** The new value changes output. Also from one inexact value to another: replies differ again. */
  changesOutput: boolean;
  becomesExact: boolean;
}

export interface PresetDiff {
  rows: PresetRow[];
  skipped: { key: string; reason: string }[];
  renamed: { from: string; to: string }[];
  sameWeights: boolean | null;
}

/** "5c1e9a…" matches "5c1e9a4f20d7…": files may shorten the id. */
export function weightsMatch(a: string | null | undefined, b: string | null | undefined): boolean | null {
  const clean = (s: string) => s.toLowerCase().replace(/[^0-9a-f]/g, '');
  if (!a || !b) return null;
  const x = clean(a);
  const y = clean(b);
  if (x.length < 6 || y.length < 6) return null;
  return x.startsWith(y) || y.startsWith(x);
}

export function diffPreset(
  preset: Preset,
  model: Model,
  catalogue: Catalogue,
  current: SettingValues,
): PresetDiff {
  const out: PresetDiff = {
    rows: [],
    skipped: [],
    renamed: [],
    sameWeights: weightsMatch(preset.model?.weights_id, model.weights_id),
  };
  const seen = new Set<string>();
  for (const [rawKey, rawValue] of Object.entries(preset.settings)) {
    let key = rawKey.trim().toUpperCase();
    const alias = catalogue.aliases[key];
    if (alias) {
      out.renamed.push({ from: key, to: alias });
      key = alias;
    }
    const gone = catalogue.removed[key];
    if (gone !== undefined) {
      out.skipped.push({ key: rawKey, reason: gone });
      continue;
    }
    const def = find(catalogue, key);
    if (!def) {
      out.skipped.push({
        key: rawKey,
        reason: 'not a setting this engine knows: from a newer engine, or a typo',
      });
      continue;
    }
    if (seen.has(key)) {
      out.skipped.push({ key: rawKey, reason: `the file sets ${key} twice` });
      continue;
    }
    seen.add(key);
    if (!def.relevant) {
      out.skipped.push({ key: rawKey, reason: def.irrelevant_reason ?? 'this model does not read it' });
      continue;
    }
    if (def.depends_on_checkpoint && out.sameWeights === false) {
      out.skipped.push({
        key: rawKey,
        reason: 'depends on the checkpoint, and the file was made for another build',
      });
      continue;
    }
    const to = normalise(def, rawValue);
    const from = valueOf(def, current);
    if (equal(def, from, to)) continue;
    const was = changesOutput(def, from);
    const will = changesOutput(def, to);
    out.rows.push({
      key,
      def,
      from,
      to,
      bad: invalid(def, to),
      changesOutput: will,
      becomesExact: was && !will,
    });
  }
  const order = new Map(catalogue.settings.map((s, i) => [s.key, i]));
  out.rows.sort((a, b) => (order.get(a.key) ?? 0) - (order.get(b.key) ?? 0));
  return out;
}

/** Every valid row ticked; invalid rows locked off. */
export function defaultTicks(diff: PresetDiff): Record<string, boolean> {
  return Object.fromEntries(diff.rows.map((r) => [r.key, r.bad === null]));
}

/** The current values with the ticked changes. */
export function withTicked(
  diff: PresetDiff,
  ticks: Record<string, boolean>,
  current: SettingValues,
): SettingValues {
  const next = { ...current };
  for (const r of diff.rows) if (ticks[r.key] && r.bad === null) next[r.key] = r.to;
  return next;
}

/* ---------- checks ---------- */

export interface Check {
  level: 'ok' | 'warning' | 'error' | 'info';
  text: string;
}

export function machineText(m: PresetMachine): string {
  return `${m.cards} × ${m.gpu}`;
}

export function sameMachine(m: PresetMachine, model: Model, here: Machine): boolean {
  const gpu = here.cards[0]?.name.replace(/^Intel /, '');
  return m.cards === model.cards && m.gpu.replace(/^Intel /, '') === gpu;
}

/** The six checks, in order: model, machine, engine, values, plan, exactness. */
export function checks(
  preset: Preset,
  diff: PresetDiff,
  ticks: Record<string, boolean>,
  ctx: { model: Model; machine: Machine; catalogue: Catalogue; current: SettingValues },
  plan: Plan | null,
  currentPlan: Plan | null,
): Check[] {
  const { model, machine, catalogue, current } = ctx;
  const out: Check[] = [];
  const short = (id: string) => `${id.slice(0, 6)}…`;

  if (preset.foreign_model)
    return [
      {
        level: 'error',
        text: `Made for ${preset.foreign_model}, which is not on this machine. It stays under Imported.`,
      },
    ];

  const theirs = preset.model?.weights_id ?? null;
  if (!preset.model)
    out.push({
      level: 'warning',
      text: 'The file does not say which model it is for. Check each change before applying.',
    });
  else if (diff.sameWeights === false)
    out.push({
      level: 'warning',
      text: `Made for another build of ${model.id} (weights ${short(theirs ?? '')}, here ${short(model.weights_id ?? '')}). Values that depend on the checkpoint are skipped.`,
    });
  else if (diff.sameWeights === true)
    out.push({
      level: 'ok',
      text: `Made for ${model.id}, same weights (${short(model.weights_id ?? '')}).`,
    });
  else out.push({ level: 'ok', text: `Made for ${model.id}.` });

  if (preset.machine) {
    if (sameMachine(preset.machine, model, machine))
      out.push({ level: 'ok', text: `Made on the same cards, ${machineText(preset.machine)}.` });
    else
      out.push({
        level: 'warning',
        text: `Made on ${machineText(preset.machine)}. The plan below is re-run for this machine.`,
      });
  } else if (preset.source === 'import')
    out.push({ level: 'info', text: 'The file does not say which cards it was made on.' });

  if (diff.renamed.length > 0)
    out.push({
      level: 'ok',
      text: `Renamed keys mapped: ${diff.renamed.map((r) => `${r.from} → ${r.to}`).join(', ')}.`,
    });
  if (diff.skipped.length > 0)
    out.push({
      level: 'warning',
      text: `${f.plural(diff.skipped.length, 'key is', 'keys are')} not applied, listed under the changes.`,
    });
  else out.push({ level: 'ok', text: 'Every key is one this engine reads.' });

  const bad = diff.rows.filter((r) => r.bad !== null).length;
  if (bad > 0)
    out.push({
      level: 'error',
      text: `${f.plural(bad, 'value is', 'values are')} not valid for this model and unticked.`,
    });

  if (plan) {
    if (plan.problems.length > 0) for (const p of plan.problems) out.push({ level: p.level, text: p.text });
    else {
      const same = currentPlan && currentPlan.kv.pool_tokens === plan.kv.pool_tokens;
      out.push({
        level: 'ok',
        text: same
          ? `Fits: the KV pool stays at ${f.int(plan.kv.pool_tokens)} tokens.`
          : `Fits: ${f.int(plan.kv.pool_tokens)} tokens of KV, ${f.ratio(plan.kv.contexts, 1)} max context.`,
      });
    }
  }

  const after = withTicked(diff, ticks, current);
  const ticked = diff.rows.filter((r) => ticks[r.key] && r.bad === null);
  const newly = ticked.filter((r) => r.changesOutput);
  const nearer = ticked.filter((r) => r.becomesExact);
  const ix = inexact(catalogue, after);
  if (newly.length > 0)
    out.push({
      level: 'warning',
      text: `Changes output: ${newly.map((r) => `${r.def.name} ${display(r.def, r.to)}`).join(', ')}.`,
    });
  else if (ix.length === 0) out.push({ level: 'ok', text: 'Bit-exact: output matches a plain run.' });
  else if (nearer.length > 0)
    out.push({
      level: 'ok',
      text: `Closer to exact: ${nearer.map((r) => `${r.def.name} ${display(r.def, r.to)}`).join(', ')}. Other settings still change output.`,
    });
  else
    out.push({
      level: 'ok',
      text: 'Output unchanged by these changes.',
    });
  return out;
}

/** Why Apply is disabled, or null. */
export function blocked(preset: Preset, plan: Plan | null): string | null {
  if (preset.foreign_model) return 'This model is not on this machine.';
  if (plan && !plan.loads) return 'Will not load with these changes.';
  return null;
}
