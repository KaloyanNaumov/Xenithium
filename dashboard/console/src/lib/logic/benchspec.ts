/** Benchmark presets: what is measured. Reading what people type, and saying what is wrong with it. */
import type {
  BenchParamOption,
  BenchScenarioOption,
  BenchSpec,
  BenchStep,
  BenchSuiteOption,
  ScenarioBenchSpec,
  SimpleBenchSpec,
} from '../api/types.ts';
import * as f from '../format/format.ts';

export const COMMON_STREAMS = [1, 2, 4, 8, 16, 32];
export const COMMON_DEPTHS = [8192, 32768, 131072, 262144, 524288, 1048576];
/** The built-in presets' document lengths: what a scenario preset offers when it starts on the bench's own prompts */
const DEFAULT_PROMPT_TOKENS = 2048;
const DEFAULT_OUTPUT_TOKENS = 256;
/** Shorter replies measure the first token only (the console refuses them too) */
const MIN_OUTPUT_TOKENS = 16;
/** Scenario ids a preset's one-line summary names before it says how many more */
const SUMMARY_STEPS = 4;

export const isScenarioSpec = (spec: BenchSpec): spec is ScenarioBenchSpec => 'steps' in spec;

/** "8K", "1M", "32,768" and "32768" as tokens. K and M are powers of two, as context lengths are written. */
export function parseTokens(text: string): number | null {
  const m = /^(\d+(?:\.\d+)?)\s*([km])?$/i.exec(text.trim().replace(/[_\s]/g, ''));
  if (!m) return null;
  const scale = m[2] ? (m[2].toLowerCase() === 'k' ? 1024 : 1024 * 1024) : 1;
  const n = Number(m[1]) * scale;
  return Number.isInteger(n) && n > 0 ? n : null;
}

/**
 * A list separated by commas or spaces. Sorted, without repeats; null when an entry is not a number.
 * In token lists "32,768" is one number; in stream counts "1,128" is two.
 */
export function parseList(text: string, grouped = true): number[] | null {
  const entries = (grouped ? text.replace(/(\d),(?=\d{3}(?!\d))/g, '$1') : text)
    .split(/[,;\s]+/)
    .filter((x) => x !== '');
  const out = entries.map(parseTokens);
  if (out.some((n) => n === null)) return null;
  return [...new Set(out as number[])].sort((a, b) => a - b);
}

/** 8192 → "8K", 1048576 → "1M", 5000 → "5000": text parseList reads back. */
export function writeTokens(n: number): string {
  if (n % (1024 * 1024) === 0) return `${n / (1024 * 1024)}M`;
  return n % 1024 === 0 ? `${n / 1024}K` : String(n);
}

export function writeList(list: number[]): string {
  return list.map(writeTokens).join(', ');
}

/** Stream counts are plain numbers: 1024 streams would not read as "1K". */
export function writeCounts(list: number[]): string {
  return list.join(', ');
}

/* ---------- the simple form ---------- */

export interface SpecDraft {
  name: string;
  corpus_id: string;
  streams: string;
  prompt: string;
  output: string;
  depths: string;
  repeats: string;
}

export type SpecField = keyof SpecDraft;

export function toDraft(name: string, spec: SimpleBenchSpec): SpecDraft {
  return {
    name,
    corpus_id: spec.corpus_id,
    streams: writeCounts(spec.streams),
    prompt: writeTokens(spec.prompt_tokens),
    output: writeTokens(spec.output_tokens),
    depths: writeList(spec.depths_tokens),
    repeats: String(spec.repeats),
  };
}

export interface SpecResult {
  spec: SimpleBenchSpec | null;
  errors: Partial<Record<SpecField, string>>;
}

const outputError = (output: number | null): string | undefined =>
  output === null
    ? 'Enter a number of tokens, for example 256.'
    : output < MIN_OUTPUT_TOKENS
      ? `At least ${MIN_OUTPUT_TOKENS} tokens: shorter replies measure the first token only.`
      : undefined;

const contextError = (prompt: number, output: number, maxContext: number) =>
  `${f.int(prompt)} and a ${f.int(output)}-token reply are more than this model supports (${f.int(maxContext)}).`;

/** The draft as a spec, or what is wrong with each field. maxContext is the model's, null when unknown. */
export function readDraft(d: SpecDraft, maxContext: number | null): SpecResult {
  const errors: SpecResult['errors'] = {};
  const streams = parseList(d.streams, false);
  const prompt = parseTokens(d.prompt);
  const output = parseTokens(d.output);
  const depths = parseList(d.depths);
  const repeats = /^\d+$/.test(d.repeats.trim()) ? Number(d.repeats) : null;

  if (d.name.trim() === '') errors.name = 'Enter a name.';
  if (d.corpus_id === '') errors.corpus_id = 'Choose a corpus.';
  if (streams === null) errors.streams = 'Enter numbers separated by commas, for example 1, 4, 16.';
  else if (streams.length === 0) errors.streams = 'Enter at least one stream count.';
  else if (streams.some((n) => n > 1024)) errors.streams = 'At most 1,024 streams.';
  if (prompt === null) errors.prompt = 'Enter a number of tokens, for example 2K.';
  const wrongOutput = outputError(output);
  if (wrongOutput) errors.output = wrongOutput;
  if (depths === null) errors.depths = 'Enter token counts separated by commas, for example 8K, 128K.';
  if (repeats === null || repeats < 1 || repeats > 20) errors.repeats = 'Enter a whole number from 1 to 20.';

  if (maxContext !== null && output !== null) {
    if (prompt !== null && prompt + output > maxContext)
      errors.prompt = contextError(prompt, output, maxContext);
    const deep = depths?.find((n) => n > maxContext);
    if (deep !== undefined)
      errors.depths = `${f.int(deep)} is more than this model supports (${f.int(maxContext)}).`;
  }

  if (
    Object.keys(errors).length > 0 ||
    streams === null ||
    prompt === null ||
    output === null ||
    depths === null ||
    repeats === null
  )
    return { spec: null, errors };
  return {
    spec: {
      corpus_id: d.corpus_id,
      streams,
      prompt_tokens: prompt,
      output_tokens: output,
      depths_tokens: depths,
      repeats,
    },
    errors,
  };
}

/**
 * Why a saved spec cannot run on a model, or null. Presets are shared by models with different limits.
 * A scenario spec's limits are the console's to say (BenchPreset.cannot_run): its parameters' meaning is the bench's.
 */
export function cannotRun(spec: BenchSpec, maxContext: number | null): string | null {
  if (isScenarioSpec(spec)) return null;
  const { errors } = readDraft(toDraft('x', spec), maxContext);
  return Object.values(errors)[0] ?? null;
}

/* ---------- the scenario form ---------- */

/** A step being edited: its scenario and the values typed, '' where the default stays. */
export interface StepDraft {
  /** Keeps a card's inputs with it when steps move */
  key: number;
  scenario: string;
  values: Record<string, string>;
}

export interface ScenarioDraft {
  name: string;
  corpus_id: string;
  steps: StepDraft[];
  /** The short prompts (decode, the concurrency sweep, arrivals): corpus documents, or the bench's own */
  documents: boolean;
  prompt: string;
  output: string;
}

export type ScenarioField = 'name' | 'corpus_id' | 'steps' | 'prompt' | 'output';

export interface ScenarioResult {
  spec: ScenarioBenchSpec | null;
  errors: Partial<Record<ScenarioField, string>>;
  /** Per step, what is wrong with each parameter's value (and '' for the step itself) */
  steps: Record<string, string>[];
}

let stepKeys = 0;

export function toStepDraft(step: BenchStep): StepDraft {
  return { key: ++stepKeys, scenario: step.scenario, values: { ...step.params } };
}

export function toScenarioDraft(name: string, spec: ScenarioBenchSpec): ScenarioDraft {
  return {
    name,
    corpus_id: spec.corpus_id,
    steps: spec.steps.map(toStepDraft),
    documents: spec.prompt_tokens !== undefined,
    prompt: writeTokens(spec.prompt_tokens ?? DEFAULT_PROMPT_TOKENS),
    output: writeTokens(spec.output_tokens ?? DEFAULT_OUTPUT_TOKENS),
  };
}

/** The simple fields as the steps they run (the console's estimate lists them), with the same documents. */
export function scenarioDraftOf(d: SpecDraft, steps: BenchStep[]): ScenarioDraft {
  return {
    name: d.name,
    corpus_id: d.corpus_id,
    steps: steps.map((s) => toStepDraft({ scenario: s.scenario, params: s.params })),
    documents: true,
    prompt: d.prompt,
    output: d.output,
  };
}

/** A suite's steps and parameters in place of the draft's, on the bench's own prompts as the suite runs them. */
export function withSuite(d: ScenarioDraft, suite: BenchSuiteOption): ScenarioDraft {
  return { ...d, steps: suite.steps.map(toStepDraft), documents: false };
}

const isNumber = (text: string) => /^\d+(\.\d+)?$/.test(text);
const isWhole = (text: string) => /^\d+$/.test(text);

/** A value as the bench reads it: lists of numbers without the spaces people type after commas. */
const normalised = (p: BenchParamOption, text: string) =>
  p.form === 'text' ? text.trim() : text.replace(/\s+/g, '');

/** What is wrong with a value typed for a parameter; null when it reads as the parameter's form ('' keeps the default). */
export function valueError(p: BenchParamOption, text: string): string | null {
  const value = normalised(p, text);
  if (value === '') return null;
  const reads = p.whole ? isWhole : isNumber;
  const noun = p.whole ? 'whole number' : 'number';
  if (p.form === 'number' && !reads(value)) return `Enter a ${noun} of 0 or more, for example ${p.default}.`;
  if (p.form === 'numbers' && !value.split(',').every(reads))
    return `Enter ${noun}s of 0 or more separated by commas, for example ${p.default}.`;
  return null;
}

/** The draft as a spec, or what is wrong with each field and each step's values. */
export function readScenarioDraft(d: ScenarioDraft, scenarios: BenchScenarioOption[]): ScenarioResult {
  const errors: ScenarioResult['errors'] = {};
  if (d.name.trim() === '') errors.name = 'Enter a name.';
  if (d.corpus_id === '') errors.corpus_id = 'Choose a corpus.';
  if (d.steps.length === 0) errors.steps = 'Add at least one scenario.';
  const prompt = parseTokens(d.prompt);
  const output = parseTokens(d.output);
  if (d.documents) {
    if (prompt === null) errors.prompt = 'Enter a number of tokens, for example 2K.';
    const wrongOutput = outputError(output);
    if (wrongOutput) errors.output = wrongOutput;
  }

  const stepErrors = d.steps.map((step): Record<string, string> => {
    const scenario = scenarios.find((s) => s.id === step.scenario);
    if (!scenario) return { '': `This console's bench has no scenario "${step.scenario}". Remove the step.` };
    const wrong: Record<string, string> = {};
    for (const p of scenario.params) {
      const why = valueError(p, step.values[p.key] ?? '');
      if (why) wrong[p.key] = why;
    }
    return wrong;
  });

  if (Object.keys(errors).length > 0 || stepErrors.some((e) => Object.keys(e).length > 0))
    return { spec: null, errors, steps: stepErrors };
  const steps = d.steps.map((step): BenchStep => {
    const params: Record<string, string> = {};
    for (const p of scenarios.find((s) => s.id === step.scenario)?.params ?? []) {
      const value = normalised(p, step.values[p.key] ?? '');
      if (value !== '') params[p.key] = value;
    }
    return { scenario: step.scenario, params };
  });
  const documents =
    d.documents && prompt !== null && output !== null ? { prompt_tokens: prompt, output_tokens: output } : {};
  return { spec: { corpus_id: d.corpus_id, steps, ...documents }, errors, steps: stepErrors };
}

/* ---------- both forms ---------- */

/** The editor's state: both forms' fields, so switching back and forth loses nothing typed. */
export interface PresetDraft {
  form: 'simple' | 'scenarios';
  simple: SpecDraft;
  scenarios: ScenarioDraft;
}

/**
 * A preset in the editor. A simple preset opens in the simple form (its scenario steps are made on the first switch);
 * a scenario preset opens on its steps, with `simpleBase` (a built-in preset's spec) behind the simple form.
 */
export function toPresetDraft(name: string, spec: BenchSpec, simpleBase: SimpleBenchSpec): PresetDraft {
  if (isScenarioSpec(spec))
    return {
      form: 'scenarios',
      simple: toDraft(name, { ...simpleBase, corpus_id: spec.corpus_id }),
      scenarios: toScenarioDraft(name, spec),
    };
  const simple = toDraft(name, spec);
  return {
    form: 'simple',
    simple,
    scenarios: {
      name,
      corpus_id: spec.corpus_id,
      steps: [],
      documents: true,
      prompt: simple.prompt,
      output: simple.output,
    },
  };
}

/** The spec the editor would save, or null while a field is wrong. */
export function presetSpec(
  d: PresetDraft,
  maxContext: number | null,
  scenarios: BenchScenarioOption[],
): BenchSpec | null {
  return d.form === 'simple'
    ? readDraft(d.simple, maxContext).spec
    : readScenarioDraft(d.scenarios, scenarios).spec;
}

/** The parts of a run, in order: a simple spec's fixed names, or each step's scenario title. */
export function phases(spec: BenchSpec, scenarios: BenchScenarioOption[] = []): string[] {
  if (isScenarioSpec(spec))
    return spec.steps.map((s) => scenarios.find((x) => x.id === s.scenario)?.title ?? s.scenario);
  return [
    'Decode',
    ...(spec.streams.some((n) => n > 1) ? ['Concurrency sweep'] : []),
    ...(spec.depths_tokens.length > 0 ? ['Prefill by depth', 'Decode at depth'] : []),
  ];
}

/** "decode, prefill, needle" or "decode, prefill, needle, mixed and 3 more" */
export function stepsText(steps: BenchStep[]): string {
  const ids = steps.map((s) => s.scenario);
  if (ids.length <= SUMMARY_STEPS) return ids.join(', ');
  return `${ids.slice(0, SUMMARY_STEPS).join(', ')} and ${ids.length - SUMMARY_STEPS} more`;
}

/**
 * "1 to 16 streams · 2K prompts, 256-token replies · depths 8K, 32K · 3 repeats", or for chosen scenarios
 * "3 scenarios: decode, prefill, needle · the bench's own prompts"
 */
export function specText(spec: BenchSpec): string {
  if (isScenarioSpec(spec)) {
    const prompts =
      spec.prompt_tokens !== undefined && spec.output_tokens !== undefined
        ? `${writeTokens(spec.prompt_tokens)} documents, ${f.int(spec.output_tokens)}-token replies`
        : "the bench's own prompts";
    return `${f.plural(spec.steps.length, 'scenario')}: ${stepsText(spec.steps)} · ${prompts}`;
  }
  const first = spec.streams[0] ?? 0;
  const last = spec.streams.at(-1) ?? 0;
  const streams = first === last ? f.plural(first, 'stream') : `${first} to ${last} streams`;
  return [
    streams,
    `${writeTokens(spec.prompt_tokens)} prompts, ${f.int(spec.output_tokens)}-token replies`,
    spec.depths_tokens.length > 0 ? `depths ${writeList(spec.depths_tokens)}` : null,
    f.plural(spec.repeats, 'repeat'),
  ]
    .filter(Boolean)
    .join(' · ');
}

/** "Takes ~6 min." or "Takes ~6 min and the time of needle, quality (not estimated)." */
export function estimateText(minutes: number, unestimated: string[]): string {
  const time = `Takes ${f.estimate(f.duration(minutes * 60))}`;
  return unestimated.length === 0
    ? `${time}.`
    : `${time} and the time of ${unestimated.join(', ')} (not estimated).`;
}
