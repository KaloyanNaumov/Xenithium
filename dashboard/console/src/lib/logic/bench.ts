/**
 * Comparing benchmark runs. A run is a preset, a corpus and a machine, and runs only compare fairly
 * when the last two match. The console never calls either run faster otherwise.
 */
import type { BenchRun, BenchUsed } from '../api/types.ts';
import * as f from '../format/format.ts';
import { stepsText } from './benchspec.ts';

export interface Difference {
  key: string;
  a: string;
  b: string;
}

export interface FairCheck {
  ok: boolean;
  same: string;
  differ: string;
}

export interface Comparison {
  a: BenchRun;
  b: BenchRun;
  settings: Difference[];
  checks: FairCheck[];
  sameCorpus: boolean;
  sameMachine: boolean;
  sameWork: boolean;
  fair: boolean;
  /** Relative change of B against A per stream count both runs measured. */
  byStreams: { streams: number; a: number; b: number; change: number }[];
  measures: { label: string; a: string; b: string; change: number | null }[];
  verdict: string;
}

const cardsOf = (r: BenchRun) => `${r.machine.cards} × ${r.machine.gpu.replace(/^(Intel )?Arc Pro /, '')}`;
const capOf = (r: BenchRun) =>
  r.machine.power_cap_w === null ? '' : ` at ${f.watts(r.machine.power_cap_w)}`;
/**
 * Prompt and reply lengths change the numbers themselves. Repeats and stream counts only add to them. Runs of
 * chosen scenarios also do the same work only with the same steps and parameters.
 */
function sameWork(a: BenchRun, b: BenchRun): boolean | null {
  if (a.bench === null && b.bench === null) return true; // both from before runs recorded it
  if (a.bench === null || b.bench === null) return null;
  const sameLengths =
    a.bench.prompt_tokens === b.bench.prompt_tokens && a.bench.output_tokens === b.bench.output_tokens;
  if (!chosenScenarios(a.bench) && !chosenScenarios(b.bench)) return sameLengths;
  return sameLengths && stepsKey(a.bench) === stepsKey(b.bench);
}

/** A run of chosen scenarios: no repeats of the simple form, its steps recorded. */
const chosenScenarios = (bench: BenchUsed) => bench.repeats === null && bench.steps !== undefined;
const stepsKey = (bench: BenchUsed) =>
  JSON.stringify((bench.steps ?? []).map((s) => [s.scenario, Object.entries(s.params).sort()]));

const workText = (r: BenchRun) => {
  if (!r.bench) return 'not recorded';
  const prompts =
    r.bench.prompt_tokens === null || r.bench.output_tokens === null
      ? "the bench's own prompts"
      : `${f.int(r.bench.prompt_tokens)}-token prompts, ${f.int(r.bench.output_tokens)}-token replies`;
  return chosenScenarios(r.bench) ? `${prompts}, ${stepsText(r.bench.steps ?? [])}` : prompts;
};

/** How a run measured, for the run list: its benchmark preset, and the scenarios when it chose them. */
export function howText(r: BenchRun): string {
  if (!r.bench) return 'not recorded';
  return chosenScenarios(r.bench) ? `${r.bench.name}: ${stepsText(r.bench.steps ?? [])}` : r.bench.name;
}

const engineOf = (r: BenchRun) => r.engine.commit ?? r.engine.version ?? 'unknown';

export { cardsOf };

export function corpusText(r: BenchRun): string {
  return r.corpus.size ? `${r.corpus.name} (${r.corpus.size})` : r.corpus.name;
}

/** Everything that differs in the settings, not just what was meant to change. */
export function settingDifferences(a: BenchRun, b: BenchRun): Difference[] {
  const keys = new Set([...Object.keys(a.settings), ...Object.keys(b.settings)]);
  return [...keys]
    .sort()
    .filter((k) => a.settings[k] !== b.settings[k])
    .map((k) => ({ key: k, a: a.settings[k] ?? 'default', b: b.settings[k] ?? 'default' }));
}

export function compare(a: BenchRun, b: BenchRun): Comparison {
  const sameCorpus =
    a.corpus.id === b.corpus.id && a.corpus.hash === b.corpus.hash && a.corpus.size === b.corpus.size;
  const sameMachine = cardsOf(a) === cardsOf(b) && a.machine.power_cap_w === b.machine.power_cap_w;
  const sameModel = a.model.id === b.model.id;
  const sameWeights = a.model.weights_id === b.model.weights_id;
  const sameEngine = engineOf(a) === engineOf(b);
  const work = sameWork(a, b);
  const fair = sameCorpus && sameMachine && sameModel && work === true;

  const checks: FairCheck[] = [
    {
      ok: sameCorpus,
      same: `Same corpus, ${corpusText(a)}`,
      differ: `Different corpora: ${corpusText(a)} and ${corpusText(b)}`,
    },
    {
      ok: sameMachine,
      same: `Same cards and cap, ${cardsOf(a)}${capOf(a)}`,
      differ: `Different cards: ${cardsOf(a)}${capOf(a)} and ${cardsOf(b)}${capOf(b)}`,
    },
    ...(a.bench === null && b.bench === null
      ? []
      : [
          {
            ok: work === true,
            same: `Same lengths, ${workText(a)}`,
            differ:
              work === null
                ? 'One run does not record its prompt and reply lengths'
                : `Different lengths: ${workText(a)} and ${workText(b)}`,
          },
        ]),
    {
      ok: sameEngine,
      same: `Same engine, ${engineOf(a)}`,
      differ: `Different engines: ${engineOf(a)} and ${engineOf(b)}`,
    },
  ];
  if (!sameModel)
    checks.unshift({ ok: false, same: '', differ: `Different models: ${a.model.id} and ${b.model.id}` });
  else if (!sameWeights) checks.unshift({ ok: false, same: '', differ: `Different builds of ${a.model.id}` });

  const byStreams = a.results.streams.flatMap((x) => {
    const y = b.results.streams.find((s) => s.streams === x.streams);
    const d = y ? f.relative(x.all_tok_s, y.all_tok_s) : null;
    return y && d !== null && x.all_tok_s !== null && y.all_tok_s !== null
      ? [{ streams: x.streams, a: x.all_tok_s, b: y.all_tok_s, change: d }]
      : [];
  });

  return {
    a,
    b,
    settings: settingDifferences(a, b),
    checks,
    sameCorpus,
    sameMachine,
    fair,
    byStreams,
    measures: measures(a, b),
    sameWork: work === true,
    verdict: verdict(byStreams, sameCorpus, sameMachine && sameModel, work === true),
  };
}

function measures(a: BenchRun, b: BenchRun): Comparison['measures'] {
  const rows: Comparison['measures'] = [];
  const add = (
    label: string,
    x: number | null | undefined,
    y: number | null | undefined,
    fmt: (n: number | null | undefined) => string,
  ) => rows.push({ label, a: fmt(x), b: fmt(y), change: f.relative(x, y) });
  const at = (r: BenchRun, n: number) => r.results.streams.find((s) => s.streams === n);
  const most = Math.max(
    0,
    ...a.results.streams.map((s) => s.streams).filter((n) => b.results.streams.some((s) => s.streams === n)),
  );
  add('Decode, 1 stream', at(a, 1)?.per_stream_tok_s, at(b, 1)?.per_stream_tok_s, f.tokPerSec);
  if (most > 1) {
    add(`Decode, ${most} streams`, at(a, most)?.decode_tok_s, at(b, most)?.decode_tok_s, f.tokPerSec);
    add(
      `End to end, ${most} streams (prompt reading included)`,
      at(a, most)?.all_tok_s,
      at(b, most)?.all_tok_s,
      f.tokPerSec,
    );
  }
  // A decode number without acceptance cannot be interpreted.
  add('Tokens per step', a.results.tokens_per_step, b.results.tokens_per_step, (n) => f.fixed(n, 2));
  add('Accepted drafts per step', a.results.accepted_per_step, b.results.accepted_per_step, (n) =>
    f.fixed(n, 2),
  );
  add('First token, p95', a.results.ttft_p95_s, b.results.ttft_p95_s, (n) =>
    f.seconds(n == null ? n : n * 1000),
  );
  add(
    'Energy per 1M output tokens',
    a.results.energy_cost_per_1m_output,
    b.results.energy_cost_per_1m_output,
    (n) => f.money(n),
  );
  return rows;
}

/** Below this, two runs are the same: repeated runs differ by about this much. */
const NOISE = 0.01;

const words = (ns: number[]): string =>
  ns.length <= 1 ? String(ns[0] ?? '') : `${ns.slice(0, -1).join(', ')} and ${ns.at(-1)}`;

const size = (share: number) => f.change(Math.abs(share)).replace('+', '');

const streamsWord = (n: number) => (n === 1 ? 'stream' : 'streams');

export function verdict(
  rows: { streams: number; change: number }[],
  sameCorpus: boolean,
  sameMachine: boolean,
  sameLengths = true,
): string {
  if (!sameCorpus)
    return 'No verdict: the runs used different corpora, and drafters guess some text far more easily than other. Re-run B on the same corpus to compare.';
  if (!sameMachine)
    return 'No verdict: the runs were measured on different machines or models. Benchmark B here to compare.';
  if (!sameLengths)
    return 'No verdict: the runs used different prompt or reply lengths, which change the speed by themselves. Run B again with the same benchmark preset to compare.';
  if (rows.length === 0) return 'No verdict: the runs share no stream count.';

  const sorted = [...rows].sort((x, y) => x.streams - y.streams);
  const up = sorted.filter((r) => r.change > NOISE);
  const down = sorted.filter((r) => r.change < -NOISE);
  const span = (rs: { change: number }[]) => {
    const all = rs.map((r) => Math.abs(r.change));
    const lo = size(Math.min(...all));
    const hi = size(Math.max(...all));
    return lo === hi ? hi : `${lo} to ${hi}`;
  };
  if (up.length === 0 && down.length === 0)
    return `No difference: every stream count is within ${size(NOISE)}.`;
  if (down.length === 0)
    return up.length === sorted.length
      ? `B is faster at every stream count, by ${span(up)}.`
      : `B is ${span(up)} faster at ${words(up.map((r) => r.streams))} ${streamsWord(up.at(-1)?.streams ?? 0)} and the same otherwise.`;
  if (up.length === 0)
    return down.length === sorted.length
      ? `B is slower at every stream count, by ${span(down)}.`
      : `B is ${span(down)} slower at ${words(down.map((r) => r.streams))} ${streamsWord(down.at(-1)?.streams ?? 0)} and the same otherwise.`;

  const lastUp = up.at(-1)?.streams ?? 0;
  const firstDown = down[0]?.streams ?? 0;
  if (lastUp < firstDown)
    return `B is faster for up to ${lastUp} ${streamsWord(lastUp)} and ${span(down)} slower at ${words(down.map((r) => r.streams))}. Pick B for interactive use and keep A for the agent fleet.`;
  const lastDown = down.at(-1)?.streams ?? 0;
  const firstUp = up[0]?.streams ?? 0;
  if (lastDown < firstUp)
    return `B is slower for up to ${lastDown} ${streamsWord(lastDown)} and ${span(up)} faster at ${words(up.map((r) => r.streams))}. Keep A for interactive use and pick B for the agent fleet.`;
  return `Mixed: B is faster at ${words(up.map((r) => r.streams))} streams and slower at ${words(down.map((r) => r.streams))}.`;
}
