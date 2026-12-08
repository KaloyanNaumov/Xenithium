<script lang="ts">
  /** A run is a preset, a corpus and a machine. Runs only compare fairly when the last two match. */
  import Alert from '../components/Alert.svelte';
  import BenchPresetsPanel from '../components/BenchPresetsPanel.svelte';
  import BenchRunPanel from '../components/BenchRunPanel.svelte';
  import FilePick from '../components/FilePick.svelte';
  import Icon from '../components/Icon.svelte';
  import ModelPicker from '../components/ModelPicker.svelte';
  import PageHead from '../components/PageHead.svelte';
  import ViewTabs from '../components/ViewTabs.svelte';
  import { token } from '../design/tokens.gen.ts';
  import * as api from '../lib/api/console.ts';
  import type { BenchRun } from '../lib/api/types.ts';
  import ChartCard from '../lib/charts/ChartCard.svelte';
  import DeltaBars from '../lib/charts/DeltaBars.svelte';
  import FloorBar from '../lib/charts/FloorBar.svelte';
  import TimeChart, { type Series } from '../lib/charts/TimeChart.svelte';
  import * as f from '../lib/format/format.ts';
  import { cardsOf, compare, howText } from '../lib/logic/bench.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';
  import { BenchmarksState, MOST } from './benchmarks.svelte.ts';

  const app = getApp();
  const s = new BenchmarksState(app);

  /** The screen's three views, in the address as ?tab= so a link or a reload opens the same one. */
  const TABS = [
    { id: 'results', name: 'Results' },
    { id: 'run', name: 'Run' },
    { id: 'presets', name: 'Presets' },
  ] as const;
  type Tab = (typeof TABS)[number]['id'];
  const tab = $derived<Tab>(TABS.find((t) => t.id === app.router.route.query.get('tab'))?.id ?? 'results');
  const tabHref = (t: Tab) => href('benchmarks', s.modelId, t === 'results' ? undefined : { tab: t });

  const wanted = $derived(app.router.route.arg ?? app.modelId);
  const askedRuns = $derived(
    (app.router.route.query.get('runs') ?? '')
      .split(',')
      .map(Number)
      .filter((n) => n > 0),
  );

  $effect(() => {
    if (wanted) void s.load(wanted, askedRuns);
  });
  // A finished run joins the list.
  $effect(() => {
    if (app.bench?.state === 'done' && s.modelId) void s.load(s.modelId, []);
  });

  const progress = $derived(
    app.bench && (app.bench.state === 'running' || app.bench.state === 'queued') ? app.bench : null,
  );
  const c = $derived(s.comparison);
  const LETTERS = ['A', 'B', 'C', 'D'];
  // The categorical order: teal, indigo, magenta, slate.
  const COLOURS = [
    token['data-weights-prompts'],
    token['data-decode-model'],
    token['data-kv-cache'],
    token['data-other'],
  ];

  const letter = (run: BenchRun | null) => LETTERS[run ? s.compared.indexOf(run) : 0] ?? '';
  const bLetter = $derived(letter(s.b));

  /** A short name for a run inside a comparison: what its settings do differently, or its preset. */
  function nick(run: BenchRun): string {
    if (run === s.a || !s.a) return run.preset ?? run.name;
    const d = compare(s.a, run).settings;
    const tail = /·\s*(.+)$/.exec(run.name)?.[1];
    return tail ?? (d.length === 1 ? `${d[0]?.key} ${d[0]?.b}` : (run.preset ?? run.name));
  }

  const counts = $derived(
    [...new Set(s.compared.flatMap((r) => r.results.streams.map((x) => x.streams)))].sort((x, y) => x - y),
  );
  const positions = $derived(counts.map((_, i) => i));
  const series = $derived<Series[]>(
    s.compared.map((r, i) => ({
      label: `${LETTERS[i]} · ${nick(r)}`,
      values: counts.map((n) => r.results.streams.find((x) => x.streams === n)?.all_tok_s ?? null),
      colour: COLOURS[i] ?? token['data-other'],
      points: true,
      direct: `${LETTERS[i]} · ${nick(r)}`,
      ...(s.a && r !== s.a && !compare(s.a, r).fair ? { dash: [5, 4] } : {}),
    })),
  );
  const shape = $derived(`${s.compared.map((r) => r.id).join()}:${counts.join()}`);
  const most = $derived(Math.max(1, ...s.runs.flatMap((r) => r.results.streams.map((x) => x.streams))));
  const at = (r: BenchRun, n: number) => r.results.streams.find((x) => x.streams === n) ?? null;
  const here = $derived(
    app.machine?.cards[0] && app.models.length > 0
      ? `${app.models.find((m) => m.id === s.modelId)?.cards ?? app.machine.cards.length} × ${app.machine.cards[0].short}`
      : null,
  );
  const heading = $derived(
    c ? `A · run ${c.a.id}${c.a.preset ? ` ${c.a.preset}` : ''} vs ${bLetter} · run ${c.b.id}` : '',
  );

  /** How runs were measured is worth a line only when it differs. */
  const measured = $derived(new Set(s.runs.map(howText)).size > 1);
</script>

<PageHead
  title="Benchmarks"
  sub="A run is a preset, a corpus and a machine. Runs only compare fairly when the last two match."
>
  {#snippet actions()}
    {#if tab === 'results'}
      <FilePick label="Import results" disabled={s.busy} onfile={(file) => void s.importFile(file)} />
    {/if}
    <ViewTabs
      label="Benchmarks views"
      views={TABS.map((t) => ({ name: t.name, href: tabHref(t.id), on: t.id === tab }))}
    />
  {/snippet}
</PageHead>

{#if s.error}
  <Alert level="error" title="Runs did not load" text={s.error}>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => wanted && s.load(wanted, askedRuns)}>Try again</button>
    {/snippet}
  </Alert>
{/if}
{#if s.notice}
  <Alert
    level={s.notice.level}
    title={s.notice.title}
    text={s.notice.text}
    ondismiss={() => (s.notice = null)}
  />
{/if}
{#if progress}
  <section class="card pad" aria-label="Benchmark in progress">
    <div class="spread">
      <h2>Run {progress.run_id}</h2>
      <button type="button" class="btn small" onclick={() => s.cancel(progress.run_id)}>Cancel</button>
    </div>
    <FloorBar value={progress.done / Math.max(1, progress.total)} colour={token['data-decode-model']} />
    <span class="num" role="status">
      {progress.phase || 'Queued'}, {progress.done} of {progress.total}{progress.eta_s === null
        ? ''
        : ` · about ${f.duration(progress.eta_s)} left`}
    </span>
  </section>
{/if}

{#if tab === 'run'}
  {#if s.options}<BenchRunPanel {s} busyElsewhere={!!progress} />{/if}
{:else if tab === 'presets'}
  {#if s.options}<BenchPresetsPanel {s} />{/if}
{:else}
  <section class="card runs">
    <div class="spread inset">
      <div class="row">
        <h2>Runs on</h2>
        <ModelPicker models={app.models} value={s.modelId} onpick={(id) => app.router.go('benchmarks', id)} />
      </div>
      <span class="lbl">{s.compared.length} selected for comparison</span>
    </div>
    {#if s.loaded && s.runs.length === 0}
      <div class="inset empty">
        <p class="sub">
          No runs for this model yet. A quick run takes about {s.quick?.minutes ?? 6} minutes.
        </p>
        {#if !progress}<a class="btn primary" href={tabHref('run')}>Run quick benchmark</a>{/if}
      </div>
    {:else}
      <div class="scroll-x">
        <table class="t">
          <thead>
            <tr>
              <th class="tickcol"><span class="vh">Compare</span></th>
              <th>Run</th>
              <th>Settings</th>
              <th>Corpus</th>
              <th>Cards</th>
              <th class="r" title="One request alone: its tokens per second after the first token">
                1 stream, decode tok/s
              </th>
              <th
                class="r"
                title="The server's tokens per second of its decode steps, prompt reading left out"
              >
                {most} streams, decode tok/s
              </th>
              <th
                class="r"
                title="Every token over the wall time: each request's prompt reading and first token included"
              >
                {most} streams, end to end tok/s
              </th>
              <th class="r">Tokens per step</th>
              <th>When</th>
            </tr>
          </thead>
          <tbody>
            {#each s.runs as r (r.id)}
              {@const on = s.picked.includes(r.id)}
              <tr class={{ on }}>
                <td>
                  <input
                    type="checkbox"
                    checked={on}
                    disabled={!on && s.picked.length >= MOST}
                    title={!on && s.picked.length >= MOST ? `At most ${MOST} runs compare at once` : null}
                    aria-label="Compare run {r.id}"
                    onchange={() => s.toggle(r.id)}
                  />
                </td>
                <td><b>{r.id}</b></td>
                <td>
                  {r.name}
                  {#if r.exact}<span class="badge">bit-exact</span>{/if}
                </td>
                <td>
                  {r.corpus.name}
                  {#if measured}<span class="lbl how">{howText(r)}</span>{/if}
                </td>
                <td>
                  {cardsOf(r)}
                  {#if here !== null && cardsOf(r) !== here}<span class="badge warning">
                      ! other cards
                    </span>{/if}
                </td>
                <td class="r">{f.int(at(r, 1)?.per_stream_tok_s)}</td>
                <td class="r">{f.int(at(r, most)?.decode_tok_s)}</td>
                <td class="r">{f.int(at(r, most)?.all_tok_s)}</td>
                <td class="r">{f.fixed(r.results.tokens_per_step, 2)}</td>
                <td class="t-muted">
                  {r.finished_at_ms === null || r.imported ? 'imported' : f.dayClock(r.finished_at_ms)}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      <p class="lbl key">
        Decode: tokens per second while the model writes. End to end: every token over the wall time, so it
        also pays for reading each request's prompt; with long prompts and short replies it sits well below
        decode. A dash: the run did not record it (runs made before the console measured the server's decode
        rate).
      </p>
    {/if}
  </section>

  {#if c && s.a && s.b}
    {@const b = s.b}
    <section class="card compare" aria-label="Comparison">
      <div class="spread top">
        <div class="stack tight">
          <h2 class="big">{heading}</h2>
          {#if s.compared.length > 2}
            <div class="row" role="group" aria-label="Compare with A">
              {#each s.compared.slice(1) as r, i (r.id)}
                <button
                  type="button"
                  class="btn small"
                  aria-pressed={s.b === r}
                  onclick={() => (s.against = i + 1)}
                >
                  {LETTERS[i + 1]} · run {r.id}
                </button>
              {/each}
            </div>
          {/if}
          <div class="row">
            <span class="lbl">What differs:</span>
            {#each c.settings as d (d.key)}
              <span class="badge changed">{d.key} {d.a} → {d.b}</span>
            {/each}
            {#if c.settings.length === 0}
              <span class="lbl">no setting</span>
            {/if}
            <span class="lbl">
              {c.checks.every((x) => x.ok) ? (c.settings.length > 0 ? 'nothing else' : '') : ''}
            </span>
          </div>
        </div>
        <div class="row">
          <button type="button" class="btn primary" disabled={s.busy} onclick={() => s.applySettings(b)}>
            Apply {bLetter}'s settings
          </button>
          <button type="button" class="btn" disabled={s.busy} onclick={() => s.saveAsPreset(b)}>
            Save {bLetter} as preset
          </button>
          <a class="btn" href={api.bench.reportUrl(b.id, s.a.id)} download><Icon name="download" />Report</a>
          <a class="btn" href={api.bench.exportUrl(b.id)} download="run-{b.id}.bench.json">
            <Icon name="download" />JSON
          </a>
        </div>
      </div>
      {#if !c.fair}
        <Alert
          level="warning"
          title={!c.sameCorpus
            ? 'Not comparable: different corpora'
            : !c.sameMachine
              ? 'Not comparable: different machines or models'
              : !c.sameWork
                ? 'Not comparable: different prompt or reply lengths'
                : 'Not comparable: different models'}
          text="Differences are greyed out and the chart is dashed. Neither run is called faster."
        />
      {/if}
      <div class="row fair">
        {#each c.checks as x (x.same + x.differ)}
          <span class={x.ok ? 't-ok' : 't-warning'}>{x.ok ? `✓ ${x.same}` : `! ${x.differ}`}</span>
        {/each}
      </div>
      <div class="two">
        <ChartCard
          plain
          title="End to end tok/s of all streams (prompt reading included), by streams at once"
          columns={['Streams', ...series.map((x) => x.label)]}
          rows={counts.map((n, i) => [String(n), ...series.map((x) => f.int(x.values[i]))])}
        >
          {#snippet legend()}
            <span class="legend lbl">
              {#each series as x (x.label)}<span>
                  <i class="sw line" style:background={x.colour}></i>{x.label}
                </span>{/each}
            </span>
          {/snippet}
          {#key shape}
            <TimeChart
              x={positions}
              {series}
              ordinal
              height={230}
              ariaLabel="All-streams throughput by streams at once. {c.verdict}"
              formatY={(n) => f.tokPerSec(n)}
              formatX={(i) => String(counts[i] ?? '')}
            />
          {/key}
        </ChartCard>
        <div class="stack tight">
          <b class="cap">{bLetter} against A</b>
          <DeltaBars
            rows={c.byStreams.map((x) => ({ label: f.plural(x.streams, 'stream'), change: x.change }))}
            comparable={c.fair}
            ariaLabel="{bLetter} against A, all streams"
          />
          <p class="verdict"><b>Verdict:</b> {c.verdict.replaceAll(/\bB\b/g, bLetter)}</p>
        </div>
      </div>
      <div class="scroll-x">
        <table class="t">
          <thead>
            <tr>
              <th>Measure</th>
              <th class="r">A · {nick(s.a)}</th>
              <th class="r">{bLetter} · {nick(b)}</th>
              <th class="r">{bLetter} vs A</th>
            </tr>
          </thead>
          <tbody>
            {#each c.measures as m (m.label)}
              <tr>
                <td>{m.label}</td>
                <td class="r">{m.a}</td>
                <td class="r">{m.b}</td>
                <td class={['r', c.fair ? 'bold' : 't-muted']}>
                  {f.change(m.change)}{c.fair || m.change === null ? '' : ' (not comparable)'}
                </td>
              </tr>
            {/each}
            <tr>
              <td>Output vs exact</td>
              <td class="r">
                <span class={['badge', !s.a.exact && 'warning']}>
                  {s.a.exact ? 'bit-exact' : '! changes output'}
                </span>
              </td>
              <td class="r">
                <span class={['badge', !b.exact && 'warning']}>
                  {b.exact ? 'bit-exact' : '! changes output'}
                </span>
              </td>
              <td class="r">{f.DASH}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  {:else if s.loaded && s.runs.length > 0}
    <section class="card pad">
      <h2>Compare runs</h2>
      <p class="sub">
        {s.compared.length === 0
          ? 'Tick two runs to compare them.'
          : 'Tick a second run to compare it with this one.'}
        {#if s.runs.length === 1}There is only one run. Run another with one thing changed.{/if}
      </p>
    </section>
  {/if}
{/if}

<style>
  .runs {
    padding: 10px 6px 6px;
  }
  .inset {
    padding: 0 10px 6px;
    align-items: center;
  }
  .empty {
    display: flex;
    flex-direction: column;
    gap: 10px;
    align-items: flex-start;
    padding-top: 6px;
  }
  .how {
    display: block;
  }
  .key {
    padding: 8px 10px 4px;
    max-width: 920px;
  }
  .tickcol {
    width: 30px;
  }
  .compare {
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .top {
    align-items: flex-start;
    gap: 10px;
  }
  .tight {
    gap: 8px;
  }
  .fair {
    gap: 6px 18px;
    font-size: 13.5px;
  }
  .two {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(400px, 100%), 1fr));
    gap: 18px;
    align-items: start;
  }
  .cap {
    font-size: 13.5px;
  }
  .verdict {
    margin-top: 6px;
    font-size: 13.5px;
    max-width: 60ch;
  }
  .bold {
    font-weight: 650;
  }
</style>
