<script lang="ts">
  /** A baseline against one candidate that differs in one dimension, ending in a verdict. */
  import Alert from '../components/Alert.svelte';
  import Dialog from '../components/Dialog.svelte';
  import LabTabs from '../components/LabTabs.svelte';
  import NameDialog from '../components/NameDialog.svelte';
  import PageHead from '../components/PageHead.svelte';
  import Tile from '../components/Tile.svelte';
  import { token } from '../design/tokens.gen.ts';
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { LabExperiment, LabOptions } from '../lib/api/types.ts';
  import AcceptanceBars from '../lib/charts/AcceptanceBars.svelte';
  import ChartCard from '../lib/charts/ChartCard.svelte';
  import FloorBar from '../lib/charts/FloorBar.svelte';
  import TimeChart from '../lib/charts/TimeChart.svelte';
  import * as f from '../lib/format/format.ts';
  import { relative } from '../lib/format/format.ts';
  import { getApp } from '../lib/state/app.svelte.ts';

  const app = getApp();
  let list = $state.raw<LabExperiment[]>([]);
  let options = $state.raw<LabOptions | null>(null);
  let selectedId = $state<string | null>(null);
  let loaded = $state(false);
  let error = $state<string | null>(null);
  let notice = $state.raw<{ level: 'ok' | 'error'; title: string; text: string } | null>(null);
  let dialog = $state<'new' | 'preset' | 'diff' | 'discard' | null>(null);
  let busy = $state(false);
  let seen = '';

  // the new experiment
  let key = $state('');
  let baseline = $state('');
  let candidate = $state('');
  let corpus = $state('');

  const modelId = $derived(app.modelId);
  const e = $derived(list.find((x) => x.id === selectedId) ?? list[0] ?? null);
  const progress = $derived(
    app.lab && (app.lab.state === 'running' || app.lab.state === 'queued') ? app.lab : null,
  );

  async function load(id: string): Promise<void> {
    try {
      const [experiments, o] = await Promise.all([api.lab.list(id), api.lab.options(id)]);
      if (id !== modelId) return;
      list = experiments;
      options = o;
      error = null;
      loaded = true;
    } catch (err) {
      error = errorText(err);
    }
  }

  $effect(() => {
    if (modelId) void load(modelId);
  });
  $effect(() => {
    const p = app.lab;
    if (p?.state !== 'done' || p.experiment_id === seen || !modelId) return;
    seen = p.experiment_id;
    void load(modelId).then(() => (selectedId = p.experiment_id));
  });

  const contexts = $derived(e?.by_context ?? null);
  const series = $derived(
    e && contexts
      ? [
          {
            label: `${e.baseline}, now`,
            values: contexts.baseline_tok_s,
            colour: token['data-weights-prompts'],
            points: true,
            direct: `${e.baseline}, now`,
          },
          {
            label: e.candidate,
            values: contexts.candidate_tok_s,
            colour: token['data-decode-model'],
            points: true,
            direct: e.candidate,
          },
        ]
      : [],
  );
  const badge = $derived.by(() => {
    const v = e?.verdict;
    if (!v) return null;
    if (v.exactness === 'identical')
      return {
        cls: 'ok',
        text: v.prompts_verified
          ? `✓ Output identical: verified on ${f.plural(v.prompts_verified, 'prompt')}`
          : '✓ Output identical',
      };
    return v.exactness === 'within_limits'
      ? { cls: 'warning', text: '! changes output, within the limits' }
      : { cls: 'error', text: '× changes output, over the limits' };
  });
  const dim = $derived(options?.dimensions.find((d) => d.key === key) ?? null);

  function openNew(): void {
    const d = options?.dimensions[0];
    key = key || (d?.key ?? '');
    corpus = corpus || (options?.corpora[0]?.id ?? '');
    pickDimension();
    dialog = 'new';
  }

  async function pickDimension(): Promise<void> {
    const d = options?.dimensions.find((x) => x.key === key);
    if (!d || !modelId) return;
    await app.draft.open(modelId);
    const now = app.draft.saved?.values[key] ?? app.draft.get(key);
    baseline = d.values.includes(now) ? now : (d.values[0] ?? '');
    candidate = d.values.find((v) => v !== baseline) ?? '';
  }

  async function start(): Promise<void> {
    if (!modelId) return;
    busy = true;
    notice = null;
    dialog = null;
    try {
      await api.lab.start({ model_id: modelId, key, baseline, candidate, corpus_id: corpus });
    } catch (err) {
      notice = { level: 'error', title: 'Experiment not started', text: errorText(err) };
    } finally {
      busy = false;
    }
  }

  /** Opens Configure with the candidate staged. Nothing is written before Save there. */
  async function apply(): Promise<void> {
    if (!e) return;
    await app.draft.open(e.model_id);
    if (app.draft.error) {
      notice = { level: 'error', title: 'Not staged', text: app.draft.error };
      return;
    }
    app.draft.set(e.key, e.candidate);
    app.router.go('configure', e.model_id, { setting: e.key });
  }

  async function saveAsPreset(name: string): Promise<string | null> {
    if (!e) return null;
    const x = e;
    try {
      const saved = await api.settings.get(x.model_id);
      const model = app.models.find((m) => m.id === x.model_id);
      const gpu = app.machine?.cards[0];
      await api.presets.create(
        x.model_id,
        {
          format: 'xenithium.preset/1',
          name,
          model: { id: x.model_id, arch: model?.arch ?? null, weights_id: model?.weights_id ?? null },
          machine: gpu ? { cards: model?.cards ?? 1, gpu: gpu.name.replace(/^Intel /, '') } : null,
          engine: app.machine?.engine ?? null,
          settings: { ...saved.values, [x.key]: x.candidate },
        },
        false,
      );
      notice = { level: 'ok', title: `Saved as preset "${name}"`, text: 'Find it on Presets, under Yours.' };
      return null;
    } catch (err) {
      return errorText(err);
    }
  }

  async function discard(): Promise<void> {
    if (!e || !modelId) return;
    dialog = null;
    try {
      await api.lab.remove(e.id);
      selectedId = null;
      await load(modelId);
    } catch (err) {
      notice = { level: 'error', title: 'Not discarded', text: errorText(err) };
    }
  }
</script>

<PageHead title="Lab" sub="Change one thing, measure speed and output together, and end with a verdict.">
  {#snippet actions()}
    <button type="button" class="btn primary" disabled={!options || !!progress || busy} onclick={openNew}>
      New experiment
    </button>
  {/snippet}
</PageHead>
<LabTabs on="experiments" />

{#if error}
  <Alert level="error" title="Experiments did not load" text={error}>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => modelId && load(modelId)}>Try again</button>
    {/snippet}
  </Alert>
{/if}
{#if notice}
  <Alert level={notice.level} title={notice.title} text={notice.text} ondismiss={() => (notice = null)} />
{/if}
{#if progress}
  <section class="card pad" aria-label="Experiment in progress">
    <h2>Experiment running</h2>
    <FloorBar value={progress.done / Math.max(1, progress.total)} colour={token['data-decode-model']} />
    <span class="num" role="status">
      {progress.phase || 'Queued'}, {progress.done} of {progress.total}{progress.eta_s === null
        ? ''
        : ` · about ${f.duration(progress.eta_s)} left`}
    </span>
  </section>
{/if}

{#if loaded && !e && !progress}
  <section class="card pad">
    <h2>No experiment yet</h2>
    <p class="sub">
      Pick one setting and a candidate value. Both run on the same prompts, and the result shows speed, memory
      and output together.
    </p>
    <div class="row">
      <button type="button" class="btn primary" disabled={!options} onclick={openNew}>New experiment</button>
    </div>
  </section>
{/if}

{#if e}
  {#if list.length > 1}
    <div class="row" role="group" aria-label="Experiments">
      {#each list as x (x.id)}
        <button
          type="button"
          class="btn small"
          aria-pressed={x.id === e.id}
          onclick={() => (selectedId = x.id)}
        >
          {x.name}: {x.baseline} → {x.candidate}
        </button>
      {/each}
    </div>
  {/if}

  <section class="card facts" aria-label="Experiment">
    <div><span class="lbl">Experiment</span><b class="name">{e.name}</b></div>
    <div>
      <span class="lbl">Baseline</span>
      <span class="mono">{e.key}={e.baseline} <span class="lbl">(now)</span></span>
    </div>
    <div><span class="lbl">Candidate</span><span class="mono">{e.key}={e.candidate}</span></div>
    {#if e.reference}
      <div><span class="lbl">Output reference</span><span class="mono">{e.key}={e.reference}</span></div>
    {/if}
    <div><span class="lbl">Corpus</span><span>{e.corpus}</span></div>
    {#if e.state === 'done'}
      <span class="badge ok end">✓ Finished{e.minutes === null ? '' : ` in ${e.minutes} min`}</span>
    {:else if e.state === 'failed'}
      <span class="badge error end">× Failed</span>
    {:else}
      <span class="badge end">{e.state}</span>
    {/if}
  </section>

  {#if e.verdict}
    <section class="card verdict" aria-label="Verdict">
      <div class="row">
        <span class="lbl bold">Verdict</span>
        {#if badge}<span class={['badge', badge.cls]}>{badge.text}</span>{/if}
      </div>
      <h2>{e.verdict.title}</h2>
      <div class="tiles">
        {#each e.verdict.headline as h (h.label)}
          <Tile frame={false} label={h.label} value={h.value} sub={h.note} />
        {/each}
      </div>
      <p>{e.verdict.text}</p>
      <div class="row">
        <button type="button" class="btn primary" onclick={apply}>Apply to settings</button>
        <button type="button" class="btn" onclick={() => (dialog = 'preset')}>Save as preset</button>
        {#if e.diverged.length > 0}
          <button type="button" class="btn" onclick={() => (dialog = 'diff')}>
            See the {e.diverged.length === 1 ? 'changed test' : `${e.diverged.length} changed tests`}
          </button>
        {/if}
        <button type="button" class="btn quiet" onclick={() => (dialog = 'discard')}>Discard</button>
      </div>
    </section>
  {/if}

  <div class="pair">
    {#if contexts}
      <ChartCard
        title="Per stream, tok/s, by context length"
        note={contexts.note}
        columns={['Context', ...series.map((x) => x.label)]}
        rows={contexts.contexts_tokens.map((n, i) => [
          f.contextK(n),
          ...series.map((x) => f.int(x.values[i])),
        ])}
      >
        {#snippet legend()}
          <span class="legend lbl">
            {#each series as x (x.label)}<span>
                <i class="sw line" style:background={x.colour}></i>{x.label}
              </span>{/each}
          </span>
        {/snippet}
        {#key e.id}
          <TimeChart
            x={contexts.contexts_tokens.map((_, i) => i)}
            {series}
            ordinal
            height={230}
            ariaLabel="Per-stream decode speed by context length, {e.baseline} against {e.candidate}"
            formatY={(n) => f.tokPerSec(n)}
            formatX={(i) => f.contextK(contexts.contexts_tokens[i] ?? 0)}
          />
        {/key}
      </ChartCard>
    {/if}
    {#if e.acceptance}
      {@const a = e.acceptance}
      <ChartCard
        title="Acceptance by draft position, %"
        columns={['Position', 'Baseline', 'Candidate']}
        rows={a.positions.map((p, i) => [
          String(p),
          a.baseline[i] == null ? 'not drafted' : f.percent(a.baseline[i]),
          a.candidate[i] == null ? 'not drafted' : f.percent(a.candidate[i]),
        ])}
      >
        {#snippet legend()}
          <span class="legend lbl">
            <span><i class="sw" style:background={token['data-other']}></i>baseline</span>
            <span><i class="sw" style:background={token['data-weights-prompts']}></i>candidate</span>
          </span>
        {/snippet}
        <AcceptanceBars {...a} ariaLabel="Chance that the draft at each position is accepted" />
      </ChartCard>
    {/if}
    <div class="stack">
      {#if e.step}
        {@const st = e.step}
        {@const rows = [
          [
            'Tokens per step',
            st.baseline_tokens_per_step,
            st.candidate_tokens_per_step,
            (n: number) => f.fixed(n, 2),
          ],
          ['Step time', st.baseline_ms, st.candidate_ms, (n: number) => f.ms(n)],
          [
            'Decode, per stream',
            (st.baseline_tokens_per_step / st.baseline_ms) * 1000,
            (st.candidate_tokens_per_step / st.candidate_ms) * 1000,
            (n: number) => f.tokPerSec(n),
          ],
        ] as [string, number, number, (n: number) => string][]}
        <section class="card inner">
          <div class="inset"><h2>Tokens per step and step time</h2></div>
          <table class="t">
            <thead>
              <tr>
                <th>Measure</th><th class="r">Baseline</th><th class="r">Candidate</th><th class="r">
                  Change
                </th>
              </tr>
            </thead>
            <tbody>
              {#each rows as [name, x, y, fmt] (name)}
                <tr>
                  <td>{name}</td>
                  <td class="r">{fmt(x)}</td>
                  <td class="r"><b>{fmt(y)}</b></td>
                  <td class="r">{f.change(relative(x, y))}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </section>
      {/if}
      {#if e.quality.length > 0}
        <section class="card inner">
          <div class="inset"><h2>Output quality</h2></div>
          <div class="scroll-x">
            <table class="t">
              <thead>
                <tr>
                  <th>Measure</th>
                  <th class="r">{e.reference ?? 'reference'}</th>
                  <th class="r">{e.baseline}, now</th>
                  <th class="r">{e.candidate}</th>
                  <th>Limit</th>
                </tr>
              </thead>
              <tbody>
                {#each e.quality as q (q.measure)}
                  <tr>
                    <td>{q.measure}</td>
                    <td class="r">{q.reference}</td>
                    <td class="r">{q.baseline}</td>
                    <td class="r"><b>{q.candidate}</b></td>
                    <td>
                      {#if q.limit}
                        <span
                          class={['bold', { ok: 't-ok', warn: 't-warning', error: 't-error' }[q.limit.level]]}
                        >
                          <span aria-hidden="true">{{ ok: '✓', warn: '!', error: '×' }[q.limit.level]}</span>
                          <span class="vh">
                            {{ ok: 'within', warn: 'warning', error: 'over' }[q.limit.level]}
                          </span>
                        </span>
                        <span class="t-muted">{q.limit.text}</span>
                      {/if}
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        </section>
      {/if}
    </div>
  </div>
{/if}

{#if dialog === 'new' && options}
  <Dialog title="New experiment" onclose={() => (dialog = null)}>
    <label class="field">
      What changes
      <select class="inp" bind:value={key} onchange={pickDimension}>
        {#each options.dimensions as d (d.key)}<option value={d.key}>{d.name}</option>{/each}
      </select>
      {#if key}<span class="mono lbl">{key}</span>{/if}
    </label>
    <div class="two">
      <label class="field">
        Baseline
        <select class="inp" bind:value={baseline}>
          {#each dim?.values ?? [] as v (v)}<option value={v}>{v}</option>{/each}
        </select>
      </label>
      <label class="field">
        Candidate
        <select class="inp" bind:value={candidate}>
          {#each (dim?.values ?? []).filter((v) => v !== baseline) as v (v)}<option value={v}>
              {v}
            </option>{/each}
        </select>
      </label>
    </div>
    <label class="field">
      Corpus
      <select class="inp" bind:value={corpus}>
        {#each options.corpora as c (c.id)}<option value={c.id}>{c.name}</option>{/each}
      </select>
    </label>
    <p class="lbl">
      Both sides run on the same prompts with the same seed. Everything else stays at the saved settings{dim?.reference
        ? `, and output is compared against ${dim.reference}`
        : ''}.
    </p>
    {#if app.live}
      <Alert
        level="warning"
        title="The experiment takes the cards"
        text="Serving stops while it runs, and starts again afterwards. Replies in flight finish first."
      />
    {/if}
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (dialog = null)}>Cancel</button>
      <button
        type="button"
        class="btn primary"
        disabled={busy || candidate === '' || candidate === baseline || corpus === ''}
        onclick={start}
      >
        Run experiment
      </button>
    {/snippet}
  </Dialog>
{:else if dialog === 'preset' && e}
  <NameDialog
    title="Save as preset"
    label="Preset name"
    initial="{e.name} {e.candidate}"
    hint="The saved settings with {e.key}={e.candidate}."
    action="Save as preset"
    onsubmit={saveAsPreset}
    onclose={() => (dialog = null)}
  />
{:else if dialog === 'diff' && e}
  <Dialog title="What changed" width={900} onclose={() => (dialog = null)}>
    {#each e.diverged as d (d.prompt)}
      <div class="stack">
        <p class="prompt">{d.prompt}</p>
        <div class="two">
          <div>
            <span class="lbl">{e.baseline}, now</span>
            <pre class="mono">{d.baseline}</pre>
          </div>
          <div>
            <span class="lbl">{e.candidate}</span>
            <pre class="mono">{d.candidate}</pre>
          </div>
        </div>
      </div>
    {/each}
    {#snippet actions()}
      <button type="button" class="btn primary" onclick={() => (dialog = null)}>Close</button>
    {/snippet}
  </Dialog>
{:else if dialog === 'discard' && e}
  <Dialog title="Discard this experiment?" onclose={() => (dialog = null)}>
    <p>Its measurements are deleted. Settings and presets do not change.</p>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (dialog = null)}>Keep</button>
      <button type="button" class="btn danger" onclick={discard}>Discard</button>
    {/snippet}
  </Dialog>
{/if}

<style>
  .facts {
    padding: 16px 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 14px 28px;
    align-items: center;
  }
  .facts > div {
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-size: 13.5px;
  }
  .name {
    font-size: 16px;
  }
  .end {
    margin-left: auto;
  }
  .verdict {
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    border-color: var(--ink);
  }
  .verdict h2 {
    font-size: 24px;
    font-weight: 720;
    font-stretch: 112%;
    letter-spacing: -0.01em;
    max-width: 30ch;
  }
  .verdict p {
    font-size: 13.5px;
    max-width: 78ch;
  }
  .bold {
    font-weight: 650;
  }
  .tiles {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(200px, 100%), 1fr));
    gap: 12px;
  }
  .pair {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr));
    gap: 12px;
    align-items: start;
  }
  .inner {
    padding: 12px 6px 6px;
  }
  .inset {
    padding: 0 10px 6px;
  }
  .two {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr));
    gap: 12px;
  }
  .prompt {
    font-family: var(--serif);
    font-size: 15px;
  }
  pre {
    margin: 4px 0 0;
    padding: 10px 12px;
    background: var(--fill-inset);
    border-radius: 8px;
    font-size: 12.5px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
</style>
