<script lang="ts">
  /** Run a benchmark: which settings, and which benchmark preset. Presets are made and edited here too. */
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { BenchPreset, SimpleBenchSpec } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import {
    cannotRun,
    isScenarioSpec,
    presetSpec,
    specText,
    toPresetDraft,
    type PresetDraft,
  } from '../lib/logic/benchspec.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import type { BenchmarksState } from '../screens/benchmarks.svelte.ts';
  import Alert from './Alert.svelte';
  import BenchEditor from './BenchEditor.svelte';
  import Dialog from './Dialog.svelte';

  let { s, onclose }: { s: BenchmarksState; onclose: () => void } = $props();
  const app = getApp();
  const id = $props.id();

  let settings = $state('');
  // Opens on the quick benchmark; from then on the choice is the person's.
  // svelte-ignore state_referenced_locally
  let chosenId = $state(s.benchPresets[0]?.id ?? '');
  let view = $state<'run' | 'edit' | 'delete'>('run');
  let editing = $state<BenchPreset | null>(null);
  let draft = $state<PresetDraft | null>(null);
  let showAll = $state(false);
  let error = $state<string | null>(null);
  let busy = $state(false);

  const model = $derived(app.models.find((m) => m.id === s.modelId) ?? null);
  const maxContext = $derived(model?.max_context_tokens ?? null);
  const builtin = $derived(s.benchPresets.filter((p) => p.source === 'builtin'));
  const mine = $derived(s.benchPresets.filter((p) => p.source === 'user'));
  const chosen = $derived(s.benchPresets.find((p) => p.id === chosenId) ?? null);
  // The console says why a preset cannot run on this model; a simple spec is also checked here, as it is typed.
  const why = $derived(
    chosen ? (chosen.cannot_run ?? cannotRun(chosen.spec, maxContext)) : 'Choose a benchmark preset.',
  );
  const corpusName = (cid: string) => s.options?.corpora.find((c) => c.id === cid)?.name ?? cid;
  /** What the simple form shows while a scenario preset is edited: the first built-in one's fields. */
  const simpleBase = $derived(
    s.benchPresets.map((p) => p.spec).find((spec): spec is SimpleBenchSpec => !isScenarioSpec(spec)),
  );

  // More streams than slots would queue, and measure the queue. The console counts a preset's streams: the simple
  // form's stream counts, or what each chosen scenario keeps in flight at once.
  const slots = $derived(s.slotsWith(settings === '' ? null : settings));
  const most = $derived(chosen?.peak_streams ?? 0);

  function create(): void {
    const base = chosen ?? s.benchPresets[0];
    if (!base || !simpleBase) return;
    editing = null;
    draft = toPresetDraft('', base.spec, simpleBase);
    open();
  }

  function edit(p: BenchPreset, copy: boolean): void {
    if (!simpleBase) return;
    editing = copy ? null : p;
    draft = toPresetDraft(copy ? `${p.name} (copy)` : p.name, p.spec, simpleBase);
    open();
  }

  function open(): void {
    error = null;
    showAll = false;
    view = 'edit';
  }

  async function save(): Promise<void> {
    if (!draft || !s.modelId || !s.options) return;
    showAll = true;
    const spec = presetSpec(draft, maxContext, s.options.scenarios);
    if (!spec) return;
    busy = true;
    error = null;
    try {
      const name = (draft.form === 'simple' ? draft.simple : draft.scenarios).name.trim();
      const saved = editing
        ? await api.bench.updatePreset(editing.id, name, spec)
        : await api.bench.createPreset(name, spec);
      await s.loadBenchPresets();
      chosenId = saved.id;
      view = 'run';
    } catch (e) {
      error = errorText(e);
    } finally {
      busy = false;
    }
  }

  async function remove(): Promise<void> {
    if (!chosen) return;
    busy = true;
    error = null;
    try {
      await api.bench.removePreset(chosen.id);
      await s.loadBenchPresets();
      chosenId = s.benchPresets[0]?.id ?? '';
      view = 'run';
    } catch (e) {
      error = errorText(e);
    } finally {
      busy = false;
    }
  }

  function run(): void {
    if (!chosen || why) return;
    onclose();
    void s.start(settings === '' ? null : settings, chosen.id);
  }

  /** Escape leaves the editor first, then the dialog. */
  function close(): void {
    if (view === 'run') onclose();
    else view = 'run';
  }
</script>

{#snippet choice(p: BenchPreset)}
  <label class={['choice', p.id === chosenId && 'on']}>
    <input type="radio" name="{id}-bench" value={p.id} bind:group={chosenId} />
    <span>
      <b>{p.name}</b>
      <span class="lbl num">
        {corpusName(p.spec.corpus_id)} · {specText(p.spec)}
      </span>
    </span>
    <span class="lbl num time">
      {p.minutes === null ? '' : f.estimate(f.duration(p.minutes * 60))}{p.unestimated.length > 0
        ? ' or more'
        : ''}
    </span>
  </label>
{/snippet}

<Dialog
  title={view === 'run'
    ? 'Run a benchmark'
    : view === 'delete'
      ? `Delete "${chosen?.name ?? ''}"?`
      : editing
        ? 'Edit benchmark preset'
        : 'New benchmark preset'}
  onclose={close}
  width={view === 'edit' ? 820 : 620}
>
  {#if error}<Alert level="error" title="Not saved" text={error} />{/if}

  {#if view === 'run'}
    <label class="field">
      Settings
      <select class="inp" bind:value={settings}>
        <option value="">Current settings</option>
        {#each s.presets.filter((p) => !p.hidden && !p.foreign_model) as p (p.id)}
          <option value={p.id}>{p.name}</option>
        {/each}
      </select>
      <span>How the server runs.</span>
    </label>
    <fieldset>
      <legend class="lbl">Benchmark preset: what is measured</legend>
      {#each builtin as p (p.id)}{@render choice(p)}{/each}
      {#if mine.length > 0}<p class="list-head yours">Yours</p>{/if}
      {#each mine as p (p.id)}{@render choice(p)}{/each}
    </fieldset>
    <div class="row">
      <button type="button" class="btn small" onclick={create}>New benchmark preset</button>
      {#if chosen?.source === 'user'}
        <button type="button" class="btn small" onclick={() => chosen && edit(chosen, false)}>Edit</button>
        <button type="button" class="btn small" onclick={() => chosen && edit(chosen, true)}>Copy</button>
        <button type="button" class="btn small danger" onclick={() => (view = 'delete')}>Delete</button>
      {:else if chosen}
        <button type="button" class="btn small" onclick={() => chosen && edit(chosen, true)}>
          Copy and edit
        </button>
      {/if}
    </div>
    {#if chosen && why}
      <Alert level="error" title="Cannot run on {s.modelId}" text={why} />
    {:else if chosen && slots !== null && most > slots}
      <Alert
        level="warning"
        title="{f.plural(most, 'stream')}, {f.plural(slots, 'slot')}"
        text="These settings serve {f.plural(
          slots,
          'stream',
        )} at once, so more than that wait in the queue and the result measures the queue."
      />
    {/if}
    {#if app.live && s.modelId === app.modelId}
      <Alert
        level="warning"
        title="The benchmark takes the cards"
        text="Serving stops while it runs, and starts again afterwards. Replies in flight finish first."
      />
    {/if}
  {:else if view === 'edit' && draft && s.options && s.modelId}
    <BenchEditor bind:draft options={s.options} modelId={s.modelId} {maxContext} {showAll} />
  {:else if view === 'delete'}
    <p>Runs made with it keep their results and say how they were measured.</p>
  {/if}

  {#snippet actions()}
    {#if view === 'run'}
      <button type="button" class="btn" onclick={onclose}>Cancel</button>
      <button
        type="button"
        class="btn primary"
        disabled={s.busy || !chosen || why !== null}
        title={why}
        onclick={run}
      >
        Run benchmark
      </button>
    {:else if view === 'edit'}
      <button type="button" class="btn" onclick={close}>Back</button>
      <button type="button" class="btn primary" disabled={busy} onclick={save}>Save benchmark preset</button>
    {:else}
      <button type="button" class="btn" onclick={close}>Cancel</button>
      <button type="button" class="btn danger" disabled={busy} onclick={remove}>Delete</button>
    {/if}
  {/snippet}
</Dialog>

<style>
  fieldset {
    border: 0;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  legend {
    padding: 0 0 4px;
  }
  .yours {
    padding: 8px 0 0;
  }
  .choice {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 9px 12px;
    border: 1px solid var(--line-rule);
    border-radius: 8px;
    cursor: pointer;
    font-size: 13.5px;
  }
  .choice.on {
    border-color: var(--ink);
  }
  .choice > span:nth-child(2) {
    flex: 1;
    min-width: 0;
  }
  .choice b {
    display: block;
  }
  .time {
    white-space: nowrap;
  }
</style>
