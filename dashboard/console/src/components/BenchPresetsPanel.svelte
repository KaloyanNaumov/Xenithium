<script lang="ts">
  /**
   * The Presets tab: the benchmark presets as a list, the chosen one's description beside it, and an editor in its
   * place to make, change or copy one. Built-in presets are copied, never changed.
   */
  import { errorText } from '../lib/api/http.ts';
  import type { BenchPreset, SimpleBenchSpec } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import {
    isScenarioSpec,
    presetSpec,
    specText,
    toPresetDraft,
    type PresetDraft,
  } from '../lib/logic/benchspec.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';
  import type { BenchmarksState } from '../screens/benchmarks.svelte.ts';
  import Alert from './Alert.svelte';
  import BenchEditor from './BenchEditor.svelte';
  import Dialog from './Dialog.svelte';
  import Icon from './Icon.svelte';

  let { s }: { s: BenchmarksState } = $props();
  const app = getApp();

  /** The preset being edited (null with a draft: a new one), or nothing while the description is shown */
  let editing = $state<BenchPreset | null>(null);
  let draft = $state<PresetDraft | null>(null);
  let deleting = $state(false);
  let showAll = $state(false);
  let error = $state<string | null>(null);
  let busy = $state(false);

  const maxContext = $derived(app.models.find((m) => m.id === s.modelId)?.max_context_tokens ?? null);
  const builtin = $derived(s.benchPresets.filter((p) => p.source === 'builtin'));
  const mine = $derived(s.benchPresets.filter((p) => p.source === 'user'));
  const chosen = $derived(s.chosenPreset);
  /** What the simple form shows while a scenario preset is edited: the first built-in one's fields. */
  const simpleBase = $derived(
    s.benchPresets.map((p) => p.spec).find((spec): spec is SimpleBenchSpec => !isScenarioSpec(spec)),
  );
  const corpusName = (id: string) => s.options?.corpora.find((c) => c.id === id)?.name ?? id;

  function startEditing(from: BenchPreset | null, how: 'new' | 'edit' | 'copy'): void {
    const base = from ?? chosen ?? s.benchPresets[0];
    if (!base || !simpleBase) return;
    editing = how === 'edit' ? base : null;
    draft = toPresetDraft(
      how === 'new' ? '' : how === 'copy' ? `${base.name} (copy)` : base.name,
      base.spec,
      simpleBase,
    );
    error = null;
    showAll = false;
  }

  function stopEditing(): void {
    draft = null;
    editing = null;
    error = null;
  }

  async function save(): Promise<void> {
    if (!draft || !s.options) return;
    showAll = true;
    const spec = presetSpec(draft, maxContext, s.options.scenarios);
    if (!spec) return;
    busy = true;
    error = null;
    try {
      const name = (draft.form === 'simple' ? draft.simple : draft.scenarios).name.trim();
      await s.savePreset(editing, name, spec);
      stopEditing();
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
      await s.removePreset(chosen);
      deleting = false;
    } catch (e) {
      error = errorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<div class="cols">
  <section class="card list" aria-label="Benchmark presets">
    <div class="row tools">
      <button type="button" class="btn" disabled={!simpleBase} onclick={() => startEditing(null, 'new')}>
        <Icon name="plus" />New benchmark preset
      </button>
    </div>
    {#each [{ title: 'Built in', items: builtin }, { title: 'Yours', items: mine }] as group (group.title)}
      <h2 class="list-head">{group.title}</h2>
      {#each group.items as p (p.id)}
        <button
          type="button"
          class="list-row"
          aria-current={p.id === s.chosenPresetId}
          disabled={draft !== null}
          onclick={() => (s.chosenPresetId = p.id)}
        >
          <span>{p.name}</span>
          <span class="num tag">
            {p.minutes === null ? '' : f.estimate(f.duration(p.minutes * 60))}
          </span>
        </button>
      {:else}
        <p class="lbl none">None yet. New benchmark preset makes one.</p>
      {/each}
    {/each}
  </section>

  {#if draft && s.options && s.modelId}
    <section class="card detail" aria-label={editing ? 'Edit benchmark preset' : 'New benchmark preset'}>
      <h2>{editing ? `Edit "${editing.name}"` : 'New benchmark preset'}</h2>
      {#if error}<Alert level="error" title="Not saved" text={error} />{/if}
      <BenchEditor bind:draft options={s.options} modelId={s.modelId} {maxContext} {showAll} />
      <div class="row end">
        <button type="button" class="btn" onclick={stopEditing}>Cancel</button>
        <button type="button" class="btn primary" disabled={busy} onclick={save}>
          Save benchmark preset
        </button>
      </div>
    </section>
  {:else if chosen}
    <section class="card detail" aria-label={chosen.name}>
      <div class="spread">
        <h2>{chosen.name}</h2>
        <span class="badge">{chosen.source === 'builtin' ? 'Built in' : 'Yours'}</span>
      </div>
      <dl class="facts">
        <dt>Measures</dt>
        <dd>{specText(chosen.spec)}</dd>
        <dt>Corpus</dt>
        <dd>{corpusName(chosen.spec.corpus_id)}</dd>
        <dt>Takes</dt>
        <dd class="num">
          {chosen.minutes === null ? 'not estimated' : f.estimate(f.duration(chosen.minutes * 60))}{chosen
            .unestimated.length > 0
            ? ` and the time of ${chosen.unestimated.join(', ')} (not estimated)`
            : ''}
        </dd>
      </dl>
      {#if chosen.cannot_run}
        <Alert level="error" title="Cannot run on {s.modelId}" text={chosen.cannot_run} />
      {/if}
      {#if error}<Alert level="error" title="Not deleted" text={error} />{/if}
      <div class="row">
        <a class="btn primary" href={href('benchmarks', s.modelId, { tab: 'run' })}>
          <Icon name="play" />Run with it
        </a>
        {#if chosen.source === 'user'}
          <button type="button" class="btn" onclick={() => startEditing(chosen, 'edit')}>Edit</button>
          <button type="button" class="btn" onclick={() => startEditing(chosen, 'copy')}>Copy</button>
          <button type="button" class="btn danger" onclick={() => (deleting = true)}>Delete</button>
        {:else}
          <button type="button" class="btn" onclick={() => startEditing(chosen, 'copy')}>
            Copy and edit
          </button>
        {/if}
      </div>
    </section>
  {/if}
</div>

{#if deleting && chosen}
  <Dialog title={`Delete "${chosen.name}"?`} onclose={() => (deleting = false)}>
    <p>Runs made with it keep their results and say how they were measured.</p>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (deleting = false)}>Cancel</button>
      <button type="button" class="btn danger" disabled={busy} onclick={remove}>Delete</button>
    {/snippet}
  </Dialog>
{/if}

<style>
  .cols {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: flex-start;
  }
  .list {
    flex: 0 0 300px;
    padding: 6px 0;
    display: flex;
    flex-direction: column;
  }
  .tools {
    padding: 8px 12px 2px;
  }
  .none {
    padding: 4px 14px 8px;
  }
  .tag {
    font-size: 12px;
    white-space: nowrap;
  }
  .detail {
    flex: 999 1 520px;
    min-width: 0;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .facts {
    display: grid;
    grid-template-columns: max-content 1fr;
    gap: 6px 16px;
    margin: 0;
    font-size: 13.5px;
  }
  .facts dt {
    color: var(--muted);
  }
  .facts dd {
    margin: 0;
  }
  .end {
    justify-content: flex-end;
  }
  @media (max-width: 800px) {
    .list {
      flex-basis: 100%;
    }
  }
</style>
