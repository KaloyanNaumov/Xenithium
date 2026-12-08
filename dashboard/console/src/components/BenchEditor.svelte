<script lang="ts">
  /**
   * The fields of a benchmark preset, with what is wrong beside each and a live estimate of the time. Two forms: the
   * simple one (streams, lengths, depths, repeats) and chosen scenarios of the bench with their parameters.
   */
  import { untrack } from 'svelte';
  import * as api from '../lib/api/console.ts';
  import { errorText, isAbort } from '../lib/api/http.ts';
  import type { BenchEstimateAnswer, BenchOptions } from '../lib/api/types.ts';
  import {
    COMMON_DEPTHS,
    COMMON_STREAMS,
    estimateText,
    parseList,
    phases,
    readDraft,
    readScenarioDraft,
    scenarioDraftOf,
    writeCounts,
    writeList,
    writeTokens,
    type PresetDraft,
    type SpecField,
  } from '../lib/logic/benchspec.ts';
  import BenchSteps from './BenchSteps.svelte';

  interface Props {
    draft: PresetDraft;
    options: BenchOptions;
    modelId: string;
    maxContext: number | null;
    /** Errors of fields nobody touched yet stay quiet until Save is pressed */
    showAll: boolean;
  }
  let { draft = $bindable(), options, modelId, maxContext, showAll }: Props = $props();

  let touched = $state<Partial<Record<SpecField, boolean>>>({});
  let answer = $state<BenchEstimateAnswer | null>(null);
  let switching = $state(false);
  let switchError = $state<string | null>(null);

  const simple = $derived(readDraft(draft.simple, maxContext));
  const chosen = $derived(readScenarioDraft(draft.scenarios, options.scenarios));
  const spec = $derived(draft.form === 'simple' ? simple.spec : chosen.spec);
  const depthChoices = $derived(COMMON_DEPTHS.filter((n) => maxContext === null || n <= maxContext));
  const error = (field: SpecField) => (showAll || touched[field] ? simple.errors[field] : undefined);
  /** The form on screen: the name and corpus fields edit its copy. */
  const shown = () => (draft.form === 'simple' ? draft.simple : draft.scenarios);

  // Asks for the time after a rest, for specs that could run.
  $effect(() => {
    const asked = spec;
    if (!asked) {
      untrack(() => (answer = null));
      return;
    }
    const abort = new AbortController();
    const timer = setTimeout(() => {
      api.bench.estimate(modelId, asked, abort.signal).then(
        (r) => (answer = r),
        (e: unknown) => {
          if (!isAbort(e)) answer = null;
        },
      );
    }, 250);
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  });

  function toggle(field: 'streams' | 'depths', n: number): void {
    const now = parseList(draft.simple[field], field === 'depths') ?? [];
    const next = now.includes(n) ? now.filter((x) => x !== n) : [...now, n].sort((a, b) => a - b);
    draft.simple[field] = field === 'streams' ? writeCounts(next) : writeList(next);
    touched[field] = true;
  }
  const has = (field: 'streams' | 'depths', n: number) =>
    (parseList(draft.simple[field], field === 'depths') ?? []).includes(n);

  /** The simple fields as steps, through the console: it knows which scenarios and parameters they run. */
  async function fromSimple(): Promise<string | null> {
    const asked = simple.spec;
    if (!asked) return 'Correct the simple form first: the steps are made from its fields.';
    switching = true;
    try {
      const { steps } = await api.bench.estimate(modelId, asked);
      draft.scenarios = {
        ...scenarioDraftOf(draft.simple, steps),
        name: draft.scenarios.name,
        corpus_id: draft.scenarios.corpus_id,
      };
      return null;
    } catch (e) {
      return errorText(e);
    } finally {
      switching = false;
    }
  }

  /** Name and corpus go along; a first switch to scenarios starts from the simple fields. */
  async function switchTo(form: PresetDraft['form']): Promise<void> {
    if (form === draft.form) return;
    switchError = null;
    const from = shown();
    const to = form === 'simple' ? draft.simple : draft.scenarios;
    to.name = from.name;
    to.corpus_id = from.corpus_id;
    if (form === 'scenarios' && draft.scenarios.steps.length === 0) {
      switchError = await fromSimple();
      if (switchError) return;
    }
    draft.form = form;
  }
</script>

{#snippet wrong(field: SpecField)}
  {#if error(field)}<span class="t-error">× {error(field)}</span>{/if}
{/snippet}

<label class="field">
  Name
  <input
    class="inp"
    maxlength="80"
    bind:value={() => shown().name, (v: string) => (shown().name = v)}
    aria-invalid={!!error('name')}
    onblur={() => (touched.name = true)}
  />
  {@render wrong('name')}
</label>

<div class="group">
  <div class="row" role="group" aria-label="What the preset runs">
    <button
      type="button"
      class="btn small"
      aria-pressed={draft.form === 'simple'}
      disabled={switching}
      onclick={() => switchTo('simple')}
    >
      Simple
    </button>
    <button
      type="button"
      class="btn small"
      aria-pressed={draft.form === 'scenarios'}
      disabled={switching}
      onclick={() => switchTo('scenarios')}
    >
      Scenarios
    </button>
  </div>
  <span class="lbl">
    {draft.form === 'simple'
      ? 'Decode, the concurrency sweep, prefill and decode at depth, from a few numbers.'
      : "The bench's scenarios in the order you choose, each with its own parameters."}
  </span>
  {#if switchError}<span class="t-error">× {switchError}</span>{/if}
</div>

<label class="field">
  Corpus
  <select class="inp" bind:value={() => shown().corpus_id, (v: string) => (shown().corpus_id = v)}>
    {#each options.corpora as c (c.id)}<option value={c.id}>{c.name}</option>{/each}
  </select>
  {@render wrong('corpus_id')}
</label>

{#if draft.form === 'scenarios'}
  <BenchSteps
    bind:draft={draft.scenarios}
    scenarios={options.scenarios}
    suites={options.suites}
    errors={chosen.errors}
    stepErrors={chosen.steps}
    {showAll}
    {fromSimple}
  />
{:else}
  <div class="group">
    <label class="field">
      Streams at once
      <input
        class="inp num"
        bind:value={draft.simple.streams}
        aria-invalid={!!error('streams')}
        onblur={() => (touched.streams = true)}
      />
    </label>
    <div class="row chips" role="group" aria-label="Common stream counts">
      {#each COMMON_STREAMS as n (n)}
        <button
          type="button"
          class="btn small num"
          aria-pressed={has('streams', n)}
          onclick={() => toggle('streams', n)}
        >
          {n}
        </button>
      {/each}
    </div>
    {@render wrong('streams')}
  </div>

  <div class="three">
    <label class="field">
      Prompt, tokens
      <input
        class="inp num"
        bind:value={draft.simple.prompt}
        aria-invalid={!!error('prompt')}
        onblur={() => (touched.prompt = true)}
      />
      {@render wrong('prompt')}
    </label>
    <label class="field">
      Reply, tokens
      <input
        class="inp num"
        bind:value={draft.simple.output}
        aria-invalid={!!error('output')}
        onblur={() => (touched.output = true)}
      />
      {@render wrong('output')}
    </label>
    <label class="field">
      Repeats
      <input
        class="inp num"
        inputmode="numeric"
        bind:value={draft.simple.repeats}
        aria-invalid={!!error('repeats')}
        onblur={() => (touched.repeats = true)}
      />
      {@render wrong('repeats')}
    </label>
  </div>

  <div class="group">
    <label class="field">
      Context depths, tokens
      <input
        class="inp num"
        placeholder="none"
        bind:value={draft.simple.depths}
        aria-invalid={!!error('depths')}
        onblur={() => (touched.depths = true)}
      />
    </label>
    <div class="row chips" role="group" aria-label="Common context depths">
      {#each depthChoices as n (n)}
        <button
          type="button"
          class="btn small num"
          aria-pressed={has('depths', n)}
          onclick={() => toggle('depths', n)}
        >
          {writeTokens(n)}
        </button>
      {/each}
    </div>
    {@render wrong('depths')}
    <span class="lbl">Measures prompt reading and decode at these lengths. Leave empty to skip both.</span>
  </div>
{/if}

<p class="lbl num" role="status">
  {#if spec}
    {#if draft.form === 'simple'}Measures: {phases(spec).join(', ').toLowerCase()}.{/if}
    {answer === null ? '' : estimateText(answer.minutes, answer.unestimated)}
  {:else}
    The time is estimated when every field is valid.
  {/if}
</p>
{#if spec && answer?.cannot_run}
  <p class="t-error" role="alert">× Cannot run on {modelId}: {answer.cannot_run}</p>
{/if}

<style>
  .three {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 10px;
  }
  .three .inp {
    width: 100%;
  }
  .group {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .chips {
    gap: 6px;
  }
  .inp {
    color: var(--ink);
  }
  p {
    margin: 0;
  }
</style>
