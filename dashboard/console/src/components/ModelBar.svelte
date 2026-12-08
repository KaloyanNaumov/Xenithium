<script lang="ts">
  /** The model a screen is about (Configure, Presets), and the others, in plain sight at the top of the screen. */
  import type { Model } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { fitting, shownModels } from '../lib/logic/models.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import Dialog from './Dialog.svelte';

  interface Props {
    models: Model[];
    value: string | null;
    onpick: (id: string) => void;
    /** What choosing a model does on this screen */
    hint?: string;
  }
  let { models, value, onpick, hint = 'Choose which model these settings are for' }: Props = $props();
  const app = getApp();

  let all = $state(false);
  let query = $state('');
  let width = $state(0);

  // One row of cards, as many as fit: six on a wide screen, the chosen one alone on a phone. The rest are a search away.
  const serving = $derived(app.live ? (app.server?.model_id ?? null) : null);
  const shown = $derived(shownModels(models, value, fitting(width), serving));
  const more = $derived(models.length - shown.length);
  const hits = $derived.by(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    return models.filter((m) => words.every((w) => `${m.id} ${m.arch}`.toLowerCase().includes(w)));
  });
  const groups = $derived([...new Set(hits.map((m) => m.arch))]);

  function openAll(): void {
    query = '';
    all = true;
  }

  function pick(id: string): void {
    all = false;
    if (id !== value) onpick(id);
  }

  function sizes(m: Model): string {
    return `${f.fixed(m.size_gb, 1)} GB · ${f.plural(m.cards, 'card')} · up to ${f.int(m.max_context_tokens)} tokens`;
  }
</script>

<section class="card bar" aria-labelledby="model-heading">
  <div class="spread">
    <h2 id="model-heading">Model</h2>
    <div class="row head-end">
      <span class="lbl hint">{hint}</span>
      {#if more > 0}
        <button type="button" class="btn small" onclick={openAll}>
          All {f.plural(models.length, 'model')}
        </button>
      {/if}
    </div>
  </div>
  <div class="models" bind:clientWidth={width}>
    {#each shown as m (m.id)}
      {@const on = m.id === value}
      <button
        type="button"
        class={['model', on && 'on']}
        aria-pressed={on}
        disabled={!m.servable}
        onclick={() => pick(m.id)}
      >
        <span class="mark" aria-hidden="true">{on ? '✓' : ''}</span>
        <span class="words">
          <span class="mono id">{m.id}</span>
          <span class="lbl num">{m.servable ? sizes(m) : (m.reason ?? 'The engine cannot serve it')}</span>
        </span>
        {#if m.id === serving}<span class="badge ok">✓ Serving</span>{/if}
      </button>
    {/each}
  </div>
</section>

{#if all}
  <Dialog title="Choose a model" width={620} onclose={() => (all = false)}>
    <label class="field">
      Find a model
      <input class="inp" placeholder="Name or architecture" bind:value={query} />
    </label>
    <div class="list">
      {#each groups as arch (arch)}
        <h3 class="list-head mono">{arch}</h3>
        {#each hits.filter((m) => m.arch === arch) as m (m.id)}
          <button
            type="button"
            class="list-row"
            aria-current={m.id === value}
            disabled={!m.servable}
            onclick={() => pick(m.id)}
          >
            <span>
              <span class="mono">{m.id}</span>
              {#if m.id === serving}<span class="badge ok">✓ Serving</span>{/if}
              {#if !m.servable && m.reason}<span class="lbl why">{m.reason}</span>{/if}
            </span>
            <span class="lbl num size">{f.fixed(m.size_gb, 1)} GB · {f.plural(m.cards, 'card')}</span>
          </button>
        {/each}
      {:else}
        <p class="lbl">No model matches "{query}".</p>
      {/each}
    </div>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (all = false)}>Cancel</button>
    {/snippet}
  </Dialog>
{/if}

<style>
  .bar {
    padding: 14px 16px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .models {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(280px, 100%), 1fr));
    gap: 10px;
  }
  .model {
    font: inherit;
    color: inherit;
    text-align: left;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    min-height: 60px;
    min-width: 0;
    background: var(--white);
    border: 1px solid var(--line-control);
    border-radius: 10px;
    transition:
      background-color var(--base) var(--ease),
      border-color var(--base) var(--ease),
      box-shadow var(--base) var(--ease);
  }
  .model:hover:not(:disabled) {
    border-color: var(--ink);
  }
  .model.on {
    border-color: var(--ink);
    box-shadow: inset 0 0 0 1px var(--ink);
    background: var(--fill-selected);
  }
  .model:disabled {
    cursor: not-allowed;
    background: var(--fill-inset);
    border-style: dashed;
    color: var(--muted);
  }
  .mark {
    flex: none;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    border: 1px solid var(--line-control);
    display: grid;
    place-items: center;
    font-size: 12px;
    line-height: 1;
    transition:
      background-color var(--base) var(--ease),
      border-color var(--base) var(--ease);
  }
  .on .mark {
    background: var(--ink);
    border-color: var(--ink);
    color: var(--white);
  }
  .words {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .id {
    font-size: 14px;
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  .list {
    position: relative;
    max-height: 52vh;
    overflow-y: auto;
    margin: 0 -8px;
  }
  .list-row {
    gap: 24px;
    min-height: 46px;
    border-radius: 8px;
  }
  .list-row:disabled {
    color: var(--muted);
    cursor: not-allowed;
  }
  .why {
    display: block;
  }
  .head-end {
    justify-content: flex-end;
    gap: 6px 12px;
    min-width: 0;
  }
  .size {
    flex: none;
  }
  .list-row .badge {
    margin-left: 8px;
  }
  /* On a phone the one card says enough; the button opens the rest. */
  @media (max-width: 560px) {
    .hint {
      display: none;
    }
    .list-row {
      gap: 12px;
    }
  }
</style>
