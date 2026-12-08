<script lang="ts">
  /** The Run tab: which settings, which benchmark preset, and what to know before the cards are taken. */
  import * as f from '../lib/format/format.ts';
  import { cannotRun } from '../lib/logic/benchspec.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';
  import type { BenchmarksState } from '../screens/benchmarks.svelte.ts';
  import Alert from './Alert.svelte';
  import BenchPresetChoice from './BenchPresetChoice.svelte';
  import Icon from './Icon.svelte';

  let { s, busyElsewhere }: { s: BenchmarksState; busyElsewhere: boolean } = $props();
  const app = getApp();
  const id = $props.id();

  let settings = $state('');

  const model = $derived(app.models.find((m) => m.id === s.modelId) ?? null);
  const maxContext = $derived(model?.max_context_tokens ?? null);
  const builtin = $derived(s.benchPresets.filter((p) => p.source === 'builtin'));
  const mine = $derived(s.benchPresets.filter((p) => p.source === 'user'));
  const chosen = $derived(s.chosenPreset);
  // The console says why a preset cannot run on this model; a simple spec is also checked here, as it is typed.
  const why = $derived(
    chosen ? (chosen.cannot_run ?? cannotRun(chosen.spec, maxContext)) : 'Choose a benchmark preset.',
  );

  // More streams than slots would queue, and measure the queue. The console counts a preset's streams: the simple
  // form's stream counts, or what each chosen scenario keeps in flight at once.
  const slots = $derived(s.slotsWith(settings === '' ? null : settings));
  const most = $derived(chosen?.peak_streams ?? 0);

  async function run(): Promise<void> {
    if (!chosen || why) return;
    await s.start(settings === '' ? null : settings, chosen.id);
    app.router.go('benchmarks', s.modelId);
  }
</script>

<section class="card pad" aria-label="Run a benchmark">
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
    {#each builtin as p (p.id)}<BenchPresetChoice preset={p} {s} name="{id}-bench" />{/each}
    {#if mine.length > 0}<p class="list-head yours">Yours</p>{/if}
    {#each mine as p (p.id)}<BenchPresetChoice preset={p} {s} name="{id}-bench" />{/each}
  </fieldset>
  <p class="lbl">
    Make or change a benchmark preset on <a href={href('benchmarks', s.modelId, { tab: 'presets' })}>
      Presets
    </a>.
  </p>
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
  <div class="row end">
    <button
      type="button"
      class="btn primary"
      disabled={s.busy || busyElsewhere || !chosen || why !== null}
      title={busyElsewhere ? 'A benchmark is running.' : why}
      onclick={run}
    >
      <Icon name="play" />Run benchmark
    </button>
  </div>
</section>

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
  .field {
    max-width: 420px;
  }
  .end {
    justify-content: flex-end;
  }
</style>
