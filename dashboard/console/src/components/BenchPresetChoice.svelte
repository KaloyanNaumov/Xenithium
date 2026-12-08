<script lang="ts">
  /** One benchmark preset as a choice: its name, what it measures and about how long it takes. */
  import type { BenchPreset } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { specText } from '../lib/logic/benchspec.ts';
  import type { BenchmarksState } from '../screens/benchmarks.svelte.ts';

  let { preset, s, name }: { preset: BenchPreset; s: BenchmarksState; name: string } = $props();

  const corpus = $derived(
    s.options?.corpora.find((c) => c.id === preset.spec.corpus_id)?.name ?? preset.spec.corpus_id,
  );
</script>

<label class={['choice', preset.id === s.chosenPresetId && 'on']}>
  <input type="radio" {name} value={preset.id} bind:group={s.chosenPresetId} />
  <span class="what">
    <b>{preset.name}</b>
    <span class="lbl num">{corpus} · {specText(preset.spec)}</span>
  </span>
  <span class="lbl num time">
    {preset.minutes === null ? '' : f.estimate(f.duration(preset.minutes * 60))}{preset.unestimated.length > 0
      ? ' or more'
      : ''}
  </span>
</label>

<style>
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
  .what {
    flex: 1;
    min-width: 0;
  }
  .what b {
    display: block;
  }
  .time {
    white-space: nowrap;
  }
</style>
