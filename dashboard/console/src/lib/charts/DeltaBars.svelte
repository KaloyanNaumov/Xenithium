<script lang="ts">
  /** B against A around a zero line. Grey bars mean slower, or not comparable. */
  import * as f from '../format/format.ts';

  interface Props {
    rows: { label: string; change: number }[];
    comparable: boolean;
    ariaLabel: string;
  }
  let { rows, comparable, ariaLabel }: Props = $props();
  const most = $derived(Math.max(0.01, ...rows.map((r) => Math.abs(r.change))) / 0.72);
</script>

<div class="deltas num" role="group" aria-label={ariaLabel}>
  {#each rows as r (r.label)}
    <div class={['delta', !comparable && 'off']}>
      <span>{r.label}</span>
      <div class="half left">
        {#if r.change < 0}<div class="bar neg" style:width="{(-r.change / most) * 100}%"></div>{/if}
      </div>
      <div class="half">
        {#if r.change > 0}
          <div class={['bar', comparable ? 'pos' : 'neg']} style:width="{(r.change / most) * 100}%"></div>
        {/if}
      </div>
      <b>{f.change(r.change)}</b>
    </div>
  {/each}
</div>

<style>
  .deltas {
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 13px;
  }
  .delta {
    display: grid;
    grid-template-columns: 84px 1fr 1fr 48px;
    align-items: center;
  }
  .delta b {
    text-align: right;
  }
  .delta.off b {
    color: var(--muted);
    font-weight: 400;
  }
  .half {
    display: flex;
    height: 18px;
    align-items: center;
  }
  .left {
    justify-content: flex-end;
    border-right: 1.5px solid var(--data-other);
  }
  .bar {
    height: 12px;
    border-radius: 0 3px 3px 0;
  }
  .left .bar {
    border-radius: 3px 0 0 3px;
  }
  .pos {
    background: var(--data-decode-model);
  }
  .neg {
    background: var(--data-other);
  }
</style>
