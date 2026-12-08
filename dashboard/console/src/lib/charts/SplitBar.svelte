<script lang="ts" module>
  export interface Segment {
    id: string;
    label: string;
    value: number;
    colour: string;
    outlined?: boolean;
  }
</script>

<script lang="ts">
  /** One bar split into parts: the memory plan, the KV pool, the day's energy. Always with its legend. */
  interface Props {
    segments: Segment[];
    format: (n: number) => string;
    height?: number;
    legend?: boolean;
    ariaLabel: string;
  }
  let { segments, format, height = 14, legend = true, ariaLabel }: Props = $props();

  const shown = $derived(segments.filter((s) => s.value > 0));
  const total = $derived(shown.reduce((sum, s) => sum + s.value, 0) || 1);
  const words = $derived(shown.map((s) => `${s.label} ${format(s.value)}`).join(', '));
  let over = $state<string | null>(null);
</script>

<div class="wrap">
  <div class="bar" style:height="{height}px" role="img" aria-label="{ariaLabel}: {words}">
    {#each shown as s (s.id)}
      <!-- The hover only repeats the legend's number, so it needs no keyboard path of its own. -->
      <div
        class={['seg', over === s.id && 'on']}
        style:flex-grow={s.value / total}
        style:background={s.colour}
        title="{s.label} {format(s.value)}"
        role="presentation"
        onpointerenter={() => (over = s.id)}
        onpointerleave={() => (over = null)}
      ></div>
    {/each}
  </div>
  {#if legend}
    <div class="legend">
      {#each shown as s (s.id)}
        <span class={[over === s.id && 'on']}>
          <i class={['sw', s.outlined && 'outlined']} style:background={s.colour}></i>{s.label}
          {format(s.value)}
        </span>
      {/each}
    </div>
  {/if}
</div>

<style>
  .wrap {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .bar {
    display: flex;
    gap: 2px;
    border-radius: 5px;
    overflow: hidden;
  }
  .seg {
    flex-basis: 0;
    min-width: 2px;
    transition:
      flex-grow var(--slow) var(--ease),
      filter var(--fast) var(--ease);
  }
  .seg.on {
    filter: brightness(1.12);
  }
  .outlined {
    outline: 1px solid var(--line-control);
  }
  .legend .on {
    color: var(--ink);
    font-weight: 600;
  }
</style>
