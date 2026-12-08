<script lang="ts">
  /** The chance that the draft at each position is accepted: baseline beside candidate. */
  import { token } from '../../design/tokens.gen.ts';
  import * as f from '../format/format.ts';

  interface Props {
    positions: number[];
    baseline: (number | null)[];
    candidate: (number | null)[];
    ariaLabel: string;
  }
  let { positions, baseline, candidate, ariaLabel }: Props = $props();

  const H = 200;
  const LEFT = 44;
  const TOP = 10;
  const BOTTOM = 164;
  let width = $state(560);
  let hover = $state<number | null>(null);

  const w = $derived(Math.max(240, width));
  const slot = $derived((w - LEFT - 8) / Math.max(1, positions.length));
  const bar = $derived(Math.min(34, (slot - 14) / 2));
  const y = (v: number) => BOTTOM - (BOTTOM - TOP) * v;
  const x = (i: number) => LEFT + i * slot + slot / 2;
</script>

<div class="wrap" bind:clientWidth={width}>
  <svg viewBox="0 0 {w} {H}" width="100%" height={H} role="img" aria-label={ariaLabel}>
    {#each [0, 0.25, 0.5, 0.75, 1] as t (t)}
      <line x1={LEFT} x2={w - 8} y1={y(t)} y2={y(t)} class={t === 0 ? 'base' : 'grid'}></line>
      <text x={LEFT - 6} y={y(t) + 4} text-anchor="end">{f.percent(t)}</text>
    {/each}
    {#each positions as p, i (p)}
      {@const a = baseline[i] ?? null}
      {@const b = candidate[i] ?? null}
      {#if a !== null}
        <rect x={x(i) - bar - 1} y={y(a)} width={bar} height={BOTTOM - y(a)} rx="3" fill={token['data-other']}
        ></rect>
      {/if}
      {#if b !== null}
        <rect
          x={x(i) + 1}
          y={y(b)}
          width={bar}
          height={BOTTOM - y(b)}
          rx="3"
          fill={token['data-weights-prompts']}
        ></rect>
      {/if}
      <text x={x(i)} y={BOTTOM + 16} text-anchor="middle">{p}</text>
      <rect
        x={x(i) - slot / 2}
        y={TOP}
        width={slot}
        height={BOTTOM - TOP}
        fill="transparent"
        role="presentation"
        onpointerenter={() => (hover = i)}
        onpointerleave={() => (hover = null)}
      ></rect>
    {/each}
    <text x={LEFT} y={H - 4}>draft position</text>
  </svg>
  {#if hover !== null}
    <div class={['tip num', x(hover) > w / 2 && 'flip']} style:left="{x(hover)}px">
      <div class="lbl">position {positions[hover]}</div>
      <div>
        <b>{baseline[hover] == null ? 'not drafted' : f.percent(baseline[hover])}</b>
        <span class="lbl">baseline</span>
      </div>
      <div>
        <b>{candidate[hover] == null ? 'not drafted' : f.percent(candidate[hover])}</b>
        <span class="lbl">candidate</span>
      </div>
    </div>
  {/if}
</div>

<style>
  .wrap {
    position: relative;
    min-width: 0;
  }
  svg {
    display: block;
  }
  text {
    font-size: 11px;
    fill: var(--muted);
  }
  .grid {
    stroke: var(--line-soft);
  }
  .base {
    stroke: var(--line-control);
  }
  .tip {
    position: absolute;
    top: 8px;
    transform: translateX(12px);
    pointer-events: none;
    background: var(--white);
    border: 1px solid var(--line-control);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12.5px;
    box-shadow: 0 4px 14px rgb(18 24 38 / 0.12);
    white-space: nowrap;
  }
  .tip.flip {
    transform: translateX(calc(-100% - 12px));
  }
</style>
