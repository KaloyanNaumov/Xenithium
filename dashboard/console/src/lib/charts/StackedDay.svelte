<script lang="ts">
  /** The day's power as stacked quarter-hour bars. Projected bars are pale; off-peak hours are shaded. */
  import type { PowerQuarter, Currency } from '../api/types.ts';
  import * as f from '../format/format.ts';
  import { quarterWatts } from '../logic/cost.ts';
  import { niceScale, ticks } from './scale.ts';
  import { POWER_PARTS } from './power-parts.ts';

  interface Props {
    quarters: PowerQuarter[];
    nowMs: number;
    currency: Currency;
    offPeakPrice: number | null;
    ariaLabel: string;
  }
  let { quarters, nowMs, currency, offPeakPrice, ariaLabel }: Props = $props();

  const H = 260;
  const LEFT = 48;
  const RIGHT = 10;
  const TOP = 26;
  const BOTTOM = 230;

  let width = $state(1100);
  let hover = $state<number | null>(null);

  const top = $derived(niceScale(Math.max(1, ...quarters.map(quarterWatts))));
  const slot = $derived((Math.max(320, width) - LEFT - RIGHT) / Math.max(1, quarters.length));
  const y = (w: number) => BOTTOM - ((BOTTOM - TOP) * w) / top.top;
  const xAt = (i: number) => LEFT + i * slot;

  const bars = $derived(
    quarters.map((q, i) => {
      let base = 0;
      const rects = POWER_PARTS.flatMap((p) => {
        const w = q[p.key];
        const from = base;
        base += w;
        return w > 0 ? [{ key: p.key, colour: p.colour, y: y(base), h: y(from) - y(base) }] : [];
      });
      return { q, x: xAt(i), rects };
    }),
  );

  const nowX = $derived.by(() => {
    const first = quarters[0]?.start_ms;
    return first === undefined ? null : LEFT + ((nowMs - first) / 900_000) * slot;
  });

  /** Runs of quarters at the off-peak price */
  const offPeak = $derived.by(() => {
    if (offPeakPrice === null) return [];
    const out: { from: number; to: number }[] = [];
    quarters.forEach((q, i) => {
      if (q.price_per_kwh !== offPeakPrice) return;
      const last = out.at(-1);
      if (last && last.to === i) last.to = i + 1;
      else out.push({ from: i, to: i + 1 });
    });
    return out;
  });

  const hours = $derived(
    quarters.flatMap((q, i) => {
      const d = new Date(q.start_ms);
      return d.getMinutes() === 0 && d.getHours() % (width < 620 ? 6 : 3) === 0
        ? [{ i, text: f.clock(q.start_ms) }]
        : [];
    }),
  );

  const tip = $derived(hover === null ? null : (quarters[hover] ?? null));

  function pick(e: PointerEvent & { currentTarget: SVGSVGElement }): void {
    const box = e.currentTarget.getBoundingClientRect();
    const i = Math.floor((e.clientX - box.left - LEFT) / slot);
    hover = i >= 0 && i < quarters.length ? i : null;
  }

  function key(e: KeyboardEvent): void {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    const step = e.key === 'ArrowRight' ? 1 : -1;
    const start = quarters.findIndex((q) => q.projected);
    hover = Math.max(0, Math.min(quarters.length - 1, (hover ?? Math.max(1, start) - 1) + step));
  }
</script>

<div class="wrap" bind:clientWidth={width}>
  <!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
  <svg
    viewBox="0 0 {Math.max(320, width)} {H}"
    width="100%"
    height={H}
    role="img"
    aria-label="{ariaLabel}. Use the left and right arrow keys to read single quarter hours."
    tabindex="0"
    onpointermove={pick}
    onpointerleave={() => (hover = null)}
    onblur={() => (hover = null)}
    onkeydown={key}
  >
    {#each offPeak as o (o.from)}
      <rect x={xAt(o.from)} y={TOP} width={(o.to - o.from) * slot} height={BOTTOM - TOP} class="off"></rect>
      <text x={xAt(o.from) + 4} y={TOP + 12} class="axis">off-peak</text>
    {/each}
    {#each ticks(top.top, top.step) as t (t)}
      <line x1={LEFT} x2={LEFT + slot * quarters.length} y1={y(t)} y2={y(t)} class={t === 0 ? 'base' : 'grid'}
      ></line>
      <text x={LEFT - 6} y={y(t) + 4} text-anchor="end" class="axis">{f.int(t)}</text>
    {/each}
    <text x={LEFT - 6} y={12} text-anchor="end" class="axis">W</text>
    {#each bars as b, i (b.q.index)}
      <g opacity={b.q.projected ? 0.3 : 1} class={[hover === i && 'on']}>
        {#each b.rects as r (r.key)}
          <rect x={b.x + 0.5} y={r.y} width={Math.max(1, slot - 1)} height={r.h} fill={r.colour}></rect>
        {/each}
      </g>
    {/each}
    {#each hours as h (h.i)}
      <text x={xAt(h.i)} y={250} text-anchor={h.i === 0 ? 'start' : 'middle'} class="axis">{h.text}</text>
    {/each}
    <text x={LEFT + slot * quarters.length} y={250} text-anchor="end" class="axis">24:00</text>
    {#if nowX !== null && quarters.some((q) => q.projected)}
      {@const late = nowX > width - 110}
      <line x1={nowX} x2={nowX} y1={10} y2={BOTTOM} class="now"></line>
      <text x={nowX + (late ? -5 : 5)} y={20} text-anchor={late ? 'end' : 'start'} class="nowtext">
        now {f.clock(nowMs)}
      </text>
    {/if}
  </svg>
  {#if tip && hover !== null}
    <div
      class={['tip', xAt(hover) > width / 2 && 'flip']}
      style:left="{xAt(hover) + slot / 2}px"
      role="status"
    >
      <div class="lbl num">
        {f.clock(tip.start_ms)} to {f.clock(tip.start_ms + 900_000)}{tip.projected ? ', projected' : ''}
      </div>
      <b class="num">{tip.projected ? f.estimate(f.watts(quarterWatts(tip))) : f.watts(quarterWatts(tip))}</b>
      {#each POWER_PARTS as p (p.key)}
        {#if tip[p.key] > 0}
          <div class="line">
            <i style:background={p.colour}></i>
            <span class="num">{f.estimate(f.watts(tip[p.key]))}</span>
            <span class="lbl">{p.label}</span>
          </div>
        {/if}
      {/each}
      <div class="lbl num">{f.money(tip.price_per_kwh, currency)} per kWh</div>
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
  .axis {
    font-size: 11px;
    fill: var(--muted);
  }
  .grid {
    stroke: var(--line-soft);
  }
  .base {
    stroke: var(--line-control);
  }
  .off {
    fill: var(--fill-inset);
  }
  .now {
    stroke: var(--ink);
    stroke-width: 1.5;
  }
  .nowtext {
    font-size: 11.5px;
    font-weight: 650;
    fill: var(--ink);
  }
  .on {
    filter: brightness(1.12);
  }
  .tip {
    position: absolute;
    top: 30px;
    transform: translateX(12px);
    pointer-events: none;
    background: var(--white);
    border: 1px solid var(--line-control);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12.5px;
    box-shadow: 0 4px 14px rgb(18 24 38 / 0.12);
    white-space: nowrap;
    z-index: 2;
    animation: fade var(--fast) var(--ease);
    transition: left var(--fast) var(--ease);
  }
  .tip.flip {
    transform: translateX(calc(-100% - 12px));
  }
  .line {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .line i {
    width: 10px;
    height: 10px;
    border-radius: 2px;
  }
</style>
