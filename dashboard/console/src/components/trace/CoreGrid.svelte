<script lang="ts">
  /**
   * One card's Xe cores, one tile per core, built from what the device reports (devices endpoint): never a fixed card.
   * Which cores work is ~ modelled from the kernel's launch shape; engine use comes from the card's busy
   * counters where they are readable. The tile is a data mark, not the logo: bars over squares.
   */
  import type { Device } from '../../lib/api/types.ts';
  import { gridColumns, groupsPerCore, type KernelRole } from '../../lib/logic/trace.ts';

  interface Props {
    device: Device;
    /** Work-groups of the kernel running now on this card; 0 when it rests */
    groups: number;
    role: KernelRole;
    /** Draw each core's vector and matrix engines */
    engines: boolean;
    /** Card-wide busy share of the engines, null where unreadable */
    busy: { xve: number; xmx: number } | null;
    /** Share of matrix engines the kernel uses, ~ from its kind */
    matrix: number;
    /** Width of one tile in px */
    tile?: number;
    /** Tiles per row; by default from the number of cores */
    columns?: number;
  }
  let { device, groups, role, engines, busy, matrix, tile = 16, columns }: Props = $props();

  const cores = $derived(device.xe_cores);
  const cols = $derived(columns ?? gridColumns(cores));
  const per = $derived(groupsPerCore(groups, cores));
  const xve = $derived(device.xve_per_core);
  const xmx = $derived(device.xmx_per_core ?? 0);
  const enginesShown = $derived(engines && busy !== null);
  const w = $derived(tile);
  const h = $derived(enginesShown ? Math.round(tile * (xve > 8 ? 1.1 : 0.85)) : Math.round(tile * 0.75));
  const gap = 3;
  const width = $derived(cols * (w + gap) - gap);
  const height = $derived(Math.ceil(cores / cols) * (h + gap) - gap);
  const colour = $derived(
    role === 'weights'
      ? 'var(--data-weights-prompts)'
      : role === 'kv'
        ? 'var(--data-kv-cache)'
        : 'var(--data-other)',
  );
  /** How full a core is, from the work-groups it runs; a little uneven, as real cores are */
  const occupancy = (i: number): number => {
    const g = per[i] ?? 0;
    if (g === 0) return 0;
    return Math.min(1, 0.4 + g / 6) * (0.85 + (((i * 37) % 10) / 10) * 0.15);
  };
  const lit = (i: number, n: number, share: number): number => Math.round(occupancy(i) * share * n);
  const working = $derived(per.filter((g) => g > 0).length);
</script>

<svg
  viewBox="0 0 {width} {height}"
  width="100%"
  style:max-width="{width * 1.15}px"
  role="img"
  aria-label="{device.xe_cores} cores, {working} working"
>
  {#each per as _, i (i)}
    {@const x = (i % cols) * (w + gap)}
    {@const y = Math.floor(i / cols) * (h + gap)}
    {@const occ = occupancy(i)}
    {#if !enginesShown}
      <rect
        {x}
        {y}
        width={w}
        height={h}
        rx="2.5"
        fill={occ > 0 ? colour : 'var(--white)'}
        fill-opacity={occ > 0 ? 0.35 + 0.65 * occ : 1}
        stroke={occ > 0 ? colour : 'var(--line-control)'}
        stroke-width="0.8"
      >
        <title>Core {i + 1}{occ > 0 ? `: ~${per[i]} work-groups` : ': resting'}</title>
      </rect>
    {:else}
      {@const rowsV = Math.max(1, Math.ceil(xve / 8))}
      {@const rowsM = xmx > 0 ? Math.max(1, Math.ceil(xmx / 8)) : 0}
      {@const ew = (w - 3) / 8}
      {@const vh = ((h - 3) * (rowsM ? 0.38 : 0.9)) / rowsV}
      {@const mh = rowsM ? ((h - 3) * 0.52) / rowsM : 0}
      {@const nv = lit(i, xve, busy?.xve ?? 0)}
      {@const nm = lit(i, xmx, Math.min(1, matrix * 1.6 * (busy ? busy.xmx / 0.3 : 1)))}
      <g>
        <title>
          Core {i + 1}: ~{nv} of {xve} vector engines{xmx ? `, ~${nm} of ${xmx} matrix engines` : ''}
        </title>
        <rect
          {x}
          {y}
          width={w}
          height={h}
          rx="2"
          fill="var(--white)"
          stroke="var(--line-control)"
          stroke-width="0.8"
        />
        {#each Array(rowsV * 8) as _, j (j)}
          {#if j < xve}
            <rect
              x={x + 1.5 + (j % 8) * ew + 0.3}
              y={y + 1.5 + Math.floor(j / 8) * vh}
              width={ew - 0.6}
              height={vh - 0.6}
              fill={j < nv ? colour : 'var(--line-soft)'}
            />
          {/if}
        {/each}
        {#each Array(rowsM * 8) as _, j (j)}
          {#if j < xmx}
            <rect
              x={x + 1.5 + (j % 8) * ew + 0.3}
              y={y + 1.5 + rowsV * vh + 0.8 + Math.floor(j / 8) * mh}
              width={ew - 0.6}
              height={mh - 0.6}
              fill={j < nm ? colour : 'var(--line-soft)'}
            />
          {/if}
        {/each}
      </g>
    {/if}
  {/each}
</svg>

<style>
  svg {
    display: block;
  }
</style>
