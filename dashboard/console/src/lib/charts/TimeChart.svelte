<script lang="ts" module>
  export interface Series {
    label: string;
    values: (number | null)[];
    colour: string;
    dash?: number[];
    points?: boolean;
    /** A label drawn at the line's end, in ink */
    direct?: string;
  }
  export interface Band {
    low: number;
    high: number;
    label: string;
  }
</script>

<script lang="ts">
  /**
   * The one uPlot wrapper: live lines over time, and lines over a few ordered positions (ordinal).
   * Created once, updated with setData, resized with a ResizeObserver, destroyed on unmount.
   */
  import { untrack } from 'svelte';
  import uPlot from 'uplot';
  import 'uplot/dist/uPlot.min.css';
  import { token } from '../../design/tokens.gen.ts';
  import { niceScale, ticks } from './scale.ts';

  interface Props {
    /** Unix milliseconds, or positions 0, 1, 2… when ordinal */
    x: number[];
    series: Series[];
    ariaLabel: string;
    formatY: (n: number | null) => string;
    formatX: (n: number) => string;
    /** Axis labels, without the unit: the unit is in the title */
    axisY?: (n: number) => string;
    ordinal?: boolean;
    /** Keeps the window fixed while it fills, in ms */
    range?: [number, number] | null;
    band?: Band | null;
    height?: number;
    xStepS?: number;
  }
  let {
    x,
    series,
    ariaLabel,
    formatY,
    formatX,
    axisY = (n) => n.toLocaleString('en-US'),
    ordinal = false,
    range = null,
    band = null,
    height = 190,
    xStepS = 300,
  }: Props = $props();

  let plot = $state.raw<uPlot | null>(null);
  let hover = $state.raw<{ index: number; left: number; right: boolean } | null>(null);

  const FAMILY = 'Archivo, Helvetica Neue, Arial, sans-serif';
  const FONT = `11px ${FAMILY}`;

  // uPlot counts time in seconds.
  const data = $derived([
    ordinal ? x : x.map((t) => t / 1000),
    ...series.map((s) => s.values),
  ] as uPlot.AlignedData);

  const scale = $derived.by(() => {
    let max = band?.high ?? 0;
    for (const s of series) for (const v of s.values) if (v !== null && v > max) max = v;
    return niceScale(max);
  });

  function drawBand(u: uPlot): void {
    if (!band) return;
    const top = u.valToPos(band.high, 'y', true);
    const bottom = u.valToPos(band.low, 'y', true);
    u.ctx.save();
    u.ctx.fillStyle = token['line-soft'];
    u.ctx.globalAlpha = 0.7;
    u.ctx.fillRect(u.bbox.left, top, u.bbox.width, bottom - top);
    u.ctx.restore();
  }

  function drawLabels(u: uPlot): void {
    const ends = series.flatMap((s) => {
      const v = s.values.findLast((n) => n !== null);
      return s.direct && v != null ? [{ text: s.direct, y: u.valToPos(v, 'y', true) }] : [];
    });
    ends.sort((a, b) => a.y - b.y);
    const px = devicePixelRatio;
    u.ctx.save();
    u.ctx.font = `600 ${11.5 * px}px ${FAMILY}`;
    u.ctx.fillStyle = token.ink;
    if (ordinal) {
      // Beside the line's end, in the right margin, pushed apart where lines end close together.
      u.ctx.textAlign = 'left';
      u.ctx.textBaseline = 'middle';
      let last = -Infinity;
      for (const e of ends) {
        const y = Math.max(e.y, last + 15 * px);
        u.ctx.fillText(e.text, u.bbox.left + u.bbox.width + 9 * px, y);
        last = y;
      }
    } else {
      u.ctx.textAlign = 'right';
      ends.forEach((e, i) => {
        // The highest line's label sits above it, every other below, so they never meet.
        const above = i === 0;
        u.ctx.textBaseline = above ? 'bottom' : 'top';
        u.ctx.fillText(e.text, u.bbox.left + u.bbox.width - 4 * px, e.y + (above ? -9 : 9) * px);
      });
    }
    u.ctx.restore();
  }

  /** Room for the labels beside an ordinal chart's line ends. */
  function rightMargin(): number {
    const texts = ordinal ? series.flatMap((s) => (s.direct ? [s.direct] : [])) : [];
    if (texts.length === 0) return 18;
    const ctx = document.createElement('canvas').getContext('2d');
    if (!ctx) return 18;
    ctx.font = `600 11.5px ${FAMILY}`;
    return Math.ceil(Math.max(...texts.map((t) => ctx.measureText(t).width))) + 14;
  }

  function options(width: number): uPlot.Options {
    return {
      width,
      height,
      padding: [10, () => rightMargin(), 0, 0],
      legend: { show: false },
      cursor: {
        y: false,
        drag: { x: false, y: false },
        points: { size: 8, width: 2, stroke: token.white, fill: (_u, i) => colourOf(i) },
      },
      scales: {
        x: {
          time: !ordinal,
          range: (_u, min, max) =>
            ordinal
              ? [0, Math.max(1, x.length - 1)]
              : range
                ? [range[0] / 1000, range[1] / 1000]
                : [min, max],
        },
        y: { range: () => [0, scale.top] },
      },
      axes: [
        {
          font: FONT,
          stroke: token.muted,
          grid: { show: false },
          ticks: { show: false },
          border: { show: true, stroke: token['line-control'], width: 1 },
          size: 26,
          gap: 6,
          ...(ordinal ? { splits: () => x } : { incrs: [xStepS, xStepS * 3, xStepS * 12] }),
          values: (_u, splits) => splits.map((v) => formatX(ordinal ? v : v * 1000)),
        },
        {
          font: FONT,
          stroke: token.muted,
          grid: { stroke: token['line-soft'], width: 1 },
          ticks: { show: false },
          size: 46,
          gap: 6,
          splits: () => ticks(scale.top, scale.step),
          values: (_u, splits) => splits.map((v) => axisY(v)),
        },
      ],
      series: [
        {},
        ...series.map((s, i): uPlot.Series => ({
          label: s.label,
          stroke: () => series[i]?.colour ?? token.muted,
          width: 2,
          ...(s.dash ? { dash: s.dash } : {}),
          points: s.points
            ? { show: true, size: 8, width: 2, stroke: token.white, fill: s.colour }
            : { show: false },
        })),
      ],
      hooks: {
        drawAxes: [drawBand],
        draw: [drawLabels],
        setCursor: [
          (u) => {
            const i = u.cursor.idx;
            const left = u.cursor.left ?? -1;
            if (i == null || left < 0) hover = null;
            else {
              const at = u.valToPos(u.data[0][i] ?? 0, 'x') + u.bbox.left / devicePixelRatio;
              hover = { index: i, left: at, right: at > u.width / 2 };
            }
          },
        ],
      },
    };
  }

  function colourOf(seriesIndex: number): string {
    return series[seriesIndex - 1]?.colour ?? token.muted;
  }

  function mount(node: HTMLElement): () => void {
    // Read once: the chart is created once, and later changes go through setData.
    return untrack(() => {
      const u = new uPlot(options(Math.max(200, node.clientWidth)), data, node);
      plot = u;
      const observer = new ResizeObserver(() => {
        const width = Math.max(200, node.clientWidth);
        if (width !== u.width) u.setSize({ width, height });
      });
      observer.observe(node);
      // Canvas text needs the font loaded.
      void document.fonts?.ready.then(() => {
        if (plot === u) u.redraw(false, true);
      });
      return () => {
        observer.disconnect();
        plot = null;
        u.destroy();
      };
    });
  }

  $effect(() => {
    // The band, range and scale are read while drawing, so a change of any redraws.
    void band;
    void range;
    void scale;
    plot?.setData(data);
  });
</script>

<div class="chart" role="img" aria-label={ariaLabel}>
  <div {@attach mount}></div>
  {#if hover && x[hover.index] !== undefined}
    <div class={['tip', hover.right && 'flip']} style:left="{hover.left}px">
      <div class="lbl num">{formatX(x[hover.index] ?? 0)}</div>
      {#each series as s (s.label)}
        <div class="line">
          <i style:background={s.colour}></i>
          <b class="num">{formatY(s.values[hover.index] ?? null)}</b>
          <span class="lbl">{s.label}</span>
        </div>
      {/each}
      {#if band}<div class="lbl num">{band.label}</div>{/if}
    </div>
  {/if}
</div>

<style>
  .chart {
    position: relative;
    min-width: 0;
  }
  .chart :global(.u-cursor-x) {
    border-right: 1px solid var(--data-other);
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
    z-index: 2;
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
    width: 12px;
    height: 2px;
  }
</style>
