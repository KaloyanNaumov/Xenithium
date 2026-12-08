<script lang="ts">
  /**
   * "On the cards, in step with the flow": each card's cores during the part of the flow in view, the PCIe
   * link between them, and the step's ruler: card 1's kernels laid end to end, layer by layer.
   */
  import * as f from '../../lib/format/format.ts';
  import {
    kernelTime,
    laneColumns,
    roleOf,
    rulerParts,
    shortName,
    stageKernel,
  } from '../../lib/logic/trace.ts';
  import { STAGE_SPAN, type Stage, type TraceState } from '../../screens/trace.svelte.ts';
  import CoreGrid from './CoreGrid.svelte';

  let { s }: { s: TraceState } = $props();

  const devices = $derived(s.devices ?? []);
  const step = $derived(s.step!);
  const shape = $derived(s.shape!);
  const layer = $derived(s.layer);
  const on = $derived(s.fPlaying || s.frozen);
  /** The part in view: the one playing, the one a maths panel is about, or the experts */
  const stage = $derived<Stage>(
    on
      ? s.stage
      : s.maths
        ? ({ emb: 'emb', mm: s.mmStage, att: 'att', exp: 'ff', prob: 'pr' } as const)[s.maths]
        : 'ff',
  );
  const MATRIX: Partial<Record<Stage, number>> = {
    qkv: 0.4,
    att: 0.5,
    o: 0.4,
    ff: 0.45,
    rt: 0.45,
    lm: 0.45,
    ver: 0.4,
  };
  const kernels = $derived(devices.map((d) => stageKernel(s.detail, d.index, stage, layer)));
  const exchange = $derived(stage === 'x1' || stage === 'x2');
  const moe = $derived(shape.experts > 0);
  const picks = $derived(
    s.detail?.layers.find((l) => l.layer === layer)?.router?.flatMap((r) => r.experts.map(([e]) => e)) ?? [],
  );
  const placement = $derived(shape.expert_placement);
  const busyOf = (card: number) => {
    const b = s.detail?.busy[card];
    return b ? { xve: b.xve_busy, xmx: b.xmx_busy } : null;
  };

  function label(i: number): string {
    const k = kernels[i];
    if (stage === 'tok') return 'host: tokenizer and prefix-cache lookup';
    if (stage === 'pre') return `layers 1–${Math.max(1, layer - 1)}: the same kernels, again`;
    if (stage === 'post')
      return `layers ${Math.min(layer + 1, shape.layers.length)}–${shape.layers.length}: the same kernels, again`;
    if (exchange) return 'copy engine: cores wait';
    if (!k) return s.detail ? 'idle: this part runs on another card' : 'loading…';
    const d = devices[i]!;
    let text = `${Math.min(d.xe_cores, k.work_groups)} of ${d.xe_cores} cores busy`;
    if (moe && stage === 'ff') {
      const p = placement.find((x) => x.card === d.index);
      if (p)
        text += ` · ${picks.filter((e) => e >= p.first && e <= p.last).length} of this request's picks here`;
    }
    return text;
  }

  // the ruler
  const parts = $derived(rulerParts(s.detail));
  const total = $derived(parts.length ? parts[parts.length - 1]!.end_us : step.step_ms * 1000);
  const W = 1180;
  const x0 = 20;
  const x1 = W - 20;
  const rx = (us: number) => x0 + ((x1 - x0) * us) / Math.max(1, total);
  const layerPart = $derived(parts.find((p) => p.part === layer) ?? null);
  /** Where the playhead is: the part in view, and how far into it */
  const head = $derived.by(() => {
    const k = kernels[0];
    if (stage === 'tok' || !parts.length) return x0;
    const p = Math.max(
      0,
      Math.min(1, (s.t - STAGE_SPAN[stage][0]) / (STAGE_SPAN[stage][1] - STAGE_SPAN[stage][0])),
    );
    const at = (name: string | number) => parts.find((x) => x.part === name) ?? null;
    if (stage === 'pre') {
      const a = at(1);
      return a && layerPart ? rx(a.start_us + (layerPart.start_us - a.start_us) * (on ? p : 1)) : x0;
    }
    if (stage === 'post') {
      const z = at(shape.layers.length);
      return z && layerPart ? rx(layerPart.end_us + (z.end_us - layerPart.end_us) * (on ? p : 1)) : x0;
    }
    if (k) return rx(k.start_us + (k.end_us - k.start_us) * (on ? p : 0.5));
    return layerPart ? rx(layerPart.start_us) : x0;
  });
  const headLine = $derived(
    kernels[0]
      ? `${kernels[0].name}${on ? '' : ' (open a part of the flow, or press Replay)'}`
      : exchange
        ? 'PCIe: cards add their partial results'
        : label(0),
  );
  const ratio = $derived(step.decode_floor_ms ? step.step_ms / step.decode_floor_ms : null);
  const replay = $derived(s.still ? null : 14 * s.speed);
</script>

<div class="lane">
  <div class="row head">
    <b>On the cards, in step with the flow</b>
    <span class="lbl num">{headLine}</span>
    <span class="src">Level Zero timestamps · device query · ~ cores modelled from launch shape</span>
  </div>

  {#if devices.length === 0}
    <p class="lbl">
      The server does not describe its cards (no /xenithium/v1/devices), so their cores are not drawn.
    </p>
  {:else}
    <div class="cards" style:--n={devices.length}>
      {#each devices as d, i (d.index)}
        {@const k = kernels[i]}
        {@const t = k ? kernelTime(k) : null}
        <div class="card-box">
          <div class="spread">
            <b class="name">Card {d.index + 1} · {shortName(d.name)}</b>
            <span class="lbl small">
              {d.xe_cores}
              {d.generation} cores{d.bandwidth_measured_gbps
                ? ` · ${f.int(d.bandwidth_measured_gbps)} GB/s`
                : ''}
            </span>
          </div>
          <CoreGrid
            device={d}
            groups={k && !exchange ? k.work_groups : 0}
            role={roleOf(k?.kind ?? null)}
            engines={true}
            busy={busyOf(d.index)}
            matrix={MATRIX[stage] ?? 0}
            tile={30}
            columns={laneColumns(d.xe_cores)}
          />
          <div class="spread k">
            <span class="mono">{k ? k.name : '—'}</span>
            {#if t}<b class="num">
                {f.fixed(t.us, 1)} µs{t.ratio !== null ? ` · ${f.fixed(t.ratio, 2)} × floor` : ''}
              </b>{/if}
          </div>
          <span class="lbl small">{label(i)}</span>
        </div>
      {/each}
    </div>
    {#if s.detail && s.detail.busy.some((b) => b === null)}
      <p class="note">
        <b class="t-warning">! Card busy counters are not readable,</b> so engine use per core is hidden. Times
        are still measured.
      </p>
    {/if}
    <svg class="pcie" viewBox="0 0 {W} 20" preserveAspectRatio="none" aria-hidden="true">
      <line
        x1="20"
        x2={W - 20}
        y1="10"
        y2="10"
        stroke={exchange ? 'var(--ink)' : 'var(--data-other-soft)'}
        stroke-width={exchange ? 2.5 : 1.5}
        stroke-dasharray={exchange ? '6 4' : undefined}
      />
    </svg>
    <span class={['lbl', 'pcie-l', exchange && 'on']}>
      PCIe{exchange ? ': cards add their partial results' : ''}
    </span>
  {/if}

  <svg class="ruler" viewBox="0 0 {W} 62" role="img" aria-label="This step on card 1, part by part">
    <text x={x0} y="12" font-size="11" fill="var(--muted)">
      this step on the cards: {f.fixed(step.step_ms, 1)} ms{#if ratio !== null}, {f.fixed(ratio, 2)} × floor ({f.fixed(
          step.decode_floor_ms,
          1,
        )} ms){/if}{step.phase === 'decode'
        ? step.streams > 1
          ? ` · ${step.streams} streams share it`
          : ' · this stream alone'
        : ''}
    </text>
    <text x={x1} y="12" font-size="11" fill="var(--muted)" text-anchor="end">
      {replay !== null
        ? `replay: ${f.fixed(step.step_ms, 1)} ms of the cards shown in ${f.int(replay)} s`
        : 'no motion: open a part of the flow'}
    </text>
    {#if parts.length === 0}
      <text x={x0} y="34" font-size="11" fill="var(--muted)">
        {s.detail ? 'No kernel times for this step.' : 'Loading…'}
      </text>
    {/if}
    {#each parts as p (String(p.part))}
      {@const a = rx(p.start_us)}
      {@const b = rx(p.end_us)}
      {@const span = p.weights + p.kv + p.other || 1}
      {@const w = b - a}
      <g>
        <title>
          {typeof p.part === 'number'
            ? `Layer ${p.part}`
            : p.part === 'scores'
              ? 'Scores (LM head)'
              : p.part === 'sample'
                ? 'Sampling'
                : p.part === 'drafter'
                  ? 'Helper (MTP) for the next step'
                  : 'Embedding'}: {f.int(p.end_us - p.start_us)} µs
        </title>
        <rect
          x={a}
          y="20"
          width={Math.max(0.5, (w * p.weights) / span - 0.3)}
          height="14"
          fill="var(--data-weights-prompts)"
        />
        <rect
          x={a + (w * p.weights) / span}
          y="20"
          width={Math.max(0, (w * p.kv) / span - 0.3)}
          height="14"
          fill="var(--data-kv-cache)"
        />
        <rect
          x={a + (w * (p.weights + p.kv)) / span}
          y="20"
          width={Math.max(0, (w * p.other) / span - 0.3)}
          height="14"
          fill="var(--data-other)"
        />
        {#if p.part === layer}
          <rect
            x={a - 1}
            y="17"
            width={w + 2}
            height="20"
            fill="none"
            stroke="var(--data-decode-model)"
            stroke-width="1.6"
            rx="2"
          />
        {/if}
      </g>
    {/each}
    <rect x={head} y="16" width="2.5" height="22" fill="var(--ink)" />
    <text x={x0} y="52" font-size="10.5" fill="var(--muted)">0</text>
    <text x={x1} y="52" font-size="10.5" fill="var(--muted)" text-anchor="end">
      {f.fixed(total / 1000, 1)} ms
    </text>
  </svg>
  <div class="legend lbl">
    <span><span class="sw" style:background="var(--data-weights-prompts)"></span> reading weights</span>
    <span><span class="sw" style:background="var(--data-kv-cache)"></span> reading the KV cache</span>
    <span><span class="sw" style:background="var(--data-other)"></span> other, and the PCIe exchange</span>
    {#if (s.step?.capture_ms ?? 0) > 0}<span>
        capture kernels ({f.fixed(step.capture_ms, 2)} ms) are left out
      </span>{/if}
  </div>
</div>

<style>
  .lane {
    display: flex;
    flex-direction: column;
    gap: 8px;
    border-top: 1px solid var(--line-soft);
    padding-top: 10px;
  }
  .head {
    gap: 6px 14px;
    align-items: baseline;
  }
  .head b {
    font-size: 15px;
  }
  .src {
    margin-left: auto;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
  }
  .cards {
    display: grid;
    grid-template-columns: repeat(var(--n), minmax(0, 1fr));
    gap: 14px;
  }
  .card-box {
    border: 1px solid var(--line-rule);
    border-radius: 9px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
  }
  .name {
    font-size: 12.5px;
    font-weight: 650;
  }
  .small {
    font-size: 11px;
  }
  .k {
    font-size: 12px;
  }
  .k .mono {
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .note {
    font-size: 12.5px;
    background: var(--warning-bg);
    border-radius: 8px;
    padding: 6px 10px;
  }
  .pcie {
    width: 100%;
    height: 14px;
    display: block;
  }
  .pcie-l {
    font-size: 11px;
    margin-top: -6px;
  }
  .pcie-l.on {
    color: var(--ink);
    font-weight: 650;
  }
  .ruler {
    display: block;
    width: 100%;
    height: auto;
    font-family: var(--ui);
    fill: var(--ink);
  }
  .ruler text {
    font-variant-numeric: tabular-nums;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 16px;
  }
  .sw {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    vertical-align: -1px;
  }
  @media (max-width: 900px) {
    .cards {
      grid-template-columns: repeat(min(var(--n), 2), minmax(0, 1fr));
    }
  }
</style>
