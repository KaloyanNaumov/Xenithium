<script lang="ts">
  /** "On the graphics cards": what each card does at the moment the guided stop is about, in plain words. */
  import * as f from '../../lib/format/format.ts';
  import {
    kernelTime,
    nearestLayer,
    partKernel,
    roleOf,
    shortName,
    type PartId,
  } from '../../lib/logic/trace.ts';
  import type { TraceState } from '../../screens/trace.svelte.ts';
  import CoreGrid from './CoreGrid.svelte';
  import Term from './Term.svelte';

  let { s }: { s: TraceState } = $props();

  const moe = $derived((s.shape?.experts ?? 0) > 0);
  const devices = $derived(s.devices ?? []);

  /** The part of the step on the cards now, the layer it runs in, and what to say about it */
  const now = $derived.by((): { part: PartId | null; layer: number | null; say: string; matrix: number } => {
    const id = s.stop.id;
    const shape = s.shape;
    if (id === 'read')
      return {
        part: null,
        layer: null,
        matrix: 0,
        say: "The computer's processor splits the text and finds the part it has seen before. The cards wait.",
      };
    if (id === 'num')
      return {
        part: 'embed',
        layer: null,
        matrix: 0,
        say: 'Card 1 looks up the numbers for each piece. A tiny job: most cores rest.',
      };
    if (id === 'think' && shape) {
      const m = s.moveNow;
      if (m === 'look')
        return {
          part: 'look',
          layer: nearestLayer(shape, s.layerNow, 'attention'),
          matrix: 0.5,
          say: "Every card reads its share of the model's memory of earlier words, to look back at them.",
        };
      if (m === 'notes')
        return {
          part: 'notes',
          layer: nearestLayer(shape, s.layerNow, 'gdn'),
          matrix: 0.2,
          say: "Every card updates its part of the layer's notebook. Small and quick.",
        };
      if (m === 'ask')
        return {
          part: 'ask',
          layer: s.layerNow,
          matrix: 0.45,
          say: moe
            ? 'Every card reads the weights of the specialists it holds. This is where most of the time goes: reading memory, not doing maths.'
            : "Every card reads its share of the layer's weights. Most of the time goes to reading memory, not doing maths.",
        };
      return {
        part: 'share',
        layer: s.layerNow,
        matrix: 0,
        say: 'The cards send each other their partial results over the PCIe link, then move to the next layer. Their cores wait meanwhile.',
      };
    }
    if (id === 'score')
      return {
        part: 'score',
        layer: null,
        matrix: 0.45,
        say: 'All cards read the big word table at once, each scoring its share of the vocabulary.',
      };
    if (id === 'pick')
      return {
        part: 'pick',
        layer: null,
        matrix: 0,
        say: 'Card 1 picks the word. A tiny job for a few of its cores.',
      };
    if (id === 'check')
      return {
        part: 'check',
        layer: null,
        matrix: 0.4,
        say:
          s.step?.phase === 'decode'
            ? 'The guesses were checked in the same pass, so checking cost nothing extra. Now the helper makes its next guesses.'
            : 'The helper makes its first guesses for the next step.',
      };
    return {
      part: null,
      layer: null,
      matrix: 0,
      say: 'The processor turns the numbers back into text and sends it to you. The cards are already on the next step.',
    };
  });

  const kernels = $derived(
    devices.map((d) => (now.part ? partKernel(s.detail, d.index, now.part, now.layer) : null)),
  );
  const first = $derived(kernels.find((k) => k !== null) ?? null);
  const time = $derived(first ? kernelTime(first) : null);
  const exchange = $derived(now.part === 'share');
  const busyOf = (card: number) => {
    const b = s.detail?.busy[card];
    return b ? { xve: b.xve_busy, xmx: b.xmx_busy } : null;
  };
  const noCounters = $derived(
    s.detail !== null && devices.some((d) => !d.busy_counters || s.detail?.busy[d.index] == null),
  );
  const step = $derived(s.step);
  const others = $derived((step?.streams ?? 1) - 1);
  const bandwidth = $derived(devices[0]?.bandwidth_measured_gbps ?? null);

  function state(i: number): string {
    const k = kernels[i];
    if (!now.part) return 'waiting';
    if (exchange) return 'sending results';
    if (!k) return 'resting';
    const d = devices[i]!;
    const working = Math.min(d.xe_cores, k.work_groups);
    return `${working} of ${d.xe_cores} cores working`;
  }
</script>

<aside class="gpu" aria-label="On the graphics cards">
  <div class="spread">
    <h3>On the graphics cards</h3>
    <span class="lbl">right now</span>
  </div>
  <p class="say">{now.say}</p>

  {#if devices.length === 0}
    <p class="lbl">
      The server does not describe its cards (no /xenithium/v1/devices), so they are not drawn.
    </p>
  {/if}
  <div class="cards">
    {#each devices as d, i (d.index)}
      {@const k = kernels[i]}
      <div class="card-row">
        <div class="spread name">
          <b>Card {d.index + 1} · {shortName(d.name)}</b>
          <span class="lbl">{state(i)}</span>
        </div>
        <CoreGrid
          device={d}
          groups={k && !exchange ? k.work_groups : 0}
          role={roleOf(k?.kind ?? null)}
          engines={s.detailed}
          busy={busyOf(d.index)}
          matrix={now.matrix}
          tile={s.detailed ? 18 : 16}
        />
      </div>
      {#if i < devices.length - 1}
        <div class={['link', exchange && 'on']} aria-hidden="true"></div>
      {/if}
    {/each}
  </div>

  <p class="lbl">
    {#if s.detailed}
      Each tile is one <Term term="core" text="Xe core" />: top row vector engines, bottom row matrix engines
      ({devices[0]?.xve_per_core ?? 8} and {devices[0]?.xmx_per_core ?? '?'} per core). Colour says what it reads:
      <span class="sw" style:background="var(--data-weights-prompts)"></span> weights,
      <span class="sw" style:background="var(--data-kv-cache)"></span> memory of earlier words,
      <span class="sw" style:background="var(--data-other)"></span> other. Which cores work is ~ modelled from the
      launch shape.
    {:else}
      Each square is one <Term term="core" /> of the card. Filled squares are working.
    {/if}
  </p>
  {#if s.detailed && noCounters}
    <p class="note">
      <b class="t-warning">! Card busy counters are not readable,</b> so engine use per core is hidden. Times are
      still measured.
    </p>
  {/if}

  <div class="speed">
    {#if time && now.part !== null}
      <span>
        This part takes <b class="num">{f.int(time.us)} µs</b>{#if time.ratio !== null}, {f.fixed(
            time.ratio,
            2,
          )} × the fastest the memory allows{/if}.
      </span>
      {#if time.ratio !== null}
        <div class="meter" aria-hidden="true">
          <i style:left="{Math.max(0, Math.min(98, (time.ratio - 1) * 100))}%"></i>
          <span class="lbl from">1.0 ×: as fast as possible</span>
          <span class="lbl to">2 ×</span>
        </div>
      {/if}
    {:else if now.part === null}
      <span>The cards are not involved in this part.</span>
    {:else if s.detail === null}
      <span class="lbl">Loading this step's kernel times…</span>
    {:else}
      <span class="lbl">This step has no kernel for this part.</span>
    {/if}
    {#if step}
      <span class="lbl">
        This whole step took <b class="num">{f.fixed(step.step_ms, 1)} ms</b> on the cards{#if step.phase === 'decode' && others > 0},
          shared with {f.plural(others, 'other conversation')}{/if}.{#if s.slower !== null && !s.still}
          You are watching it about {f.int(s.slower)} × slower.{/if}
      </span>
    {/if}
  </div>

  {#if s.detailed}
    <div class="why">
      <b>Behind the scenes</b>
      <dl>
        {#if first && time}
          <dt>Kernel</dt>
          <dd class="mono">{first.name}</dd>
          <dt>Time, card 1</dt>
          <dd class="num">
            {f.fixed(time.us, 1)} µs{time.ratio !== null ? ` · ${f.fixed(time.ratio, 2)} × floor` : ''}
          </dd>
          {#if time.ratio !== null}
            <dt>Floor</dt>
            <dd>bytes read ÷ {bandwidth === null ? '?' : f.int(bandwidth)} GB/s (measured)</dd>
          {/if}
          {#if first.work_groups > 0}
            <dt>Launch</dt>
            <dd class="num">{f.int(first.work_groups)} work-groups on {devices[0]?.xe_cores ?? '?'} cores</dd>
          {/if}
          <dt>Source</dt>
          <dd>Level Zero timestamps; ~ cores modelled</dd>
        {:else}
          <dt>Where</dt>
          <dd>{now.part === null ? 'host CPU' : 'no kernel recorded'}</dd>
          <dt>Source</dt>
          <dd>engine trace</dd>
        {/if}
      </dl>
    </div>
  {/if}
</aside>

<style>
  .gpu {
    border: 1px solid var(--line-rule);
    border-radius: 10px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    background: var(--white);
    min-width: 0;
  }
  h3 {
    margin: 0;
    font-size: 15px;
  }
  .say {
    font-family: var(--serif);
    font-size: 15.5px;
    line-height: 1.45;
    min-height: 46px;
  }
  .cards {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card-row {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .name {
    font-size: 12.5px;
  }
  .name b {
    font-weight: 650;
  }
  .link {
    height: 2px;
    border-radius: 2px;
    background: var(--line-soft);
    margin: 0 30%;
  }
  .link.on {
    height: 4px;
    background: repeating-linear-gradient(90deg, var(--ink) 0 8px, transparent 8px 14px);
  }
  .sw {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 2px;
  }
  .note {
    font-size: 12.5px;
    background: var(--warning-bg);
    border-radius: 8px;
    padding: 6px 10px;
  }
  .speed {
    display: flex;
    flex-direction: column;
    gap: 5px;
    border-top: 1px solid var(--line-soft);
    padding-top: 10px;
    font-size: 13px;
  }
  .meter {
    height: 8px;
    border-radius: 4px;
    background: var(--line-soft);
    position: relative;
    margin-bottom: 14px;
  }
  .meter i {
    position: absolute;
    top: -3px;
    width: 3px;
    height: 14px;
    background: var(--ink);
    border-radius: 1px;
    transition: left var(--slow) var(--ease);
  }
  .meter .lbl {
    position: absolute;
    top: 10px;
    font-size: 11px;
  }
  .from {
    left: 0;
  }
  .to {
    right: 0;
  }
  .why {
    background: var(--fill-inset);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
  }
  dl {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 3px 12px;
    margin: 4px 0 0;
  }
  dt {
    color: var(--muted);
  }
  dd {
    margin: 0;
    font-variant-numeric: tabular-nums;
  }
</style>
