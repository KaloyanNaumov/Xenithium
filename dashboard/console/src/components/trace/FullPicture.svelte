<script lang="ts">
  /** View 2's card: the step's header and controls, the flow with its maths panels, and the cards' lane. */
  import * as f from '../../lib/format/format.ts';
  import type { TraceState } from '../../screens/trace.svelte.ts';
  import Flow from './Flow.svelte';
  import Lane from './Lane.svelte';
  import Maths from './Maths.svelte';
  import Seg from './Seg.svelte';

  let { s }: { s: TraceState } = $props();

  const step = $derived(s.step!);
  const kept = $derived(step.drafts.filter((d) => d.accepted).length);
  const title = $derived(
    step.phase !== 'decode'
      ? `Step ${step.step}, prefill: ${f.plural(step.rows.length, 'prompt token')}`
      : `Step ${step.step}: ${f.plural(step.rows.length, 'row')}${step.drafts.length ? `, ${kept} of ${step.drafts.length} guesses kept` : ''}`,
  );
  const sub = $derived(
    `${f.fixed(step.step_ms, 1)} ms on the cards${step.phase === 'decode' ? ` · ${f.plural(step.streams, 'stream')} in this step` : ''}`,
  );
  const level = $derived(s.request?.level ?? s.level);
</script>

<section class={['card', 'full']} aria-label="Full picture">
  <div class="row top">
    <b class="ttl">{title}</b>
    <span class="lbl num">{sub}</span>
    <span class="row end">
      <button class="btn small" type="button" disabled={s.cur === 0} onclick={() => s.goStep(s.cur - 1)}>
        ◀ Step
      </button>
      <button class="btn small" type="button" onclick={() => s.replay()}>Replay</button>
      <button
        class="btn small"
        type="button"
        disabled={s.cur >= s.shown - 1}
        onclick={() => s.goStep(s.cur + 1)}
      >
        Step ▶
      </button>
      <button class="btn quiet small to" type="button" onclick={() => s.toGuided()}>
        Explain this in plain words →
      </button>
    </span>
  </div>

  <div class="ctl">
    <label>
      Temperature
      <span class="row nw">
        <input type="range" min="0.1" max="2" step="0.1" bind:value={s.temperature} class="w130" />
        <b class="num ink v">{f.fixed(s.temperature, 1)}</b>
      </span>
    </label>
    <div class="lab">
      <span>Sampling</span>
      <span class="row nw">
        <Seg
          label="Sampling"
          options={[
            ['k', 'top-k'],
            ['p', 'top-p'],
          ]}
          value={s.cut}
          onpick={(v) => {
            s.cut = v;
            s.cutValue = v === 'k' ? 0.25 : 0.95;
          }}
        />
        <input
          type="range"
          min="0.05"
          max="1"
          step="0.05"
          bind:value={s.cutValue}
          class="w110"
          aria-label={s.cut === 'p' ? 'Top-p' : 'Top-k'}
        />
        <b class="num ink v">{s.cut === 'p' ? f.fixed(s.cutValue, 2) : Math.round(s.cutValue * 20)}</b>
      </span>
    </div>
    <div class="lab">
      <span>Capture</span>
      <Seg
        label="Capture level"
        options={[
          ['light', 'Light'],
          ['full', 'Full'],
        ]}
        value={level}
        onpick={(v) => s.setLevel(v)}
      />
    </div>
    <button class="btn small focus" type="button" aria-pressed={s.focus} onclick={() => (s.focus = !s.focus)}>
      Focus <kbd>f</kbd>
    </button>
    <span class="lbl keys">
      <kbd>←</kbd> <kbd>→</kbd> step · <kbd>↑</kbd> <kbd>↓</kbd> layer · <kbd>h</kbd> head · <kbd>e</kbd>
      <kbd>a</kbd>
      <kbd>x</kbd> <kbd>p</kbd> open the maths · <kbd>esc</kbd> close
    </span>
  </div>

  {#if s.shape}
    <div class="stagewrap">
      <Flow {s} />
      {#if s.maths}<Maths {s} />{/if}
    </div>
    <div class="legend">
      <span><span class="sw grad"></span> rows of numbers</span>
      <span>
        <span class="sw" style:background="var(--data-decode-model)"></span> queries and the model's picks
      </span>
      <span>
        <span class="sw" style:background="var(--data-kv-cache)"></span> keys, values and the KV cache
      </span>
      <span>
        <span class="sw" style:background="var(--data-weights-prompts)"></span>
        {s.shape.experts > 0 ? 'expert weights' : 'feed-forward weights'}
      </span>
      <span>
        <svg width="24" height="8" aria-hidden="true">
          <line x1="0" x2="24" y1="4" y2="4" stroke="var(--data-other)" stroke-dasharray="4 3" />
        </svg> residual stream
      </span>
      <span>● norm or add</span><span>⌕ open the maths</span>
      <span class="src">engine trace · {level} · request {s.request?.id ?? ''}</span>
    </div>
    <Lane {s} />
  {:else}
    <p class="lbl">
      The server does not describe the model's layers (its shape on /v1/models/{'{id}'}), so the flow cannot
      be drawn.
    </p>
  {/if}
</section>

<style>
  .full {
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .top {
    gap: 6px 14px;
  }
  .ttl {
    font-size: 15px;
  }
  .end {
    margin-left: auto;
    gap: 6px;
  }
  .to {
    color: var(--link);
  }
  .ctl {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 18px;
    align-items: center;
  }
  .ctl label,
  .lab {
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-size: 12.5px;
    color: var(--muted);
  }
  .nw {
    flex-wrap: nowrap;
  }
  .w130 {
    width: 130px;
    accent-color: var(--data-decode-model);
  }
  .w110 {
    width: 110px;
    accent-color: var(--data-decode-model);
  }
  .ink {
    color: var(--ink);
  }
  .v {
    min-width: 30px;
  }
  .focus {
    align-self: flex-end;
  }
  .keys {
    align-self: flex-end;
    margin-left: auto;
  }
  .stagewrap {
    position: relative;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 16px;
    font-size: 12.5px;
    color: var(--ink-2);
    align-items: center;
  }
  .sw {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    vertical-align: -1px;
  }
  .sw.grad {
    width: 22px;
    height: 8px;
    background: linear-gradient(90deg, var(--data-other-soft), var(--data-other));
  }
  .src {
    margin-left: auto;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
  }
  @media (max-width: 900px) {
    .keys {
      display: none;
    }
  }
</style>
