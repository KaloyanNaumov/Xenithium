<script lang="ts">
  /** Stop 3: the climb through the layers, and the moves each layer makes, from the step's captured layers. */
  import * as f from '../../lib/format/format.ts';
  import { attentionOf, nearestLayer, prose, type Move } from '../../lib/logic/trace.ts';
  import type { TraceState } from '../../screens/trace.svelte.ts';
  import Term from './Term.svelte';

  let { s }: { s: TraceState } = $props();

  const shape = $derived(s.shape!);
  const n = $derived(shape.layers.length);
  const L = $derived(s.layerNow);
  const moe = $derived(shape.experts > 0);
  const attnCount = $derived(shape.layers.filter((l) => l.kind === 'attention').length);
  const gdnCount = $derived(n - attnCount);
  const move = $derived<Move>(
    s.moveNow === 'look' && attnCount === 0
      ? 'notes'
      : s.moveNow === 'notes' && gdnCount === 0
        ? 'look'
        : s.moveNow,
  );
  const level = $derived(s.detail?.level ?? s.request?.level ?? 'light');

  const moves = $derived(
    (
      [
        ['look', '1a · Look back', attnCount > 0],
        ['notes', gdnCount > 0 && attnCount > 0 ? '1b · Or update notes' : '1 · Update notes', gdnCount > 0],
        ['ask', moe ? '2 · Ask specialists' : '2 · Small network', true],
        ['share', 'Cards combine', true],
      ] as const
    ).filter((m) => m[2]),
  );

  const layerOf = (l: number | null) =>
    l === null ? null : (s.detail?.layers.find((x) => x.layer === l) ?? null);

  // look back
  const lookLayer = $derived(nearestLayer(shape, L, 'attention'));
  const attention = $derived.by(() => {
    const layer = layerOf(lookLayer);
    if (!layer) return null;
    return attentionOf(layer, s.focusRow, s.context.length);
  });
  const focusText = $derived(s.step?.rows[s.focusRow]?.text ?? '');
  const cached = $derived(s.tokens?.cached_tokens ?? 0);
  const words = $derived.by(() => {
    if (!attention) return [];
    const out: { text: string; w: number; at: number }[] = [];
    const memory = attention.slice(0, cached).reduce((a, v) => a + v, 0);
    if (cached > 0) out.push({ text: `⟨${cached} from memory⟩ `, w: memory, at: -1 });
    s.context.forEach((t, j) => {
      if (t !== null) out.push({ text: t.replace(/\n/g, ' ⏎ '), w: attention[j] ?? 0, at: j });
    });
    return out;
  });
  const most = $derived(
    words
      .filter((w) => w.at >= 0 && w.at < s.context.length - 1 && w.text.trim() !== '')
      .toSorted((a, b) => b.w - a.w)
      .slice(0, 3)
      .map((w) => prose(w.text)),
  );

  // notes
  const notesLayer = $derived(nearestLayer(shape, L, 'gdn'));
  const delta = $derived(layerOf(notesLayer)?.state?.delta_norm ?? null);
  const deltaMax = $derived(delta ? Math.max(...delta, 1e-9) : 1);

  // specialists
  const router = $derived(layerOf(L)?.router?.[s.focusRow] ?? null);
  const asked = $derived(new Set(router?.experts.map(([e]) => e) ?? []));
  const placement = $derived(
    shape.expert_placement.length > 0
      ? shape.expert_placement
      : [{ card: 0, first: 0, last: Math.max(0, shape.experts - 1) }],
  );
  const cards = $derived(s.devices?.length ?? s.request?.cards ?? 1);

  function tower(l: number) {
    const at = shape.layers[l - 1]?.kind === 'attention';
    const passed = l <= L;
    return {
      fill: passed ? (at ? 'var(--data-kv-cache)' : 'var(--data-other)') : 'var(--white)',
      opacity: passed ? (l === L ? 1 : 0.55) : 1,
      stroke: l === L ? 'var(--data-decode-model)' : at ? 'var(--data-kv-cache-soft)' : 'var(--line-rule)',
      width: l === L ? 1.8 : 0.8,
    };
  }
  const H = 250;
</script>

<div class="think">
  <div class="tower-col">
    <div class="lbl">Layer <b class="ink num">{L}</b> of {n}</div>
    <svg viewBox="-2 -2 52 {H + 6}" width="70" height="300" role="group" aria-label="The layers">
      {#each shape.layers as layer, i (i)}
        {@const l = i + 1}
        {@const t = tower(l)}
        <rect
          role="button"
          tabindex="-1"
          aria-label="Layer {l}: {layer.kind === 'attention'
            ? 'looks back at earlier words'
            : 'updates its notebook'}"
          x="0"
          y={(n - l) * (H / n)}
          width={layer.kind === 'attention' ? 46 : 40}
          height={H / n - 1.2}
          rx="1.5"
          fill={t.fill}
          fill-opacity={t.opacity}
          stroke={t.stroke}
          stroke-width={t.width}
          onclick={() => s.pickLayer(l)}
          onkeydown={(e) => e.key === 'Enter' && s.pickLayer(l)}
        >
          <title>
            Layer {l}: {layer.kind === 'attention' ? 'looks back at earlier words' : 'updates its notebook'}
          </title>
        </rect>
      {/each}
    </svg>
    <div class="lbl key">
      {#if attnCount > 0}<span style:color="var(--data-kv-cache)">■</span> look-back layer<br />{/if}
      {#if gdnCount > 0}<span style:color="var(--data-other)">■</span> notebook layer{/if}
    </div>
    <div class="row layer-keys">
      <button
        class="btn small"
        type="button"
        aria-label="Layer below"
        disabled={L <= 1}
        onclick={() => s.pickLayer(L - 1)}
      >
        ▼
      </button>
      <button
        class="btn small"
        type="button"
        aria-label="Layer above"
        disabled={L >= n}
        onclick={() => s.pickLayer(L + 1)}
      >
        ▲
      </button>
    </div>
  </div>

  <div class="moves">
    <div class="subtabs" role="group" aria-label="Move">
      {#each moves as [k, label] (k)}
        <button type="button" aria-pressed={move === k} onclick={() => s.pickMove(k)}>{label}</button>
      {/each}
    </div>

    {#if move === 'look'}
      <p class="say-s">
        In a <Term term="layer" text="look-back layer" /> (layer {lookLayer}), working on
        <span class="chip now">{prose(focusText) || '␠'}</span>, the model pays most attention to:
        <b>{most.length > 0 ? most.join(', ') : '…'}</b>.
      </p>
      {#if level === 'light'}
        <p class="lbl">Attention is not captured at the light level.</p>
      {:else if attention === null}
        <p class="lbl">
          {s.detail ? 'This layer has no attention capture for this step.' : 'Loading this step…'}
        </p>
      {:else}
        <p class="lbl">The thicker the line under a word, the more attention it gets.</p>
        <div class="words">
          {#each words as w, i (i)}
            {@const px = Math.max(1, Math.round(w.w * 70))}
            <span
              class={['word', w.at < 0 && 'memo']}
              title="{f.fixed(w.w * 100, 1)}% of the attention"
              style:box-shadow="inset 0 -{px}px 0 var(--data-kv-cache-soft), inset 0 -{Math.min(
                4,
                Math.max(1, Math.round(w.w * 40)),
              )}px 0 var(--data-kv-cache)"
            >
              {w.text}
            </span>
          {/each}
        </div>
      {/if}
      <p class="lbl">
        Only {attnCount} of the {n} layers look back like this. They read earlier words from <Term
          term="memory"
        />, so nothing is reread.
      </p>
    {:else if move === 'notes'}
      <p class="say-s">
        {#if attnCount > 0}Most layers don't look back at every word.{/if} They keep a small <Term
          term="notebook"
        /> of fixed size and update it with each new word. That is why long conversations stay fast.
      </p>
      <div class="row notes">
        {#if delta}
          <svg
            width="150"
            height="150"
            viewBox="0 0 {Math.ceil(Math.sqrt(delta.length)) * 10} {Math.ceil(
              delta.length / Math.ceil(Math.sqrt(delta.length)),
            ) * 10}"
            role="img"
            aria-label="The notebook of layer {notesLayer}, {delta.length} parts"
          >
            {#each delta as d, i (i)}
              {@const cols = Math.ceil(Math.sqrt(delta.length))}
              <rect
                x={(i % cols) * 10}
                y={Math.floor(i / cols) * 10}
                width="9"
                height="9"
                fill="var(--data-other)"
                fill-opacity={0.08 + 0.9 * (d / deltaMax)}
              >
                <title>Part {i + 1}: changed {f.fixed(d, 3)}</title>
              </rect>
            {/each}
          </svg>
          <p class="lbl narrow">
            Layer {notesLayer}'s notebook, one square per head. The darker the square, the more this word
            changed it. The notebook stays the same size whether the conversation has 10 words or 100,000.
          </p>
        {:else}
          <p class="lbl narrow">
            {level === 'light'
              ? "The notebook's changes are not captured at the light level."
              : s.detail
                ? 'This layer has no state capture for this step.'
                : 'Loading this step…'}
            The notebook stays the same size whether the conversation has 10 words or 100,000. Each word changes
            a few of its entries: it forgets a little and writes a little.
          </p>
        {/if}
      </div>
    {:else if move === 'ask'}
      {#if !moe}
        <p class="say-s">
          This model has no specialists: every word goes through the same small network in each layer, {f.int(
            shape.hidden_size,
          )} numbers wide{#if shape.intermediate_size}, widened to {f.int(shape.intermediate_size)} and back{/if}.
          {#if cards > 1}The cards share its weights.{/if}
        </p>
      {:else}
        <p class="say-s">
          Each layer has <b>{f.int(shape.experts)} <Term term="specialist" text="specialists" /></b>. A router
          sends the word to the <b>{shape.experts_per_token}</b> that fit it best{#if shape.shared_experts > 0},
            plus {shape.shared_experts === 1 ? 'one that is' : `${shape.shared_experts} that are`} always asked{/if}.
          Only those do any work, so a very large model can still answer quickly.
        </p>
        {#if router === null}
          <p class="lbl">
            {s.detail ? 'The router picks were not captured for this row.' : 'Loading this step…'}
          </p>
        {/if}
        <svg
          viewBox="0 0 {placement.length * 150} {Math.ceil(
            Math.max(...placement.map((p) => p.last - p.first + 1)) / 16,
          ) *
            11.5 +
            18}"
          width="100%"
          role="img"
          aria-label="{shape.experts} specialists in layer {L}, {asked.size} asked"
        >
          {#each placement as p (p.card)}
            {@const x0 = placement.indexOf(p) * 150}
            <text x={x0} y="10" font-size="10.5" fill="var(--muted)">on card {p.card + 1}</text>
            {#each { length: p.last - p.first + 1 } as _, i (i)}
              {@const e = p.first + i}
              {@const on = asked.has(e)}
              <circle
                cx={x0 + 5 + (i % 16) * 8.5}
                cy={22 + Math.floor(i / 16) * 11.5}
                r={on ? 4 : 2.6}
                fill={on ? 'var(--data-weights-prompts)' : 'var(--white)'}
                stroke={on ? 'var(--data-weights-prompts)' : 'var(--line-control)'}
                stroke-width="0.8"
              >
                <title>Specialist {e}{on ? ': asked' : ''}</title>
              </circle>
            {/each}
          {/each}
        </svg>
      {/if}
    {:else}
      {#if cards > 1}
        <p class="say-s">
          The model is split across {cards} cards, so each card did part of every layer. Before the next layer,
          they send each other their partial results over the PCIe link and add them up. It is quick, but the cores
          wait while it happens.
        </p>
        <div class="row">
          {#each { length: cards } as _, c (c)}
            <span class="box">card {c + 1}</span>
            {#if c < cards - 1}<span aria-hidden="true">⇄</span>{/if}
          {/each}
        </div>
      {:else}
        <p class="say-s">This model runs on one card, so there is nothing to combine between layers.</p>
      {/if}
    {/if}
  </div>
</div>

<style>
  .think {
    display: grid;
    grid-template-columns: 96px minmax(0, 1fr);
    gap: 16px;
  }
  .tower-col {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .tower-col rect {
    cursor: pointer;
  }
  .ink {
    color: var(--ink);
  }
  .key {
    font-size: 11.5px;
    line-height: 1.3;
  }
  .layer-keys .btn {
    min-height: 26px;
    padding: 0 8px;
  }
  .moves {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
  }
  .subtabs {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .subtabs button {
    font: inherit;
    font-size: 13px;
    border: 1px solid var(--line-control);
    background: var(--white);
    border-radius: 999px;
    padding: 3px 11px;
    cursor: pointer;
    color: var(--ink-2);
  }
  .subtabs button[aria-pressed='true'] {
    border-color: var(--ink);
    background: var(--ink);
    color: var(--white);
  }
  .say-s {
    font-size: 15px;
  }
  .say-s .chip {
    margin: 0;
  }
  .words {
    line-height: 2.1;
  }
  .word {
    font-family: var(--serif);
    font-size: 18px;
    padding: 0 1px;
    border-radius: 3px;
    white-space: pre-wrap;
  }
  .memo {
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--muted);
  }
  .narrow {
    max-width: 300px;
  }
  .notes {
    gap: 14px;
  }
  .box {
    border: 1px solid var(--line-control);
    border-radius: 8px;
    padding: 8px 12px;
  }
  @media (max-width: 560px) {
    .think {
      grid-template-columns: 1fr;
    }
    .tower-col svg {
      display: none;
    }
  }
</style>
