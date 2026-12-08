<script lang="ts">
  /** A MoE model's routed experts: how many sit in VRAM and in host RAM, what one costs on each side, and a calculator
   * that moves some to host RAM by setting the hot-expert count. */
  import SplitBar from '../lib/charts/SplitBar.svelte';
  import type { Plan, PlanExperts } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import {
    EXPERT_STEP,
    expertLines,
    expertMove,
    expertSegments,
    expertsMovable,
    HOT_EXPERTS_KEY,
    KV_LEND_KEY,
  } from '../lib/logic/settings.ts';

  interface Props {
    plan: Plan;
    /** The plan's experts (the caller has checked the plan has them) */
    experts: PlanExperts;
    /** KV lending is read by this model and on */
    lending: boolean;
    /** The hot-expert count is read by this model: the calculator can set it */
    canSetHot: boolean;
    onfix: (key: string, value: string) => void;
    ongoto: (key: string) => void;
  }
  let { plan, experts, lending, canSetHot, onfix, ongoto }: Props = $props();

  const e = $derived(experts);
  const lines = $derived(expertLines(plan, lending));
  // XEN_HOT 0 means auto, so at least one expert stays hot.
  const most = $derived(Math.max(0, Math.min(expertsMovable(e), e.hot - 1)));
  const least = $derived(-Math.max(0, e.hot_most - e.hot));
  let asked = $state<number | null>(null);
  const n = $derived(Math.max(least, Math.min(most, asked ?? Math.min(EXPERT_STEP, most))));
  const move = $derived(expertMove(plan, n));
  const summary = $derived(
    e.hot >= e.total ? `All ${f.int(e.total)} in VRAM` : `${f.int(e.hot)} of ${f.int(e.total)} in VRAM`,
  );

  function moveText(): string {
    if (n === 0) return 'Nothing moves.';
    const kv = move.kvTokens === null ? '' : `, about ${f.int(Math.abs(move.kvTokens))} KV tokens`;
    return n > 0
      ? `Frees ${f.gib(move.vramGib, 2)} of VRAM on every card${kv}; pins ${f.gib(move.hostGib, 2)} more host RAM.`
      : `Takes ${f.gib(-move.vramGib, 2)} more VRAM on every card${kv}; frees ${f.gib(-move.hostGib, 2)} of host RAM.`;
  }
</script>

<section class="experts" aria-label="Experts">
  <div class="spread">
    <h3>Experts: VRAM and host RAM</h3>
    <span class="lbl num">{summary}</span>
  </div>
  <SplitBar
    segments={expertSegments(e)}
    format={(x) => f.int(x)}
    height={12}
    ariaLabel="Routed experts by where they sit"
  />
  <dl class="lines">
    {#each lines as l (l.label)}
      <dt>{l.label}</dt>
      <dd class="num">{l.text}</dd>
    {/each}
  </dl>
  {#if canSetHot && (most > 0 || least < 0 || e.hot_asked !== null)}
    <div class="calc">
      <label class="lbl row">
        Move
        <input
          class="inp mono num"
          type="number"
          step={EXPERT_STEP}
          min={least}
          max={most}
          value={n}
          aria-label="Experts to move from VRAM to host RAM (negative: back into VRAM)"
          oninput={(ev) => {
            const v = Number(ev.currentTarget.value);
            asked = Number.isFinite(v) ? Math.round(v) : null;
          }}
        />
        experts to host RAM
      </label>
      <span class="num effect" role="status">{moveText()}</span>
      <div class="row">
        <button
          type="button"
          class="btn small"
          disabled={n === 0 || move.hot < 1}
          onclick={() => onfix(HOT_EXPERTS_KEY, String(move.hot))}
        >
          Keep {f.int(move.hot)} in VRAM
        </button>
        {#if e.hot_asked !== null}
          <button type="button" class="btn small" onclick={() => onfix(HOT_EXPERTS_KEY, '')}>
            Auto (as many as fit)
          </button>
        {/if}
        <button type="button" class="btn small quiet" onclick={() => ongoto(HOT_EXPERTS_KEY)}>
          Hot experts setting
        </button>
        {#if lending}
          <button type="button" class="btn small quiet" onclick={() => ongoto(KV_LEND_KEY)}>
            KV lending
          </button>
        {/if}
      </div>
      <p class="lbl note">
        The freed VRAM stays free until a setting uses it: a larger KV pool, more streams or a longer context.
      </p>
    </div>
  {/if}
</section>

<style>
  .experts {
    display: flex;
    flex-direction: column;
    gap: 10px;
    border-top: 1px solid var(--line-soft);
    padding-top: 12px;
    min-width: 0;
  }
  h3 {
    font-size: 14px;
    font-weight: 650;
  }
  .lines {
    display: grid;
    grid-template-columns: max-content minmax(0, 1fr);
    gap: 4px 14px;
    font-size: 13px;
    margin: 0;
  }
  dt {
    color: var(--ink-2);
    font-weight: 600;
  }
  dd {
    margin: 0;
  }
  .calc {
    display: flex;
    flex-direction: column;
    gap: 8px;
    background: var(--fill-inset);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .calc label {
    gap: 8px;
  }
  .calc .inp {
    width: 110px;
  }
  .effect {
    font-size: 13px;
  }
  .note {
    margin: 0;
  }
</style>
