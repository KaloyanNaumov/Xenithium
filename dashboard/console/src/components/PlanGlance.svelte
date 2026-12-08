<script lang="ts">
  /** The plan at a glance, in the bar at the bottom of Configure: whether the draft loads, the tightest card's VRAM, and
   * the figures each edit moves, with how far they moved from the saved settings. Visible however far the page scrolls. */
  import SplitBar from '../lib/charts/SplitBar.svelte';
  import type { Plan } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import {
    glanceFacts,
    planSegments,
    planSummary,
    refusedBeforePlanning,
    tightest,
  } from '../lib/logic/settings.ts';

  interface Props {
    plan: Plan | null;
    /** The saved settings' plan: what the figures are compared with */
    saved: Plan | null;
    planning: boolean;
    /** The engine cannot serve this model: nothing is planned */
    unservable: boolean;
    /** Brings the full memory plan into view */
    ondetails: () => void;
  }
  let { plan, saved, planning, unservable, ondetails }: Props = $props();

  const drawn = $derived(plan !== null && !refusedBeforePlanning(plan));
  const summary = $derived(plan ? planSummary(plan) : null);
  const card = $derived(plan && drawn ? tightest(plan) : undefined);
  const facts = $derived(plan && drawn && plan.loads ? glanceFacts(plan, saved) : []);
  const state = $derived.by((): { level: string; text: string } => {
    if (unservable) return { level: 'error', text: '× Not planned' };
    if (!summary) return { level: 'muted', text: planning ? 'Planning…' : 'No plan yet' };
    if (summary.level === 'error') return { level: 'error', text: '× Will not load' };
    if (summary.level === 'warning')
      return { level: 'warning', text: `! Loads, ${f.plural(plan?.problems.length ?? 0, 'warning')}` };
    return { level: 'ok', text: '✓ Loads' };
  });
</script>

<div class="glance">
  <span
    class={['state num', `t-${state.level}`]}
    role="status"
    title={summary?.level === 'error' ? summary.text : undefined}
  >
    {state.text}{planning && summary ? ' · updating…' : ''}
  </span>
  {#if card}
    <div class="mini">
      <SplitBar
        segments={planSegments(card)}
        format={(n) => f.gib(n)}
        height={10}
        legend={false}
        ariaLabel={plan && plan.cards.length > 1 ? `VRAM of the tightest card` : 'VRAM of the card'}
      />
    </div>
  {/if}
  {#if facts.length > 0}
    <dl class="facts">
      {#each facts as x (x.id)}
        <div class="fact">
          <dt class="lbl">{x.label}</dt>
          <dd class="num">
            <b>{x.value}</b>{#if x.delta}<span class="delta" title="against the saved settings">
                {x.delta}
              </span>{/if}
          </dd>
        </div>
      {/each}
    </dl>
  {/if}
  <button type="button" class="link details" onclick={ondetails}>Plan details</button>
</div>

<style>
  .glance {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 16px;
    align-items: center;
    min-width: 0;
  }
  .state {
    font-size: 13.5px;
    font-weight: 650;
    white-space: nowrap;
  }
  .mini {
    flex: 0 1 220px;
    min-width: 120px;
  }
  .facts {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 18px;
    margin: 0;
    flex: 1 1 auto;
  }
  .fact {
    display: flex;
    flex-direction: column;
    line-height: 1.25;
  }
  dt {
    font-size: 11.5px;
  }
  dd {
    margin: 0;
    font-size: 13px;
    white-space: nowrap;
  }
  .delta {
    margin-left: 6px;
    font-size: 12px;
    color: var(--ink-2);
    background: var(--fill-selected);
    border-radius: 4px;
    padding: 0 4px;
  }
  .details {
    margin-left: auto;
    white-space: nowrap;
  }
</style>
