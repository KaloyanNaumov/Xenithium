<script lang="ts">
  /** What the machine will look like with the draft: VRAM by part per card, what stops the load, and the command. */
  import type { Plan } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { planSummary, refusedBeforePlanning, type Problem } from '../lib/logic/settings.ts';
  import Alert from './Alert.svelte';
  import CopyButton from './CopyButton.svelte';
  import ExpertsPanel from './ExpertsPanel.svelte';
  import PlanBar from './PlanBar.svelte';

  interface Props {
    plan: Plan | null;
    planning: boolean;
    /** The plan could not run at all */
    planError: string | null;
    /** Why the engine cannot serve this model: nothing is planned */
    unservable: string | null;
    /** The plan's problems not already shown on the selected setting's card */
    problems: Problem[];
    /** Values wait to be valid: the plan shows the last valid ones */
    waiting: boolean;
    /** The card's short name, from this machine */
    cardName: string;
    /** The button the command belongs to */
    startLabel: string;
    /** KV lending is read by this model and on: its free pages hold cold experts */
    lending: boolean;
    /** The hot-expert count is read by this model */
    canSetHot: boolean;
    onfix: (key: string, value: string) => void;
    ongoto: (key: string) => void;
  }
  let {
    plan,
    planning,
    planError,
    unservable,
    problems,
    waiting,
    cardName,
    startLabel,
    lending,
    canSetHot,
    onfix,
    ongoto,
  }: Props = $props();

  const summary = $derived(plan ? planSummary(plan) : null);
  const drawn = $derived(plan !== null && !refusedBeforePlanning(plan));
</script>

<section class="card plan" aria-label="Memory plan">
  <div class="spread">
    <h2>Memory plan, per card</h2>
    {#if unservable}
      <span class="sum t-error" role="status">× Not planned</span>
    {:else if summary}
      <span class={['sum num', `t-${summary.level}`]} role="status">
        {{ ok: '✓', warning: '!', error: '×' }[summary.level]}
        {summary.level === 'error' ? 'Will not load' : summary.text}{planning ? ' · updating…' : ''}
      </span>
    {:else if planning}
      <span class="lbl" role="status">planning…</span>
    {/if}
  </div>
  {#if unservable}
    <Alert
      level="error"
      title="The engine cannot serve this model"
      text="{unservable}. Choose another model above; its settings can still be read and saved here."
    />
  {:else}
    {#if planError}<Alert level="error" title="The plan did not run" text={planError} />{/if}
    <!-- What stops the load, with its fixes, also when it belongs to another setting than the one open. -->
    {#each problems as p (p.text)}
      <Alert level={p.level} title={p.text}>
        {#snippet actions()}
          {#each p.fixes as fix (fix.label)}
            <button type="button" class="btn small" onclick={() => onfix(fix.key, fix.value)}>
              {fix.label}
            </button>
          {/each}
          {#if p.setting}
            {@const key = p.setting}
            <button type="button" class="btn small" onclick={() => ongoto(key)}>Go to setting</button>
          {/if}
        {/snippet}
      </Alert>
    {/each}
    {#if waiting}
      <Alert
        level="neutral"
        title="The plan waits for a valid value"
        text="It shows the last values that were valid."
      />
    {/if}
    {#if plan && drawn}
      <PlanBar {plan} />
      <span class="lbl num">
        {f.gib(plan.cards[0]?.usable_gib)} usable per {cardName} · host RAM pinned
        {f.gib(plan.host.pinned_gib)} of {f.gib(plan.host.free_gib, 0)} free · prefix cache {f.gib(
          plan.host.prefix_cache_gib,
          0,
        )} in host RAM
      </span>
      {#if plan.experts}
        <ExpertsPanel {plan} experts={plan.experts} {lending} {canSetHot} {onfix} {ongoto} />
      {/if}
      <div class="cmd">
        <div class="spread cmd-head">
          <span class="lbl"><b>Command</b> exactly what {startLabel} will run</span>
          <CopyButton text={plan.command} what="command" small />
        </div>
        <code class="mono">{plan.command}</code>
      </div>
    {/if}
  {/if}
</section>

<style>
  .plan {
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
  }
  .sum {
    font-size: 13.5px;
    font-weight: 600;
  }
  .cmd {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 4px;
    min-width: 0;
  }
  .cmd-head {
    align-items: center;
  }
  .cmd b {
    color: var(--ink);
  }
  /* A long command wraps inside the card at any width: paths and flags break where they must. */
  code {
    display: block;
    min-width: 0;
    max-width: 100%;
    background: var(--night);
    color: var(--on-dark);
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 12.5px;
    line-height: 1.6;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
</style>
