<script lang="ts">
  /** Currency, off-peak hours and the host's figure: the parts of the tariff that rarely change. */
  import type { Currency, Tariff } from '../lib/api/types.ts';
  import { parseAmount } from '../lib/logic/cost.ts';
  import Alert from './Alert.svelte';
  import Dialog from './Dialog.svelte';

  interface Props {
    tariff: Tariff;
    /** Returns an error to show, or null when it was saved */
    onsave: (t: Tariff) => Promise<string | null>;
    onclose: () => void;
  }
  let { tariff, onsave, onclose }: Props = $props();
  const id = $props.id();

  // The dialog opens with the tariff and then belongs to the person typing.
  // svelte-ignore state_referenced_locally
  let currency = $state<Currency>(tariff.currency);
  // svelte-ignore state_referenced_locally
  let offPrice = $state(String(tariff.off_peak.price_per_kwh));
  // svelte-ignore state_referenced_locally
  let from = $state(tariff.off_peak.from);
  // svelte-ignore state_referenced_locally
  let to = $state(tariff.off_peak.to);
  // svelte-ignore state_referenced_locally
  let hostW = $state(String(tariff.host_estimate_w));
  let error = $state<string | null>(null);
  let busy = $state(false);

  async function submit(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    const price = parseAmount(offPrice);
    const watts = parseAmount(hostW);
    if (price === null || watts === null) {
      error = 'Enter the off-peak price and the host power as numbers.';
      return;
    }
    busy = true;
    error = await onsave({
      ...tariff,
      currency,
      off_peak: { ...tariff.off_peak, price_per_kwh: price, from, to },
      host_estimate_w: Math.round(watts),
    });
    busy = false;
    if (error === null) onclose();
  }
</script>

<Dialog title="Tariff" {onclose}>
  <form id="{id}-form" class="stack" onsubmit={submit}>
    {#if error}<Alert level="error" title="Not saved" text={error} />{/if}
    <label class="field">
      Currency
      <select class="inp" bind:value={currency}>
        <option value="USD">USD $</option>
        <option value="EUR">EUR €</option>
        <option value="AZN">AZN ₼</option>
      </select>
    </label>
    <div class="three">
      <label class="field">Off-peak price per kWh<input class="inp num" bind:value={offPrice} /></label>
      <label class="field">From<input class="inp num" type="time" bind:value={from} required /></label>
      <label class="field">To<input class="inp num" type="time" bind:value={to} required /></label>
    </div>
    <label class="field">
      Host power when it cannot be measured, W
      <input class="inp num" bind:value={hostW} />
    </label>
    <p class="lbl">
      Used only where the CPU's RAPL counters are not readable, and always shown with "~". Power-supply losses
      need a wall meter and are not covered. Changing the currency does not convert amounts.
    </p>
  </form>
  {#snippet actions()}
    <button type="button" class="btn" onclick={onclose}>Cancel</button>
    <button type="submit" form="{id}-form" class="btn primary" disabled={busy}>Save tariff</button>
  {/snippet}
</Dialog>

<style>
  .three {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 10px;
  }
  .three .inp {
    width: 100%;
  }
</style>
