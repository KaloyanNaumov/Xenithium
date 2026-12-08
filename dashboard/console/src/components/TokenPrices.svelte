<script lang="ts">
  /** The opt-in way to work out cost: a price list per 1M tokens, set beside what the electricity cost. */
  import { token } from '../design/tokens.gen.ts';
  import type { ListPrices, PowerToday, Tariff } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { listPrices, parseAmount, tokenCost } from '../lib/logic/cost.ts';
  import Alert from './Alert.svelte';

  interface Props {
    tariff: Tariff;
    today: PowerToday;
    /** Returns an error to show, or null when it was saved */
    onsave: (p: ListPrices) => Promise<string | null>;
  }
  let { tariff, today, onsave }: Props = $props();

  let wrong = $state<keyof ListPrices | null>(null);
  let error = $state<string | null>(null);

  const cur = $derived(tariff.currency);
  const list = $derived(listPrices(tariff.token_prices));
  const mine = $derived(today.token_cost);
  const power = $derived(tokenCost(today.tokens, today.prices_per_1m));

  const FIELDS: { key: keyof ListPrices; name: string; hint: string }[] = [
    { key: 'input', name: 'Input', hint: '' },
    { key: 'input_cached', name: 'Input, cached', hint: 'as input' },
    { key: 'output', name: 'Output', hint: '' },
  ];

  const rows = $derived([
    {
      name: 'Input',
      colour: token['data-weights-prompts'],
      tokens: today.tokens.prompt_read,
      price: list?.prompt_read ?? null,
      mine: mine?.input ?? null,
      per: today.prices_per_1m.prompt_read,
      power: power.input,
    },
    {
      name: 'Input, cached',
      colour: token['data-kv-cache'],
      tokens: today.tokens.prompt_cached,
      price: list?.prompt_cached ?? null,
      mine: mine?.input_cached ?? null,
      per: today.prices_per_1m.prompt_cached,
      power: power.input_cached,
    },
    {
      name: 'Output',
      colour: token['data-decode-model'],
      tokens: today.tokens.output,
      price: list?.output ?? null,
      mine: mine?.output ?? null,
      per: today.prices_per_1m.output,
      power: power.output,
    },
  ]);

  async function save(key: keyof ListPrices, text: string): Promise<void> {
    const clear = text.trim() === '';
    const n = parseAmount(text);
    if (n === null && !clear) {
      wrong = key;
      return;
    }
    wrong = null;
    error = await onsave({ ...tariff.token_prices, [key]: n });
  }
</script>

<section class="card pad" aria-label="Token prices">
  <div class="spread">
    <h2>Your token prices</h2>
    <span class="lbl">per 1M tokens, {cur}</span>
  </div>
  {#if error}<Alert level="error" title="Not saved" text={error} />{/if}
  <div class="row fields">
    {#each FIELDS as x (x.key)}
      {@const v = tariff.token_prices[x.key]}
      <label class="field">
        {x.name}
        <input
          class="inp num"
          inputmode="decimal"
          value={v === null ? '' : f.money(v, cur)}
          placeholder={x.hint}
          aria-invalid={wrong === x.key}
          onchange={(e) => save(x.key, e.currentTarget.value)}
        />
        {#if wrong === x.key}<span class="t-error">× Enter a number, for example 0.50.</span>{/if}
      </label>
    {/each}
    <span class="lbl note">Leave "Input, cached" empty to charge cached tokens as input.</span>
  </div>
  {#if !list}
    <Alert
      level="neutral"
      title="Enter the input and output prices to use them"
      text="Until then cost stays by electricity."
    />
  {:else}
    <div class="scroll-x">
      <table class="t">
        <thead>
          <tr>
            <th>Tokens today</th>
            <th class="r">Count</th>
            <th class="r">Your price per 1M</th>
            <th class="r">At your prices</th>
            <th class="r">~ Electricity per 1M</th>
            <th class="r">~ Electricity</th>
          </tr>
        </thead>
        <tbody>
          {#each rows as r (r.name)}
            <tr>
              <td><i class="sw" style:background={r.colour}></i>{r.name}</td>
              <td class="r">{f.compact(r.tokens)}</td>
              <td class="r">{f.money(r.price, cur)}</td>
              <td class="r"><b>{f.money(r.mine, cur)}</b></td>
              <td class="r">{f.estimate(f.money(r.per, cur))}</td>
              <td class="r">{f.estimate(f.money(r.power, cur))}</td>
            </tr>
          {/each}
          <tr>
            <td>All three</td>
            <td class="r"></td>
            <td class="r"></td>
            <td class="r"><b>{f.money(mine?.total, cur)}</b></td>
            <td class="r"></td>
            <td class="r">{f.estimate(f.money(power.total, cur))}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <span class="lbl num">
      The electricity column covers serving only. With idle time, today's electricity is
      {f.money(today.energy_cost, cur)}. The daily budget stays on electricity.
    </span>
  {/if}
</section>

<style>
  .fields {
    align-items: flex-start;
    gap: 10px;
  }
  .fields .inp {
    width: 120px;
    color: var(--ink);
  }
  .note {
    align-self: center;
    padding-top: 18px;
  }
</style>
