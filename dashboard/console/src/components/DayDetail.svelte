<script lang="ts">
  /** One day of the calendar: what it cost, where the energy went, when, and who used it. */
  import type { Currency, PowerDayDetail } from '../lib/api/types.ts';
  import ChartCard from '../lib/charts/ChartCard.svelte';
  import { LEGEND_PARTS } from '../lib/charts/power-parts.ts';
  import SplitBar from '../lib/charts/SplitBar.svelte';
  import StackedDay from '../lib/charts/StackedDay.svelte';
  import * as f from '../lib/format/format.ts';
  import { dayTitle } from '../lib/logic/calendar.ts';
  import { quarterWatts } from '../lib/logic/cost.ts';
  import Alert from './Alert.svelte';
  import Icon from './Icon.svelte';
  import Tile from './Tile.svelte';

  interface Props {
    day: PowerDayDetail;
    isToday: boolean;
    nowMs: number;
    currency: Currency;
    onclose: () => void;
  }
  let { day, isToday, nowMs, currency, onclose }: Props = $props();

  const byTokens = $derived(day.method === 'tokens');
  const split = $derived(
    LEGEND_PARTS.map((x) => ({
      id: x.split,
      label: `~ ${x.label}`,
      value: day.energy_split_kwh[x.split],
      colour: x.colour,
    })),
  );
  const tokens = $derived(day.tokens.prompt_read + day.tokens.prompt_cached + day.tokens.output);
  const hours = $derived(day.quarters.filter((q) => new Date(q.start_ms).getMinutes() === 0));
</script>

<section class="card panel" aria-label={dayTitle(day.date)}>
  <div class="spread">
    <h2 class="big">{dayTitle(day.date)}{isToday ? ', so far' : ''}</h2>
    <button type="button" class="btn quiet small" onclick={onclose}>
      <Icon name="close" size={14} />Close day
    </button>
  </div>
  {#if !day.complete}
    <Alert
      level="neutral"
      title="Part of this day was not measured"
      text="The console was not running all day, so the true figures are higher."
    />
  {/if}
  <div class="figures">
    <Tile
      frame={false}
      label="Cost"
      value={f.money(day.cost, currency)}
      sub={byTokens
        ? `at your token prices · electricity ${f.money(day.energy_cost, currency)}`
        : 'electricity'}
    />
    <Tile
      frame={false}
      label="Energy"
      value={f.kwh(day.energy_kwh)}
      sub="idle cost {f.money(day.idle_cost, currency)}"
    />
    <Tile frame={false} label="Requests" value={f.int(day.requests)} />
    <Tile
      frame={false}
      label="Tokens"
      value={f.compact(tokens)}
      sub="{f.compact(day.tokens.prompt_read)} read · {f.compact(
        day.tokens.prompt_cached,
      )} cached · {f.compact(day.tokens.output)} output"
    />
  </div>
  <SplitBar segments={split} format={(n) => f.kwh(n)} ariaLabel="Energy of the day" />
  <ChartCard
    plain
    title="Power through the day"
    columns={['Hour', '~ prefill', '~ cache restore', '~ decode', '~ idle', '~ host', 'All, W']}
    rows={hours.map((q) => [
      `${f.clock(q.start_ms)}${q.projected ? ' projected' : ''}`,
      ...LEGEND_PARTS.map((x) => f.watts(q[x.key])),
      f.watts(quarterWatts(q)),
    ])}
  >
    <StackedDay
      quarters={day.quarters}
      nowMs={isToday ? nowMs : day.day_start_ms + 86_400_000}
      {currency}
      offPeakPrice={null}
      ariaLabel="Power through {dayTitle(day.date)} in quarter hours"
    />
  </ChartCard>
  {#if day.clients.length > 0}
    <div class="scroll-x">
      <table class="t">
        <thead>
          <tr>
            <th>Client</th>
            <th class="r">Requests</th>
            <th class="r">Read</th>
            <th class="r">From cache</th>
            <th class="r">Output</th>
            <th class="r">Cost</th>
          </tr>
        </thead>
        <tbody>
          {#each day.clients as c (c.client)}
            <tr>
              <td>{f.clientName(c.client)}</td>
              <td class="r">{f.int(c.requests)}</td>
              <td class="r">{f.compact(c.prompt_read)}</td>
              <td class="r">{f.compact(c.prompt_cached)}</td>
              <td class="r">{f.compact(c.output)}</td>
              <td class="r"><b>{f.money(c.cost, currency)}</b></td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
</section>

<style>
  .panel {
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .figures {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(180px, 100%), 1fr));
    gap: 12px;
  }
</style>
