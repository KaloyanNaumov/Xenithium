<script lang="ts">
  /** Power and cost by day: the month in numbers, its calendar, and the day that is open. */
  import { tick } from 'svelte';
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { PowerDayDetail, PowerDays, Tariff } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { dateOf, dayTitle, lastOf, monthOf, monthTotals, parseDate } from '../lib/logic/calendar.ts';
  import { expand, scrollBehavior } from '../lib/motion.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import Alert from './Alert.svelte';
  import CostCalendar from './CostCalendar.svelte';
  import DayDetail from './DayDetail.svelte';
  import Tile from './Tile.svelte';

  let { tariff }: { tariff: Tariff } = $props();
  const app = getApp();

  let data = $state.raw<PowerDays | null>(null);
  let detail = $state.raw<PowerDayDetail | null>(null);
  let error = $state<string | null>(null);
  let loading = $state(false);
  let turned = $state<string | null>(null);
  let panel = $state.raw<HTMLElement | null>(null);

  const today = $derived(data?.today ?? dateOf(app.now()));
  const asked = $derived(parseDate(app.router.route.query.get('day')));
  const month = $derived(turned ?? monthOf(asked ?? today));
  const days = $derived(data?.days.filter((d) => monthOf(d.date) === month) ?? []);
  const budget = $derived(tariff.daily_budget);
  const totals = $derived(monthTotals(days, today, budget));
  const cur = $derived(tariff.currency);
  const byTokens = $derived(data?.method === 'tokens');

  // A month, and again when the prices change what its days cost. Today's figure moves, so it comes back each minute.
  $effect(() => {
    void tariff;
    const of = month;
    let stale = false;
    async function load(): Promise<void> {
      loading = true;
      try {
        const next = await api.power.days(`${of}-01`, lastOf(of));
        if (stale) return;
        data = next;
        error = null;
      } catch (e) {
        if (!stale) error = errorText(e);
      } finally {
        if (!stale) loading = false;
      }
    }
    void load();
    const timer = setInterval(() => {
      if (document.visibilityState === 'visible') void load();
    }, 60_000);
    return () => {
      stale = true;
      clearInterval(timer);
    };
  });

  $effect(() => {
    void tariff;
    const date = asked;
    if (date === null) {
      detail = null;
      return;
    }
    let stale = false;
    api.power.day(date).then(
      async (d) => {
        if (stale) return;
        const first = detail === null;
        detail = d;
        await tick();
        if (first) panel?.scrollIntoView({ behavior: scrollBehavior(), block: 'nearest' });
      },
      (e) => {
        if (!stale) error = errorText(e);
      },
    );
    return () => {
      stale = true;
    };
  });

  function select(date: string | null): void {
    app.router.replace('power', 'calendar', date === null ? undefined : { day: date });
  }
</script>

{#if error}<Alert level="error" title="The calendar did not load" text={error} />{/if}

{#if data}
  <div class="tiles">
    <Tile
      label="Cost this month"
      value={f.money(totals.cost, cur)}
      sub={byTokens
        ? `at your token prices · electricity ${f.money(totals.energy_cost, cur)}`
        : `${f.kwh(totals.energy_kwh)} over ${f.plural(totals.days, 'day')}`}
    />
    <Tile
      label="Average day"
      value={f.money(totals.average, cur)}
      sub={totals.average === null ? 'no finished day yet' : 'finished days only'}
    />
    <Tile
      label="Highest day"
      value={f.money(totals.highest?.cost, cur)}
      sub={totals.highest ? dayTitle(totals.highest.date) : 'no figures'}
    />
    <Tile
      label="Over the budget"
      value={budget === null ? f.DASH : f.plural(totals.over, 'day')}
      sub={budget === null
        ? 'no daily budget set'
        : `of ${f.plural(totals.days, 'day')}, ${f.money(budget, cur)} each`}
    />
  </div>
  <CostCalendar
    {month}
    {days}
    {today}
    first={monthOf(data.first_date ?? today)}
    selected={asked}
    {budget}
    currency={cur}
    {loading}
    onmonth={(m) => (turned = m)}
    onselect={select}
  />
  {#if byTokens}
    <p class="lbl">
      Every day is priced at your token prices as they are now. Its electricity keeps the price of its own
      time.
    </p>
  {/if}
  {#if detail}
    <div class="panel" bind:this={panel} transition:expand>
      <DayDetail
        day={detail}
        isToday={detail.date === today}
        nowMs={app.now()}
        currency={cur}
        onclose={() => select(null)}
      />
    </div>
  {/if}
{/if}

<style>
  .tiles {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr));
    gap: 12px;
  }
  @media (max-width: 560px) {
    .tiles {
      grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr));
    }
  }
  .panel {
    scroll-margin: 16px;
    min-width: 0;
  }
</style>
