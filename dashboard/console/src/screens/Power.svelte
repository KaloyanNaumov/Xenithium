<script lang="ts">
  /** What today is costing, and what a million prompt, cached and output tokens cost. */
  import { onMount } from 'svelte';
  import Alert from '../components/Alert.svelte';
  import Icon from '../components/Icon.svelte';
  import PageHead from '../components/PageHead.svelte';
  import PowerCalendar from '../components/PowerCalendar.svelte';
  import TariffDialog from '../components/TariffDialog.svelte';
  import TokenPrices from '../components/TokenPrices.svelte';
  import Tile from '../components/Tile.svelte';
  import { token } from '../design/tokens.gen.ts';
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { PowerHour, PowerToday, SettingDef, Tariff } from '../lib/api/types.ts';
  import ChartCard from '../lib/charts/ChartCard.svelte';
  import FloorBar from '../lib/charts/FloorBar.svelte';
  import { LEGEND_PARTS } from '../lib/charts/power-parts.ts';
  import SplitBar from '../lib/charts/SplitBar.svelte';
  import StackedDay from '../lib/charts/StackedDay.svelte';
  import TimeChart from '../lib/charts/TimeChart.svelte';
  import * as f from '../lib/format/format.ts';
  import { budgetState, cacheAdvantage, parseAmount, quarterWatts, totalWatts } from '../lib/logic/cost.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';

  const app = getApp();
  let today = $state.raw<PowerToday | null>(null);
  let hour = $state.raw<PowerHour | null>(null);
  let tariff = $state.raw<Tariff | null>(null);
  let error = $state<string | null>(null);
  let invalid = $state<'price' | 'budget' | null>(null);
  let view = $state<'day' | 'hour'>('day');
  let more = $state(false);
  let capSetting = $state.raw<SettingDef | null>(null);

  async function load(): Promise<void> {
    try {
      const [t, r] = await Promise.all([api.power.today(), api.power.tariff()]);
      today = t;
      tariff = r;
      error = null;
      if (view === 'hour') hour = await api.power.hour();
    } catch (e) {
      error = errorText(e);
    }
  }

  // The quarter hours and the per-client totals change slowly; the tiles are live.
  onMount(() => {
    void load();
    const timer = setInterval(() => {
      if (document.visibilityState === 'visible') void load();
    }, 30_000);
    return () => clearInterval(timer);
  });

  // Opt-in and not on every machine: the link shows only where the catalogue has a power cap.
  $effect(() => {
    const id = app.modelId;
    if (!id) return;
    void api.catalogue(id).then(
      (c) => (capSetting = c.settings.find((d) => d.role === 'power_cap' && d.relevant) ?? null),
      () => (capSetting = null),
    );
  });

  async function setTariff(next: Tariff): Promise<string | null> {
    try {
      tariff = await api.power.setTariff(next);
      today = await api.power.today();
      return null;
    } catch (e) {
      return errorText(e);
    }
  }

  async function change(next: Partial<Tariff>): Promise<void> {
    if (!tariff) return;
    const why = await setTariff({ ...tariff, ...next });
    error = why;
  }

  function amount(which: 'price' | 'budget', text: string): void {
    const n = parseAmount(text);
    const clear = which === 'budget' && text.trim() === '';
    if (n === null && !clear) {
      invalid = which;
      return;
    }
    invalid = null;
    void change(which === 'price' ? { price_per_kwh: n ?? 0 } : { daily_budget: n });
  }

  async function show(which: 'day' | 'hour'): Promise<void> {
    view = which;
    if (which === 'hour' && !hour)
      try {
        hour = await api.power.hour();
      } catch (e) {
        error = errorText(e);
      }
  }

  const calendar = $derived(app.router.route.arg === 'calendar');
  const cur = $derived(tariff?.currency ?? 'USD');
  const p = $derived(app.power);
  const boards = $derived(p?.boards_w ?? today?.boards_w ?? null);
  const host = $derived(p ? p.host_w : (today?.host_w ?? null));
  const energy = $derived(p?.energy_today_kwh ?? today?.energy_kwh ?? null);
  const cost = $derived(p?.cost_today ?? today?.cost ?? null);
  const projected = $derived(p ? p.cost_projected : (today?.cost_projected ?? null));
  const byTokens = $derived((p?.method ?? today?.method) === 'tokens');
  // The budget is for the electricity bill, whatever method prices the tokens.
  const electricity = $derived(p?.energy_cost_today ?? today?.energy_cost ?? null);
  const electricityProjected = $derived(p ? p.energy_cost_projected : (today?.energy_cost_projected ?? null));
  const budget = $derived(tariff?.daily_budget ?? null);
  const pace = $derived(today ? budgetState(electricityProjected, budget, cur) : null);
  const spent = $derived(budget && electricity !== null ? electricity / budget : null);
  const covers = $derived(host === null ? 'boards' : 'boards + host');
  const hostWord = $derived(today?.host_source === 'rapl' ? 'host' : 'host estimated');
  const promptTotal = $derived(today ? today.tokens.prompt_read + today.tokens.prompt_cached : 0);
  const advantage = $derived(today ? cacheAdvantage(today.prices_per_1m) : null);
  const missing = $derived(today?.cards.filter((c) => !c.counter_ok) ?? []);
  const sub = $derived(
    calendar
      ? 'Each day from local midnight to midnight, as the energy log has it.'
      : today
        ? `Today, ${f.clock(today.day_start_ms)} to ${f.clock(today.now_ms)} local time. Boards measured by their energy counters${today.host_w === null ? '' : `, ${hostWord}`}.`
        : 'Today, from local midnight.',
  );
  const split = $derived(
    today
      ? LEGEND_PARTS.map((x) => ({
          id: x.split,
          label: `~ ${x.label}`,
          value: today!.energy_split_kwh[x.split],
          colour: x.colour,
        }))
      : [],
  );
  const hourSeries = $derived([
    {
      label: covers,
      values: hour?.points.map((x) => totalWatts(x.boards_w, x.host_w)) ?? [],
      colour: token['data-tint-reserve'],
    },
  ]);
  const hours = $derived(today?.quarters.filter((q) => new Date(q.start_ms).getMinutes() === 0) ?? []);
</script>

<PageHead title="Power and cost" {sub}>
  {#snippet below()}
    <nav class="views" aria-label="Power views">
      <a
        class={['btn', !calendar ? 'on' : 'quiet']}
        href={href('power')}
        aria-current={!calendar ? 'page' : undefined}
      >
        Today
      </a>
      <a
        class={['btn', calendar ? 'on' : 'quiet']}
        href={href('power', 'calendar')}
        aria-current={calendar ? 'page' : undefined}
      >
        <Icon name="calendar" />Calendar
      </a>
    </nav>
    {#if tariff}
      <button type="button" class="link lbl tariff" onclick={() => (more = true)}>
        Currency, off-peak hours and host power
      </button>
      <label class="check optin">
        <input
          type="checkbox"
          checked={tariff.method === 'tokens'}
          onchange={(e) => change({ method: e.currentTarget.checked ? 'tokens' : 'energy' })}
        />
        Work out cost from my token prices
      </label>
    {/if}
  {/snippet}
  {#snippet actions()}
    {#if tariff}
      <form class="prices" aria-label="Prices" onsubmit={(e) => e.preventDefault()}>
        <label class="field">
          Price per kWh
          <input
            class="inp num"
            value={f.money(tariff.price_per_kwh, cur)}
            aria-invalid={invalid === 'price'}
            onchange={(e) => amount('price', e.currentTarget.value)}
          />
        </label>
        <label class="field">
          Daily budget
          <input
            class="inp num"
            value={tariff.daily_budget === null ? '' : f.money(tariff.daily_budget, cur)}
            placeholder="none"
            aria-invalid={invalid === 'budget'}
            onchange={(e) => amount('budget', e.currentTarget.value)}
          />
        </label>
        <label class="check">
          <input
            type="checkbox"
            checked={tariff.off_peak.enabled}
            onchange={(e) =>
              tariff && change({ off_peak: { ...tariff.off_peak, enabled: e.currentTarget.checked } })}
          />
          Off-peak price, {tariff.off_peak.from} to {tariff.off_peak.to}
        </label>
        <label class="check">
          <input
            type="checkbox"
            checked={tariff.include_host}
            onchange={(e) => change({ include_host: e.currentTarget.checked })}
          />
          Include host{today?.host_source === 'rapl'
            ? ''
            : `, ${f.estimate(f.watts(tariff.host_estimate_w))}`}
        </label>
      </form>
    {/if}
  {/snippet}
</PageHead>

{#if error}
  <Alert level="error" title="Power figures did not load" text={error}>
    {#snippet actions()}<button type="button" class="btn" onclick={load}>Try again</button>{/snippet}
  </Alert>
{/if}
{#if invalid}
  <Alert
    level="error"
    title="That is not an amount"
    text="Enter the {invalid === 'price'
      ? 'price per kWh'
      : 'daily budget'} as a number, for example {invalid === 'price' ? '0.15' : '2.00'}."
  />
{/if}
{#if calendar}
  {#if tariff}<PowerCalendar {tariff} />{/if}
{:else}
  {#if pace?.kind === 'on-track'}
    <Alert level="ok" title={pace.title} text={pace.text} />
  {:else if pace?.kind === 'over'}
    <Alert level="warning" title={pace.title} text={pace.text}>
      {#snippet actions()}
        <a class="btn clear" href={href('configure', app.modelId, { setting: 'XEN_SLOTS' })}>
          Open Streams at once
        </a>
        {#if capSetting}
          <a class="btn clear" href={href('configure', app.modelId, { setting: capSetting.key })}>
            Open {capSetting.name}
          </a>
        {/if}
      {/snippet}
    </Alert>
  {:else if pace?.kind === 'early'}
    <Alert
      level="neutral"
      title="Not enough of today yet"
      text="The projection to midnight starts at 08:00."
    />
  {/if}
  {#each missing as c (c.index)}
    <Alert
      level="warning"
      title="Card {c.index} reports no energy counter, so today's cost leaves it out"
      text="Check the xe driver version."
    >
      {#snippet actions()}<a class="btn clear" href={href('logs')}>Open logs</a>{/snippet}
    </Alert>
  {/each}

  <div class="tiles">
    <Tile
      label="Power now"
      value={f.watts(boards === null ? null : boards + (host ?? 0))}
      sub={boards === null
        ? null
        : `${f.plural(today?.cards.length ?? app.cards.length, 'board')} ${f.watts(boards)}${host === null ? '' : ` · ${today?.host_source === 'rapl' ? `host ${f.watts(host)}` : `~ host ${f.watts(host)}`}`}`}
    />
    <Tile label="Energy today" value={f.kwh(energy)} sub="since 00:00, {covers}" />
    <Tile
      label="Cost today"
      value={f.money(cost, cur)}
      sub={[
        projected === null
          ? byTokens
            ? null
            : covers
          : `${f.estimate(f.money(projected, cur))} by midnight`,
        byTokens ? `at your token prices · electricity ${f.money(electricity, cur)}` : null,
      ]
        .filter(Boolean)
        .join(' · ')}
    />
    <Tile
      label="Daily budget"
      value={budget === null ? f.DASH : f.percent(spent)}
      sub={budget === null
        ? 'no budget set'
        : `${f.money(electricity, cur)} of ${f.money(budget, cur)}${byTokens ? ' electricity' : ''}`}
    >
      {#snippet bar()}
        {#if spent !== null}
          <FloorBar
            value={spent}
            colour={pace?.kind === 'over' ? token['warning-mark'] : token['data-weights-prompts']}
          />
        {/if}
      {/snippet}
    </Tile>
  </div>

  {#if today && tariff?.method === 'tokens'}
    <TokenPrices {tariff} {today} onsave={(token_prices) => setTariff({ ...tariff!, token_prices })} />
  {/if}

  {#if today}
    <div class="spread">
      <h2>
        {byTokens ? 'What a million tokens cost in electricity today' : 'What a million tokens cost today'}
      </h2>
      <span class="lbl">serving energy only: idle is shown apart, not spread over tokens</span>
    </div>
    <div class="tiles">
      <Tile
        label="Prompt tokens read"
        swatch={token['data-weights-prompts']}
        value={f.money(today.prices_per_1m.prompt_read, cur)}
        sub="per 1M · {f.compact(today.tokens.prompt_read)} read today"
      />
      <Tile
        label="Prompt tokens from cache"
        swatch={token['data-kv-cache']}
        value={f.money(today.prices_per_1m.prompt_cached, cur)}
        sub="per 1M · {f.compact(today.tokens.prompt_cached)} today{promptTotal > 0
          ? `, ${f.percent(today.tokens.prompt_cached / promptTotal)} of prompt tokens`
          : ''}"
      />
      <Tile
        label="Output tokens"
        swatch={token['data-decode-model']}
        value={f.money(today.prices_per_1m.output, cur)}
        sub="per 1M · {f.compact(today.tokens.output)} generated today"
      />
      <Tile
        label="Saved by the prefix cache"
        value={f.money(today.cache_saved.cost, cur)}
        sub="{f.estimate(f.kwh(today.cache_saved.energy_kwh))} today{advantage === null
          ? ''
          : ` · cache ${f.int(advantage)}× cheaper than reading`}"
      />
    </div>

    <ChartCard
      title={view === 'day' ? 'Power through the day' : 'Power, last hour, W'}
      columns={view === 'day'
        ? ['Hour', '~ prefill', '~ cache restore', '~ decode', '~ idle', '~ host', 'All, W']
        : ['Time', 'W']}
      rows={view === 'day'
        ? hours.map((q) => [
            `${f.clock(q.start_ms)}${q.projected ? ' projected' : ''}`,
            ...LEGEND_PARTS.map((x) => f.watts(q[x.key])),
            f.watts(quarterWatts(q)),
          ])
        : (hour?.points
            .filter((_, i) => i % 30 === 0)
            .map((x) => [f.clock(x.t_ms), f.watts(totalWatts(x.boards_w, x.host_w))]) ?? [])}
    >
      {#snippet legend()}
        {#if view === 'day'}
          <span class="legend">
            {#each LEGEND_PARTS as x (x.key)}
              {#if x.split !== 'host' || host !== null}
                <span><i class="sw" style:background={x.colour}></i>~ {x.label}</span>
              {/if}
            {/each}
            <span class="t-muted">pale bars: projected from recent weekdays</span>
          </span>
        {:else}
          <span class="lbl">{covers}</span>
        {/if}
        <span class="seg" role="group" aria-label="Period">
          <button type="button" aria-pressed={view === 'day'} onclick={() => show('day')}>Today</button>
          <button type="button" aria-pressed={view === 'hour'} onclick={() => show('hour')}>Last hour</button>
        </span>
      {/snippet}
      {#if view === 'day'}
        <StackedDay
          quarters={today.quarters}
          nowMs={today.now_ms}
          currency={cur}
          offPeakPrice={tariff?.off_peak.enabled ? tariff.off_peak.price_per_kwh : null}
          ariaLabel="Power through the day in quarter hours, split into prefill, cache restore, decode, idle and host; projected after {f.clock(
            today.now_ms,
          )}"
        />
      {:else if hour}
        <TimeChart
          x={hour.points.map((x) => x.t_ms)}
          series={hourSeries}
          height={240}
          xStepS={900}
          ariaLabel="Power over the last hour, {covers}"
          formatY={(n) => f.watts(n)}
          formatX={(n) => f.clock(n)}
        />
      {/if}
    </ChartCard>

    <div class="pair">
      <section class="card inner">
        <div class="spread inset">
          <h2>Cost by client today</h2>
          <span class="lbl">
            from each reply's usage × {byTokens ? 'your token prices' : "today's prices"}
          </span>
        </div>
        {#if today.clients.length === 0}
          <p class="sub inset">No finished request today. Clients appear here after their first reply.</p>
        {:else}
          <div class="scroll-x">
            <table class="t">
              <thead>
                <tr>
                  <th>Client</th>
                  <th class="r">Requests</th>
                  <th class="r">Read</th>
                  <th class="r">From cache</th>
                  <th class="r">Output</th>
                  {#if byTokens}<th class="r">Electricity</th>{/if}
                  <th class="r">Cost</th>
                </tr>
              </thead>
              <tbody>
                {#each today.clients as c (c.client)}
                  <tr>
                    <td>{f.clientName(c.client)}</td>
                    <td class="r">{f.int(c.requests)}</td>
                    <td class="r">{f.compact(c.prompt_read)}</td>
                    <td class="r">{f.compact(c.prompt_cached)}</td>
                    <td class="r">{f.compact(c.output)}</td>
                    {#if byTokens}<td class="r">{f.estimate(f.money(c.energy_cost, cur))}</td>{/if}
                    <td class="r"><b>{f.money(c.cost, cur)}</b></td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        {/if}
      </section>
      <div class="stack">
        <section class="card pad">
          <div class="spread">
            <h2>Where today's energy went</h2>
            <span class="lbl num">idle cost {f.money(today.idle_cost, cur)}, not in token prices</span>
          </div>
          <SplitBar segments={split} format={(n) => f.kwh(n)} ariaLabel="Energy today" />
        </section>
        <section class="card inner">
          <div class="inset"><h2>Cards</h2></div>
          <div class="scroll-x">
            <table class="t">
              <thead>
                <tr>
                  <th>Card</th>
                  <th class="r">Now</th>
                  <th class="r">Cap</th>
                  <th class="r">Today</th>
                  <th class="r">Temp</th>
                </tr>
              </thead>
              <tbody>
                {#each today.cards as c (c.index)}
                  <tr>
                    <td>card {c.index}</td>
                    {#if c.counter_ok}
                      <td class="r">{f.watts(c.now_w)}</td>
                      <td class="r">{f.watts(c.cap_w)}</td>
                      <td class="r">{f.kwh(c.today_kwh)}</td>
                    {:else}
                      <td class="r t-warning" colspan="3">! no energy counter</td>
                    {/if}
                    <td class="r">{f.celsius(c.temp_c)}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  {/if}
{/if}

{#if more && tariff}
  <TariffDialog {tariff} onsave={setTariff} onclose={() => (more = false)} />
{/if}

<style>
  .prices {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: flex-end;
  }
  .prices .inp {
    width: 96px;
    color: var(--ink);
  }
  .views {
    display: flex;
    gap: 4px;
    padding: 4px;
    background: var(--fill-hover);
    border-radius: 10px;
    align-self: flex-start;
  }
  .views .on {
    border-color: transparent;
    animation: fade var(--base) var(--ease);
  }
  .optin {
    min-height: 28px;
    color: var(--ink-2);
  }
  .tariff {
    font-size: 12.5px;
    align-self: flex-start;
  }
  .tiles {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr));
    gap: 12px;
  }
  .clear {
    background: transparent;
  }
  .pair {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr));
    gap: 12px;
    align-items: start;
  }
  .inner {
    padding: 12px 6px 6px;
  }
  .inset {
    padding: 0 10px 6px;
  }
  .seg {
    display: inline-flex;
    padding: 2px;
    gap: 2px;
    border-radius: 7px;
    background: var(--fill-hover);
  }
  .seg button {
    all: unset;
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 5px;
    color: var(--ink-2);
    transition:
      background-color var(--base) var(--ease),
      color var(--base) var(--ease);
  }
  .seg button[aria-pressed='true'] {
    background: var(--white);
    color: var(--ink);
  }
  .seg button:focus-visible {
    outline: 2px solid var(--data-decode-model);
  }
</style>
