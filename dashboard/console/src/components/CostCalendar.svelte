<script lang="ts">
  /** A month of days: what each cost, against the budget. Choosing one opens it. */
  import { tick } from 'svelte';
  import { token } from '../design/tokens.gen.ts';
  import type { Currency, PowerDay } from '../lib/api/types.ts';
  import FloorBar from '../lib/charts/FloorBar.svelte';
  import * as f from '../lib/format/format.ts';
  import {
    addMonths,
    dayTitle,
    firstWeekday,
    monthOf,
    monthTitle,
    overBudget,
    step,
    weekdays,
    weeks,
  } from '../lib/logic/calendar.ts';
  import { rise } from '../lib/motion.ts';
  import Icon from './Icon.svelte';

  interface Props {
    month: string;
    days: PowerDay[];
    today: string;
    /** The first month with figures */
    first: string;
    selected: string | null;
    budget: number | null;
    currency: Currency;
    loading: boolean;
    onmonth: (month: string) => void;
    onselect: (date: string) => void;
  }
  let { month, days, today, first, selected, budget, currency, loading, onmonth, onselect }: Props = $props();

  const firstDay = firstWeekday(navigator.language);
  const names = weekdays(firstDay);
  let grid = $state.raw<HTMLElement | null>(null);
  /** Which way the month turned, for how it comes in */
  let turned = $state(0);

  const byDate = $derived(new Map(days.map((d) => [d.date, d])));
  const rows = $derived(weeks(month, firstDay));
  const top = $derived(Math.max(budget ?? 0, ...days.map((d) => d.cost), 0.000001));
  const here = $derived(monthOf(today));
  /** The one day Tab reaches; the arrow keys move from there. */
  const stop = $derived(
    selected !== null && byDate.has(selected)
      ? selected
      : byDate.has(today)
        ? today
        : (days.at(-1)?.date ?? null),
  );

  /** A month turned by a key: the new one takes the focus, as soon as it has a day to focus. */
  let refocus = false;

  function go(to: string): void {
    turned = to > month ? 1 : -1;
    onmonth(to);
  }

  function turn(to: string): void {
    refocus = true;
    go(to);
    void tick().then(() => grid?.focus());
  }

  $effect(() => {
    if (!refocus || stop === null || monthOf(stop) !== month) return;
    grid?.querySelector<HTMLElement>(`[data-date="${stop}"]`)?.focus();
    refocus = false;
  });

  function key(e: KeyboardEvent): void {
    if (e.key === 'PageUp' && month > first) turn(addMonths(month, -1));
    else if (e.key === 'PageDown' && month < here) turn(addMonths(month, 1));
    else {
      const from = (e.target as HTMLElement).dataset.date;
      if (!from) return;
      const to = step(from, e.key, (d) => byDate.has(d));
      if (to === null) return;
      grid?.querySelector<HTMLElement>(`[data-date="${to}"]`)?.focus();
    }
    e.preventDefault();
  }

  /** What the cell shows only by place or not at all, in words */
  function more(d: PowerDay): string {
    return [
      '',
      f.kwh(d.energy_kwh),
      f.plural(d.requests, 'request'),
      overBudget(d, budget) ? 'over the budget' : null,
      d.complete ? null : 'part of the day was not measured',
    ]
      .filter((x) => x !== null)
      .join(', ');
  }
</script>

<section class="card cal" aria-label="Cost by day">
  <div class="spread nav">
    <h2 aria-live="polite">{monthTitle(month)}</h2>
    <div class="row">
      {#if month !== here}
        <button type="button" class="btn quiet small" onclick={() => go(here)}>This month</button>
      {/if}
      <button
        type="button"
        class="btn small turn"
        aria-label="Earlier month"
        disabled={month <= first}
        onclick={() => go(addMonths(month, -1))}
      >
        <Icon name="back" />
      </button>
      <button
        type="button"
        class="btn small turn"
        aria-label="Later month"
        disabled={month >= here}
        onclick={() => go(addMonths(month, 1))}
      >
        <Icon name="chevron" />
      </button>
    </div>
  </div>

  {#key month}
    <div in:rise|global={{ x: turned * 24, y: 0 }} class={{ loading }}>
      <table
        bind:this={grid}
        onkeydown={key}
        role="grid"
        tabindex="-1"
        aria-label="{monthTitle(month)}, cost by day"
      >
        <thead>
          <tr>
            {#each names as n (n.long)}
              <th scope="col" abbr={n.long}>
                <span aria-hidden="true">{n.short}</span><span class="vh">{n.long}</span>
              </th>
            {/each}
          </tr>
        </thead>
        <tbody>
          {#each rows as week, i (i)}
            <tr>
              {#each week as date, j (date ?? `none-${j}`)}
                {@const d = date === null ? undefined : byDate.get(date)}
                <td role="gridcell" aria-selected={date !== null && date === selected ? true : undefined}>
                  {#if date !== null && d}
                    {@const over = overBudget(d, budget)}
                    <button
                      type="button"
                      class={['day', date === selected && 'on', date === today && 'today']}
                      data-date={date}
                      tabindex={date === stop ? 0 : -1}
                      onclick={() => onselect(date)}
                    >
                      <span class="vh">{dayTitle(date)}{date === today ? ', today so far' : ''},</span>
                      <span class="date num" aria-hidden="true">
                        {Number(date.slice(8))}
                        {#if date === today}<span class="tag">today</span>{/if}
                      </span>
                      <b class="num cost">{f.money(d.cost, currency)}</b>
                      <span class="vh">{more(d)}</span>
                      <span class="lbl num more" aria-hidden="true">{f.fixed(d.energy_kwh, 1)} kWh</span>
                      <span class="bar">
                        <FloorBar
                          value={d.cost / top}
                          mark={budget === null ? null : budget / top}
                          colour={token['data-tint-reserve']}
                        />
                      </span>
                      <span class="note" aria-hidden="true">
                        {over ? 'over budget' : d.complete ? '' : 'partly measured'}
                      </span>
                    </button>
                  {:else if date !== null}
                    <div class="day none">
                      <span class="date num">{Number(date.slice(8))}</span>
                      {#if date < today && monthOf(date) >= first}<span class="lbl more">
                          no figures
                        </span>{/if}
                    </div>
                  {/if}
                </td>
              {/each}
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/key}
  <p class="lbl">
    Bars are each day's cost{budget === null
      ? ', longest for the highest day of the month'
      : `; the line on each is the ${f.money(budget, currency)} budget`}.
    <span class="hint">Arrow keys move between days, Page up and Page down between months.</span>
  </p>
</section>

<style>
  .cal {
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow: hidden;
  }
  .nav {
    align-items: center;
  }
  .nav h2 {
    font-size: 18px;
    font-stretch: 110%;
  }
  .turn {
    padding: 0 8px;
  }
  table:focus {
    outline: none;
  }
  .loading {
    opacity: 0.6;
    transition: opacity var(--base) var(--ease);
  }
  table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 4px;
    table-layout: fixed;
    margin: 0 -4px;
    width: calc(100% + 8px);
  }
  th {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    text-align: left;
    padding: 2px 8px;
  }
  td {
    padding: 0;
    vertical-align: top;
    height: 92px;
  }
  .day {
    font: inherit;
    color: inherit;
    text-align: left;
    width: 100%;
    height: 100%;
    position: relative;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 1px;
    border: 1px solid var(--line-rule);
    border-radius: 8px;
    background: var(--white);
    cursor: pointer;
    transition:
      background-color var(--fast) var(--ease),
      border-color var(--fast) var(--ease),
      transform var(--fast) var(--ease);
  }
  button.day:hover {
    border-color: var(--ink);
    transform: translateY(-1px);
  }
  .day.on {
    border-color: var(--ink);
    box-shadow: inset 0 0 0 1px var(--ink);
    background: var(--fill-selected);
  }
  .day.none {
    cursor: default;
    border-color: transparent;
    background: var(--fill-inset);
    color: var(--muted);
  }
  .date {
    font-size: 12px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    gap: 4px;
  }
  .today .date {
    color: var(--ink);
    font-weight: 700;
  }
  .tag {
    font-size: 11px;
    font-weight: 650;
    background: var(--ink);
    color: var(--white);
    border-radius: 999px;
    padding: 0 7px;
  }
  .cost {
    font-size: 15px;
  }
  .more {
    font-size: 11.5px;
  }
  .bar {
    display: block;
    margin-top: auto;
  }
  .note {
    font-size: 11px;
    font-weight: 650;
    line-height: 13px;
    min-height: 13px;
    color: var(--ink);
  }
  @media (hover: none) {
    .hint {
      display: none;
    }
  }
  @media (max-width: 700px) {
    .cal {
      padding: 12px 10px;
    }
    table {
      border-spacing: 2px;
    }
    td {
      height: 62px;
    }
    th {
      padding: 2px 4px;
    }
    .day {
      padding: 4px;
    }
    .cost {
      font-size: 11.5px;
      letter-spacing: -0.02em;
    }
    .more,
    .tag,
    .note {
      display: none;
    }
  }
</style>
