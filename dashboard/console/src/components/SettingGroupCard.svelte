<script lang="ts">
  /** One category of settings as a card: its name, what is changed or wrong in it, and a row per setting. */
  import * as f from '../lib/format/format.ts';
  import type { SettingRow } from '../lib/logic/settings.ts';
  import Icon from './Icon.svelte';

  interface Props {
    name: string;
    /** The settings this model reads, then (when open) the ones it does not */
    rows: SettingRow[];
    /** How many settings of this category this model does not read */
    unread: number;
    open: boolean;
    /** The rows are shown; a folded card is its heading and its counts only */
    expanded: boolean;
    changed: number;
    problems: number;
    selected: string | null;
    onselect: (key: string) => void;
    ontoggle: () => void;
    onexpand: () => void;
  }
  let {
    name,
    rows,
    unread,
    open,
    expanded,
    changed,
    problems,
    selected,
    onselect,
    ontoggle,
    onexpand,
  }: Props = $props();

  const headingId = $derived(`group-${name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`);
  const rowsId = $derived(`${headingId}-rows`);
  const counts = $derived(
    [changed > 0 ? `${f.int(changed)} changed` : '', problems > 0 ? f.plural(problems, 'problem') : '']
      .filter(Boolean)
      .join(' · '),
  );
  // A category this model reads nothing of says so once, above its rows.
  const allUnread = $derived(rows.length > 0 && rows.every((r) => !r.def.relevant));
</script>

<!-- A group, not a region: the page's landmarks stay the model bar, the plan and the selected setting. -->
<div class={['card group', !expanded && 'folded']} role="group" aria-labelledby={headingId}>
  <h2 class="head-row">
    <button type="button" class="fold" aria-expanded={expanded} aria-controls={rowsId} onclick={onexpand}>
      <span class={['chev', expanded && 'open']}><Icon name="chevron" /></span>
      <span id={headingId} class="name">{name}</span>
      <span class="lbl num counts">
        {counts || (expanded ? '' : f.plural(rows.length, 'setting'))}
      </span>
    </button>
  </h2>
  {#if expanded}
    <div id={rowsId} class="body">
      {#if allUnread}<p class="lbl note">
          This model does not read these. A launch passes them at their defaults.
        </p>{/if}
      <div class="rows">
        {#each rows as r (r.def.key)}
          <button
            type="button"
            class={['list-row', !r.def.relevant && 'greyed']}
            data-key={r.def.key}
            aria-current={r.def.key === selected}
            onclick={() => onselect(r.def.key)}
          >
            <span class="name">
              {r.def.name}
              {#if r.problem}
                <span class={r.problem === 'error' ? 't-error' : 't-warning'}>
                  <span aria-hidden="true">{r.problem === 'error' ? '×' : '!'}</span>
                  <span class="vh">{r.problem}</span>
                </span>
              {/if}
            </span>
            <span class="row right">
              <span class="value">{r.shown}</span>
              {#if r.changed}<span class="dot" role="img" aria-label="changed">●</span>{/if}
            </span>
          </button>
        {/each}
      </div>
      {#if unread > 0 && !allUnread}
        <p class="lbl more">
          {f.int(unread)} more this model does not read ·
          <button type="button" class="link" aria-expanded={open} onclick={ontoggle}>
            {open ? 'Hide' : 'Show'}
          </button>
        </p>
      {/if}
    </div>
  {/if}
</div>

<style>
  .group {
    display: flex;
    flex-direction: column;
    padding: 4px 0;
  }
  .head-row {
    margin: 0;
    font-size: inherit;
  }
  /* The whole heading is the switch: a wide target, and the counts stay readable when folded. */
  .fold {
    all: unset;
    box-sizing: border-box;
    width: 100%;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    cursor: pointer;
    border-radius: 9px;
  }
  .fold:focus-visible {
    outline: 2px solid var(--data-decode-model);
    outline-offset: -2px;
  }
  .fold .name {
    font-size: 15px;
    font-weight: 680;
    flex: 1 1 auto;
    min-width: 0;
  }
  .chev {
    display: inline-flex;
    color: var(--muted);
    transition: transform var(--base) var(--ease);
  }
  .chev.open {
    transform: rotate(90deg);
  }
  .counts {
    white-space: nowrap;
  }
  .body {
    display: flex;
    flex-direction: column;
    padding-bottom: 2px;
    animation: fade var(--base) var(--ease);
  }
  .note {
    padding: 0 14px 6px;
  }
  .rows {
    display: flex;
    flex-direction: column;
  }
  .list-row {
    min-height: 34px;
  }
  .name {
    min-width: 0;
  }
  .right {
    flex-wrap: nowrap;
    gap: 6px;
    min-width: 0;
    justify-content: flex-end;
    text-align: right;
  }
  .dot {
    color: var(--changed-mark);
    animation: fade var(--base) var(--ease);
  }
  /* Muted text does not reach 4.5:1 on the selected row's ground. */
  .greyed:not([aria-current='true']) {
    color: var(--muted);
  }
  .more {
    padding: 8px 14px 6px;
    margin-top: auto;
  }
</style>
