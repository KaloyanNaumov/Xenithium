<script lang="ts">
  /** One category of settings as a card: its name, what is changed or wrong in it, and a row per setting. */
  import * as f from '../lib/format/format.ts';
  import type { SettingRow } from '../lib/logic/settings.ts';

  interface Props {
    name: string;
    /** The settings this model reads, then (when open) the ones it does not */
    rows: SettingRow[];
    /** How many settings of this category this model does not read */
    unread: number;
    open: boolean;
    changed: number;
    problems: number;
    selected: string | null;
    onselect: (key: string) => void;
    ontoggle: () => void;
  }
  let { name, rows, unread, open, changed, problems, selected, onselect, ontoggle }: Props = $props();

  const headingId = $derived(`group-${name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`);
  const counts = $derived(
    [changed > 0 ? `${f.int(changed)} changed` : '', problems > 0 ? f.plural(problems, 'problem') : '']
      .filter(Boolean)
      .join(' · '),
  );
  // A category this model reads nothing of says so once, above its rows.
  const allUnread = $derived(rows.length > 0 && rows.every((r) => !r.def.relevant));
</script>

<!-- A group, not a region: the page's landmarks stay the model bar, the plan and the selected setting. -->
<div class="card group" role="group" aria-labelledby={headingId}>
  <div class="spread head-row">
    <h2 id={headingId}>{name}</h2>
    {#if counts}<span class="lbl num counts">{counts}</span>{/if}
  </div>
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

<style>
  .group {
    display: flex;
    flex-direction: column;
    padding: 12px 0 6px;
  }
  .head-row {
    padding: 0 14px 6px;
  }
  .counts {
    white-space: nowrap;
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
