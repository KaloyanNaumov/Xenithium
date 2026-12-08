<script lang="ts">
  /** A chart's frame: title with the unit, note or legend, and the same numbers as a table. */
  import type { Snippet } from 'svelte';
  import Icon from '../../components/Icon.svelte';

  interface Props {
    title: string;
    legend?: Snippet;
    /** Table view: header cells, and rows of cells */
    columns: string[];
    rows: string[][];
    children: Snippet;
    note?: string | null;
    plain?: boolean;
  }
  let { title, legend, columns, rows, children, note = null, plain = false }: Props = $props();
  let asTable = $state(false);
</script>

<section class={plain ? 'plain' : 'card framed'}>
  <div class="spread">
    <h2 class={{ plain }}>{title}</h2>
    <div class="row right">
      {@render legend?.()}
      <button
        type="button"
        class="toggle"
        aria-pressed={asTable}
        title={asTable ? 'Show the chart' : 'Show as a table'}
        onclick={() => (asTable = !asTable)}
      >
        <Icon name="table" size={15} /><span class="vh">{title} as a table</span>
      </button>
    </div>
  </div>
  {#if asTable}
    <div class="table">
      <table class="t">
        <thead>
          <tr>
            {#each columns as c, i (i)}<th class={{ r: i > 0 }}>{c}</th>{/each}
          </tr>
        </thead>
        <tbody>
          {#each rows as row (row[0])}
            <tr>
              {#each row as cell, i (i)}<td class={{ r: i > 0 }}>{cell}</td>{/each}
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {:else}
    <div class="plot">{@render children()}</div>
  {/if}
  {#if note}<span class="lbl">{note}</span>{/if}
</section>

<style>
  .framed {
    padding: 14px 16px;
  }
  section {
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
  }
  h2.plain {
    font-size: 13.5px;
  }
  /* Charts side by side keep one baseline when a legend wraps. */
  .plot {
    margin-top: auto;
    min-width: 0;
  }
  .right {
    gap: 4px 12px;
  }
  .toggle {
    all: unset;
    cursor: pointer;
    color: var(--muted);
    display: inline-flex;
    padding: 3px;
    border-radius: 5px;
  }
  .toggle:hover,
  .toggle[aria-pressed='true'] {
    color: var(--ink);
    background: var(--line-soft);
  }
  .toggle:focus-visible {
    outline: 2px solid var(--data-decode-model);
  }
  .table {
    max-height: 240px;
    overflow: auto;
  }
</style>
