<script lang="ts">
  /** Gives, Takes, Output, Memory: always four rows, in that order. */
  import type { PriceRows } from '../lib/logic/settings.ts';

  let { rows, changesOutput }: { rows: PriceRows; changesOutput: boolean } = $props();
  const list = $derived([
    ['Gives', rows.gives],
    ['Takes', rows.takes],
    ['Output', rows.output],
    ['Memory', rows.memory],
  ] as const);
</script>

<dl>
  {#each list as [name, text] (name)}
    <div>
      <dt>{name}</dt>
      <dd class="num">
        {text}
        {#if name === 'Output' && changesOutput}<span class="badge warning">! changes output</span>{/if}
      </dd>
    </div>
  {/each}
</dl>

<style>
  dl {
    margin: 0;
  }
  div {
    display: grid;
    grid-template-columns: 80px minmax(0, 1fr);
    gap: 10px;
    padding: 8px 0;
    border-top: 1px solid var(--line-soft);
    font-size: 13.5px;
  }
  dt {
    font-weight: 650;
  }
  dd {
    margin: 0;
  }
</style>
