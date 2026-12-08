<script lang="ts">
  import * as f from '../lib/format/format.ts';
  import { getApp } from '../lib/state/app.svelte.ts';

  let { limit }: { limit: number } = $props();
  const app = getApp();
  const ICON = { ok: '✓', info: '·', warn: '!', error: '×' } as const;
  const CLASS = { ok: 't-ok', info: 't-muted', warn: 't-warning', error: 't-error' } as const;
  const WORD = { ok: 'Done:', info: 'Note:', warn: 'Warning:', error: 'Error:' } as const;
</script>

<ul>
  {#each app.activity.slice(0, limit) as a (`${a.at_ms}${a.text}`)}
    <li>
      <span class={['icon', CLASS[a.level]]} aria-hidden="true">{ICON[a.level]}</span>
      <span><span class="vh">{WORD[a.level]}</span><span class="num">{f.clock(a.at_ms)}</span> {a.text}</span>
    </li>
  {/each}
</ul>

<style>
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 13px;
  }
  li {
    display: flex;
    gap: 8px;
  }
  .icon {
    font-weight: 700;
  }
</style>
