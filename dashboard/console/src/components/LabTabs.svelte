<script lang="ts">
  import { REQUEST_TRACE } from '../lib/features.ts';
  import { href } from '../lib/state/route.ts';

  let { on }: { on: 'experiments' | 'trace' } = $props();
</script>

{#if REQUEST_TRACE}
  <nav aria-label="Lab">
    <a href={href('lab')} aria-current={on === 'experiments' ? 'page' : undefined}>Experiments</a>
    <a href={href('lab', 'trace')} aria-current={on === 'trace' ? 'page' : undefined}>Request trace</a>
  </nav>
{/if}

<style>
  nav {
    display: flex;
    gap: 4px;
    border-bottom: 1px solid var(--line-rule);
  }
  a {
    padding: 9px 14px;
    font-size: 14px;
    color: var(--ink-2);
    text-decoration: none;
    border-bottom: 2px solid transparent;
    margin-bottom: -1px;
    transition:
      border-color var(--base) var(--ease),
      color var(--base) var(--ease);
  }
  a:hover {
    color: var(--ink);
    border-bottom-color: var(--line-control);
  }
  a[aria-current='page'] {
    border-bottom-color: var(--ink);
    color: var(--ink);
    font-weight: 650;
  }
</style>
