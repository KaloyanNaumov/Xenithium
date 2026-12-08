<script lang="ts">
  /** A screen's views as a row of links: the page's own tabs (Configure's settings and presets, Benchmarks'). */
  let { label, views }: { label: string; views: { name: string; href: string; on: boolean }[] } = $props();
</script>

<nav aria-label={label}>
  {#each views as v (v.name)}
    <a class={['btn', v.on ? 'on' : 'quiet']} href={v.href} aria-current={v.on ? 'page' : undefined}>
      {v.name}
    </a>
  {/each}
</nav>

<style>
  nav {
    display: flex;
    gap: 4px;
    padding: 4px;
    background: var(--fill-hover);
    border-radius: 10px;
  }
  .on {
    border-color: transparent;
    animation: fade var(--base) var(--ease);
  }
</style>
