<script lang="ts">
  /**
   * Keeps its content's last height while `holding`: a screen that empties itself to load another model's data would
   * otherwise shorten the page, the window would scroll up and the page would jump.
   */
  import type { Snippet } from 'svelte';

  let { holding, children }: { holding: boolean; children: Snippet } = $props();

  let height = $state(0);
  let held = $state(0);

  $effect(() => {
    if (!holding) held = height;
  });
</script>

<div
  bind:clientHeight={height}
  style:min-height={holding && held > 0 ? `${held}px` : null}
  aria-busy={holding}
>
  {@render children()}
</div>

<style>
  div {
    display: flex;
    flex-direction: column;
    gap: inherit;
    min-width: 0;
  }
</style>
