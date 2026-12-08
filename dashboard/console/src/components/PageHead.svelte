<script lang="ts">
  import type { Snippet } from 'svelte';

  interface Props {
    title: string;
    sub?: string | null;
    mono?: boolean;
    below?: Snippet;
    actions?: Snippet;
    /** Phones show the actions elsewhere */
    deskActions?: boolean;
    /** A shorter sub for phones, in mono */
    short?: string | null;
  }
  let {
    title,
    sub = null,
    mono = false,
    below,
    actions,
    deskActions = false,
    short = null,
  }: Props = $props();
</script>

<div class="head">
  <div class="words">
    <h1>{title}</h1>
    {#if sub}<span class={['sub num', mono && 'mono', short && 'long']}>{sub}</span>{/if}
    {#if short}<span class="lbl mono short">{short}</span>{/if}
    {@render below?.()}
  </div>
  {#if actions}<div class={['row', deskActions && 'desk']}>{@render actions()}</div>{/if}
</div>

<style>
  .words {
    display: flex;
    flex-direction: column;
    gap: 5px;
    min-width: 0;
  }
  .short {
    display: none;
  }
  @media (max-width: 560px) {
    h1 {
      font-size: 22px;
    }
    .desk,
    .long {
      display: none;
    }
    .short {
      display: inline;
      font-size: 12px;
    }
  }
</style>
