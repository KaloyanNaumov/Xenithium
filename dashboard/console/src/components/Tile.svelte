<script lang="ts">
  import type { Snippet } from 'svelte';

  interface Props {
    label: string;
    value: string;
    sub?: string | null;
    /** A shorter sub for phones */
    short?: string | null;
    /** What a screen reader says: "Decode step, 11.4 milliseconds, 1.28 times the floor" */
    spoken?: string | null;
    swatch?: string | null;
    bar?: Snippet;
    frame?: boolean;
    title?: string | null;
    /** Makes the tile a button that opens more detail */
    onopen?: (() => void) | null;
    expanded?: boolean;
  }
  let {
    label,
    value,
    sub = null,
    short = null,
    spoken = null,
    swatch = null,
    bar,
    frame = true,
    title = null,
    onopen = null,
    expanded = false,
  }: Props = $props();
  const words = $derived(spoken ?? `${label}, ${value}${sub ? `, ${sub}` : ''}`);
</script>

{#snippet inside()}
  <span class="lbl">
    {#if swatch}<i class="sw" style:background={swatch}></i>{/if}{label}
  </span>
  <span class="v">{value}</span>
  {#if bar}<span class="bar">{@render bar()}</span>{/if}
  {#if sub}<span class={['lbl num', short && 'long']}>{sub}</span>{/if}
  {#if short}<span class="lbl num short">{short}</span>{/if}
{/snippet}

{#if onopen}
  <button
    type="button"
    class={['tile', frame && 'card framed']}
    aria-expanded={expanded}
    {title}
    onclick={onopen}
  >
    <span class="vh">{words}</span>
    <span class="seen" aria-hidden="true">{@render inside()}</span>
  </button>
{:else}
  <div class={['tile', frame && 'card framed']} role="group" aria-label={words} {title}>
    {@render inside()}
  </div>
{/if}

<style>
  .tile {
    display: flex;
    flex-direction: column;
    position: relative;
    gap: 4px;
    min-width: 0;
  }
  .seen {
    display: contents;
  }
  .framed {
    padding: 14px 16px;
  }
  button.tile {
    font: inherit;
    color: inherit;
    text-align: left;
    cursor: pointer;
    transition: border-color var(--fast) var(--ease);
  }
  button.tile:hover,
  button.tile[aria-expanded='true'] {
    border-color: var(--ink);
  }
  .v {
    font-size: 26px;
    font-weight: 700;
    font-stretch: 110%;
    letter-spacing: -0.01em;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
  }
  .short {
    display: none;
  }
  @media (max-width: 560px) {
    .long {
      display: none;
    }
    .short {
      display: inline;
      font-size: 12px;
    }
    .framed {
      padding: 12px 14px;
    }
    .v {
      font-size: 22px;
    }
  }
</style>
