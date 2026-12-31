<script lang="ts">
  /** One formula: KaTeX's output when it typesets, the LaTeX source in code style when it does not parse. */
  import { renderMath } from '../lib/logic/math.ts';

  interface Props {
    latex: string;
    display: boolean;
  }
  let { latex, display }: Props = $props();
  const html = $derived(renderMath(latex, display));
</script>

<!-- eslint-disable svelte/no-at-html-tags -- the only HTML printed is KaTeX's own output (lib/logic/math.ts never
     passes `trust`), never the answer's text. -->
{#if html !== null}<span class="math" class:display>{@html html}</span>{:else}<code class="mono">
    {display ? '$$' + latex + '$$' : '$' + latex + '$'}
  </code>{/if}

<style>
  .math {
    white-space: normal; /* KaTeX positions its own boxes; the paragraph's pre-wrap must not pad them. */
  }
  .display {
    display: block;
    text-align: center;
    margin: 4px 0;
    overflow-x: auto;
  }
</style>
