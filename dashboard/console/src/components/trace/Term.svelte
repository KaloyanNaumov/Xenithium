<script lang="ts" module>
  /** Plain words with their technical names, one line each. */
  export const GLOSSARY = {
    token:
      'A small piece of text: a word, part of a word or a sign. The model reads and writes tokens, not letters.',
    layer:
      'One stage of the model. Your words pass through all of them, each one refining the numbers a little.',
    specialist:
      'An "expert": a small network that is good at some kinds of words. Each layer asks only a few.',
    memory: 'The KV cache: what the model keeps about every earlier word, so it never has to reread them.',
    notebook: 'The state of a Gated DeltaNet layer: a fixed-size summary it updates with each word.',
    helper:
      'The drafter (MTP): a tiny extra layer that guesses the next words cheaply, so the big model can check several at once.',
    core: 'An Xe core: one of the small processors on the card. Each has vector engines and matrix engines.',
  } as const;
  export type GlossaryKey = keyof typeof GLOSSARY;
</script>

<script lang="ts">
  /**
   * A dotted word that says what it means on hover and on focus. The meaning is in the page only while it
   * shows, so it is never read as part of the sentence around it.
   */
  let { term, text }: { term: GlossaryKey; text?: string } = $props();
  const id = $props.id();
  let open = $state(false);
</script>

<span class="wrap">
  <button
    type="button"
    class="term"
    aria-describedby={open ? id : undefined}
    onmouseenter={() => (open = true)}
    onmouseleave={() => (open = false)}
    onfocus={() => (open = true)}
    onblur={() => (open = false)}
    onkeydown={(e) => e.key === 'Escape' && (open = false)}
  >
    {text ?? term}
  </button>{#if open}<span class="tip" role="tooltip" {id}>{GLOSSARY[term]}</span>{/if}
</span>

<style>
  .wrap {
    position: relative;
  }
  .term {
    font: inherit;
    color: inherit;
    background: none;
    border: 0;
    padding: 0;
    border-bottom: 1.5px dotted var(--muted);
    cursor: help;
  }
  .tip {
    position: absolute;
    left: 0;
    top: calc(100% + 6px);
    z-index: 30;
    width: max-content;
    max-width: min(300px, 80vw);
    padding: 6px 9px;
    border-radius: 6px;
    background: var(--ink);
    color: var(--white);
    font-family: var(--ui);
    font-size: 12.5px;
    font-weight: 400;
    line-height: 1.4;
    white-space: normal;
    pointer-events: none;
  }
</style>
