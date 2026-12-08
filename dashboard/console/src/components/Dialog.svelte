<script lang="ts" module>
  /** What had the focus before each dialog, also when that was in a dialog that has closed since. */
  const openers = new WeakMap<Element, Element | null>();
</script>

<script lang="ts">
  /** A modal dialog on the platform's own element: focus trap, Escape and backdrop included. */
  import type { Snippet } from 'svelte';
  import { modal } from '../lib/motion.ts';
  import Icon from './Icon.svelte';

  interface Props {
    title: string;
    onclose: () => void;
    children: Snippet;
    actions?: Snippet;
    width?: number;
    /** A drawer along one side of the window, for lists and settings beside the work */
    side?: 'left' | 'right' | null;
  }
  let { title, onclose, children, actions, width = 480, side = null }: Props = $props();
  const id = $props.id();
  let heading = $state.raw<HTMLElement | null>(null);

  // A dialog that turns to another page loses the button that had the focus; its new title takes it.
  $effect(() => {
    void title;
    if (document.activeElement === document.body) heading?.focus();
  });

  function open(node: HTMLDialogElement): () => void {
    let before = document.activeElement;
    openers.set(node, before);
    node.showModal();
    return () => {
      node.close();
      while (before && !before.isConnected) {
        const dialog: Element | null = before.closest('dialog');
        before = dialog ? (openers.get(dialog) ?? null) : null;
      }
      if (before instanceof HTMLElement) before.focus();
    };
  }
</script>

<dialog
  {@attach open}
  transition:modal={{ side }}
  class={[side && 'drawer', side]}
  aria-labelledby="{id}-title"
  style:max-width="{width}px"
  oncancel={(e) => {
    e.preventDefault();
    onclose();
  }}
  onpointerdown={(e) => {
    if (e.target === e.currentTarget) onclose();
  }}
>
  <div class="box">
    <div class="title">
      <h2 class="big" id="{id}-title" tabindex="-1" bind:this={heading}>{title}</h2>
      {#if side}
        <button type="button" class="btn quiet x" aria-label="Close {title}" onclick={onclose}>
          <Icon name="close" size={18} />
        </button>
      {/if}
    </div>
    {@render children()}
    {#if actions}<div class="row end">{@render actions()}</div>{/if}
  </div>
</dialog>

<style>
  dialog {
    width: calc(100vw - 32px);
    padding: 0;
    border: 1px solid var(--line-rule);
    border-radius: 12px;
    color: var(--ink);
    box-shadow: 0 16px 48px rgb(18 24 38 / 0.24);
  }
  dialog::backdrop {
    background: rgb(14 20 32 / calc(0.45 * var(--shade, 1)));
  }
  .drawer {
    height: 100dvh;
    max-height: none;
    border-radius: 0;
    border-width: 0 0 0 1px;
    margin: 0 0 0 auto;
  }
  .drawer.left {
    margin: 0 auto 0 0;
    border-width: 0 1px 0 0;
  }
  .box {
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .drawer .box {
    min-height: 100%;
  }
  .drawer .end {
    margin-top: auto;
  }
  .title {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  h2:focus {
    outline: none;
  }
  .x {
    padding: 0 11px;
    margin-right: -8px;
  }
  .end {
    justify-content: flex-end;
  }
</style>
