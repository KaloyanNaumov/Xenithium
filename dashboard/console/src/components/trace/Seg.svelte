<script lang="ts" generics="T extends string | number | boolean">
  /** Buttons that pick one of a few, the picked one filled. */
  interface Props {
    label: string;
    options: readonly (readonly [T, string])[];
    value: T;
    onpick: (v: T) => void;
    big?: boolean;
  }
  let { label, options, value, onpick, big = false }: Props = $props();
</script>

<span class={['seg', big && 'big']} role="group" aria-label={label}>
  {#each options as [v, text] (String(v))}
    <button type="button" aria-pressed={v === value} onclick={() => v !== value && onpick(v)}>{text}</button>
  {/each}
</span>

<style>
  .seg {
    display: inline-flex;
    border: 1px solid var(--line-control);
    border-radius: 8px;
    overflow: hidden;
    flex: none;
  }
  button {
    font: inherit;
    font-size: 13px;
    padding: 0 11px;
    min-height: 32px;
    border: 0;
    border-right: 1px solid var(--line-control);
    background: var(--white);
    color: var(--ink-2);
    cursor: pointer;
    transition:
      background-color var(--base) var(--ease),
      color var(--base) var(--ease);
  }
  button:last-child {
    border-right: 0;
  }
  button:hover {
    background: var(--fill-hover);
  }
  button[aria-pressed='true'] {
    background: var(--ink);
    color: var(--white);
    font-weight: 650;
  }
  button:focus-visible {
    outline: 2px solid var(--data-decode-model);
    outline-offset: -2px;
  }
  .big button {
    min-height: 40px;
    font-size: 14px;
    padding: 0 16px;
  }
  @media (forced-colors: active) {
    button[aria-pressed='true'] {
      forced-color-adjust: none;
      background: Highlight;
      color: HighlightText;
    }
  }
</style>
