<script lang="ts">
  /** A field for a key or token: your own, or a generated one. Hidden until shown. */
  import { badToken, makeToken } from '../lib/logic/access.ts';
  import CopyButton from './CopyButton.svelte';

  interface Props {
    label: string;
    value: string;
    /** Show what is wrong with it, also before the field was left */
    touched?: boolean;
    /** What generated ones start with */
    prefix?: string;
    hint: string;
  }
  let { label, value = $bindable(), touched = $bindable(false), prefix = '', hint }: Props = $props();
  const id = $props.id();
  let shown = $state(false);
  const bad = $derived(badToken(value));
  const wrong = $derived(touched && bad !== null);

  function generate(): void {
    value = prefix + makeToken();
    shown = true;
    touched = false;
  }
</script>

<label class="field">
  {label}
  <input
    class="inp mono"
    type={shown ? 'text' : 'password'}
    autocomplete="new-password"
    spellcheck="false"
    bind:value
    aria-invalid={wrong}
    aria-describedby={wrong ? `${id}-bad` : `${id}-hint`}
    onblur={() => (touched = value !== '')}
  />
</label>
{#if wrong}<span class="t-error wrong" id="{id}-bad">× {bad}</span>{/if}
<div class="row">
  <button type="button" class="btn small" onclick={generate}>Generate</button>
  <button type="button" class="btn small" disabled={value === ''} onclick={() => (shown = !shown)}>
    {shown ? 'Hide' : 'Show'}
  </button>
  {#if value !== ''}<CopyButton text={value} what={label.toLowerCase()} small />{/if}
  <span class="lbl" id="{id}-hint">{hint}</span>
</div>

<style>
  .inp {
    color: var(--ink);
  }
  .wrong {
    font-size: 12.5px;
  }
</style>
