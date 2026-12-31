<script lang="ts">
  /** Copies text, and says what happened in the same word. */
  import { copyText } from '../lib/logic/clipboard.ts';
  let { text, what, small = false }: { text: string; what: string; small?: boolean } = $props();
  let result = $state<'idle' | 'done' | 'failed'>('idle');

  async function copy(): Promise<void> {
    // Over plain HTTP from another machine the clipboard API is missing; copyText falls back to a selection copy.
    result = (await copyText(text, { clipboard: navigator.clipboard, document })) ? 'done' : 'failed';
    setTimeout(() => (result = 'idle'), 2000);
  }
</script>

<button type="button" class={['btn', small && 'small']} onclick={copy}>
  <span aria-live="polite">
    {result === 'done' ? 'Copied' : result === 'failed' ? 'Select and copy' : 'Copy'}<span class="vh">
      {what}
    </span>
  </span>
</button>
