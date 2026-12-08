<script lang="ts">
  /** Copies text, and says what happened in the same word. */
  let { text, what, small = false }: { text: string; what: string; small?: boolean } = $props();
  let result = $state<'idle' | 'done' | 'failed'>('idle');

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      result = 'done';
    } catch {
      // Over plain HTTP from another machine the clipboard is not available.
      result = 'failed';
    }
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
