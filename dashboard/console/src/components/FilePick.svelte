<script lang="ts">
  /** A button that chooses .json files. */
  import Icon from './Icon.svelte';

  let {
    label,
    onfile,
    disabled = false,
  }: { label: string; onfile: (f: File) => void; disabled?: boolean } = $props();
  let input: HTMLInputElement;
</script>

<button type="button" class="btn" {disabled} onclick={() => input.click()}>
  <Icon name="upload" />{label}
</button>
<input
  bind:this={input}
  type="file"
  accept=".json,application/json"
  hidden
  onchange={() => {
    for (const f of input.files ?? []) onfile(f);
    input.value = '';
  }}
/>
