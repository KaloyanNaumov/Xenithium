<script lang="ts">
  /** Asks for one name. onsubmit returns an error to show, or null when it worked. */
  import Alert from './Alert.svelte';
  import Dialog from './Dialog.svelte';

  interface Props {
    title: string;
    label: string;
    action: string;
    hint?: string | null;
    initial?: string;
    onsubmit: (name: string) => Promise<string | null>;
    onclose: () => void;
  }
  let { title, label, action, hint = null, initial = '', onsubmit, onclose }: Props = $props();
  const id = $props.id();
  // The dialog opens with this name and then belongs to the person typing.
  // svelte-ignore state_referenced_locally
  let name = $state(initial);
  let error = $state<string | null>(null);
  let busy = $state(false);

  async function submit(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    const clean = name.trim();
    if (clean === '') return;
    busy = true;
    error = await onsubmit(clean);
    busy = false;
    if (error === null) onclose();
  }
</script>

<Dialog {title} {onclose}>
  <form id="{id}-form" class="stack" onsubmit={submit}>
    {#if error}<Alert level="error" title="Not saved" text={error} />{/if}
    <label class="field">
      {label}
      <input class="inp" bind:value={name} maxlength="80" required />
    </label>
    {#if hint}<span class="lbl">{hint}</span>{/if}
  </form>
  {#snippet actions()}
    <button type="button" class="btn" onclick={onclose}>Cancel</button>
    <button type="submit" form="{id}-form" class="btn primary" disabled={busy || name.trim() === ''}>
      {action}
    </button>
  {/snippet}
</Dialog>
