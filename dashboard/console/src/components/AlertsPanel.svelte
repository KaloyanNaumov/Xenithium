<script lang="ts">
  /** Every active alert, and what happened lately. Alerts clear when their condition clears. */
  import * as f from '../lib/format/format.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import ActivityList from './ActivityList.svelte';
  import AlertAction from './AlertAction.svelte';
  import Alert from './Alert.svelte';
  import Dialog from './Dialog.svelte';

  let { onclose }: { onclose: () => void } = $props();
  const app = getApp();
</script>

<Dialog title="Alerts" {onclose} width={480} side="right">
  {#if app.alerts.length === 0}
    <p class="sub">Nothing needs attention.</p>
  {/if}
  <div class="stack">
    {#each app.alerts as a (a.id)}
      <Alert
        level={a.level === 'error' ? 'error' : 'warning'}
        title="{f.clock(a.at_ms)} · {a.title}"
        text={a.text}
      >
        {#snippet actions()}<AlertAction alert={a} onfollow={onclose} />{/snippet}
      </Alert>
    {/each}
  </div>
  {#if app.activity.length > 0}
    <h2>Recent</h2>
    <ActivityList limit={8} />
  {/if}
  {#snippet actions()}
    <a class="btn" href="#/logs" onclick={onclose}>Open logs</a>
    <button type="button" class="btn primary" onclick={onclose}>Close</button>
  {/snippet}
</Dialog>
