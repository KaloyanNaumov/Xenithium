<script lang="ts">
  /** The way from an alert to the setting or page that answers it. */
  import type { AlertView } from '../lib/state/alerts.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';

  let { alert, onfollow = () => {} }: { alert: AlertView; onfollow?: () => void } = $props();
  const app = getApp();

  // The setting's human name, when its catalogue is at hand; the key otherwise.
  const name = $derived(
    app.draft.catalogue?.settings.find((s) => s.key === alert.setting)?.name ??
      { XEN_KV_POOL_TOKENS: 'KV pool', XEN_SLOTS: 'Streams at once', XEN_KV: 'KV precision' }[
        alert.setting ?? ''
      ] ??
      alert.setting,
  );
</script>

{#if alert.setting}
  <a class="btn" href={href('configure', app.modelId, { setting: alert.setting })} onclick={onfollow}>
    Open {name} setting
  </a>
{:else if alert.code.startsWith('budget') || alert.code.startsWith('energy') || alert.code.startsWith('power')}
  <a class="btn" href={href('power')} onclick={onfollow}>Open Power and cost</a>
{:else if alert.code === 'engine_stream_short'}
  <!-- the backend's relay: the answer is a restart, which Serve offers -->
  <a class="btn" href={href('serve')} onclick={onfollow}>Open Serve</a>
{:else}
  <a class="btn" href={href('logs')} onclick={onfollow}>Open logs</a>
{/if}

<style>
  .btn {
    background: transparent;
  }
</style>
