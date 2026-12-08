<script lang="ts">
  /**
   * XEN_ADMIN_TOKEN: how this console reaches the server. The console makes the token, gives it to the servers it
   * launches and sends it with its own calls; a browser sees only its state, never the token.
   */
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { ServerKeys } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import Alert from './Alert.svelte';
  import Dialog from './Dialog.svelte';

  let { keys, onchange }: { keys: ServerKeys; onchange: (k: ServerKeys) => void } = $props();
  const app = getApp();
  const admin = $derived(keys.admin);

  let busy = $state(false);
  let confirming = $state(false);
  let notice = $state.raw<{ level: 'ok' | 'error'; title: string; text: string } | null>(null);

  async function regenerate(): Promise<void> {
    confirming = false;
    busy = true;
    notice = null;
    try {
      onchange(await api.keys.regenerateAdmin());
      notice = {
        level: 'ok',
        title: 'Admin token regenerated',
        text: 'The server takes it at its next start.',
      };
    } catch (e) {
      notice = { level: 'error', title: 'Not regenerated', text: errorText(e) };
    } finally {
      busy = false;
    }
  }
</script>

<section class="card panel" aria-labelledby="admin-token">
  <div class="spread">
    <div>
      <h2 class="big" id="admin-token">How this console reaches the server</h2>
      <span class="lbl">Nothing to set: the console makes the server's admin token itself.</span>
    </div>
    <span class="badge ok">
      {admin.source === 'environment' ? '✓ set in console.env' : '✓ made by the console'}
    </span>
  </div>
  {#if notice}
    <Alert level={notice.level} title={notice.title} text={notice.text} ondismiss={() => (notice = null)} />
  {/if}
  {#if admin.restart_needed}
    <Alert
      level="warning"
      title="The running server still has the earlier admin token"
      text="Until it restarts, Chat, benchmarks and Lab are not named in Power and cost, and while every client is asked for an API key they get 401."
    >
      {#snippet actions()}<a class="btn clear" href="#/serve">Open Serve</a>{/snippet}
    </Alert>
  {/if}
  <details>
    <summary>What it is, and when to touch it</summary>
    <div class="more">
      <p class="lbl">
        The console gives the server's admin token (<span class="mono">XEN_ADMIN_TOKEN</span>) to every server
        it launches and sends it with Chat, benchmarks and Lab. So they go on working while every client is
        asked for an API key, appear under their own names in Power and cost, and the console may drain the
        server before a restart. Browsers never see it.
        {#if admin.changed_at_ms !== null}Made {f.when(admin.changed_at_ms, app.now())}.{/if}
      </p>
      <p class="lbl">
        A script on another machine that calls the server's admin endpoints (the requests log, drain) needs a
        token it knows: put your own in <span class="mono">XEN_ADMIN_TOKEN</span> in
        <span class="mono">config/console.env</span> and run
        <span class="mono">scripts/console.sh restart</span>. The console then uses that one.
      </p>
      {#if admin.can_change}
        <div class="row">
          <button type="button" class="btn" disabled={busy} onclick={() => (confirming = true)}>
            Regenerate
          </button>
          <span class="lbl">If it may have leaked.</span>
        </div>
      {:else}
        <Alert
          level="neutral"
          title="It is set in console.env"
          text={admin.cannot_change_reason ?? 'The environment decides it.'}
        />
      {/if}
    </div>
  </details>
</section>

{#if confirming}
  <Dialog title="Regenerate the admin token?" onclose={() => (confirming = false)}>
    <p>
      The running server keeps the earlier one until its next start. Until then Chat, benchmarks and Lab are
      not named in Power and cost, and while every client is asked for an API key they get 401.
    </p>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (confirming = false)}>Keep it</button>
      <button type="button" class="btn danger" onclick={regenerate}>Regenerate</button>
    {/snippet}
  </Dialog>
{/if}

<style>
  .panel {
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .more {
    display: flex;
    flex-direction: column;
    gap: 10px;
    margin-top: 8px;
    max-width: 86ch;
  }
  .row {
    align-items: center;
  }
  summary {
    cursor: pointer;
    font-size: 13px;
    color: var(--muted);
  }
  .clear {
    background: transparent;
  }
</style>
