<script lang="ts">
  /** XEN_ADMIN_TOKEN: what lets the console read requests by client, drain, and name its own requests. */
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { ServerKeys } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { badToken } from '../lib/logic/access.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import Alert from './Alert.svelte';
  import Dialog from './Dialog.svelte';
  import SecretField from './SecretField.svelte';

  let { keys, onchange }: { keys: ServerKeys; onchange: (k: ServerKeys) => void } = $props();
  const app = getApp();
  const admin = $derived(keys.admin);

  let token = $state('');
  let touched = $state(false);
  let busy = $state(false);
  let removing = $state(false);
  let notice = $state.raw<{ level: 'ok' | 'error'; title: string; text: string } | null>(null);

  async function act(title: string, done: string, fn: () => Promise<ServerKeys>): Promise<void> {
    busy = true;
    notice = null;
    try {
      const next = await fn();
      onchange(next);
      token = '';
      touched = false;
      notice = {
        level: 'ok',
        title: done,
        text: next.admin.restart_needed
          ? 'The running server takes it at its next start.'
          : 'It applies from the next start of the server.',
      };
    } catch (e) {
      notice = { level: 'error', title, text: errorText(e) };
    } finally {
      busy = false;
    }
  }

  function save(e: SubmitEvent): void {
    e.preventDefault();
    touched = true;
    if (badToken(token)) return;
    const value = token;
    void act('Not saved', admin.set ? 'Admin token changed' : 'Admin token set', () =>
      api.keys.setAdmin(value),
    );
  }
</script>

<section class="card panel" aria-labelledby="admin-token">
  <div class="spread">
    <div>
      <h2 class="big" id="admin-token">Admin token of the server</h2>
      <span class="lbl">
        The server's own <span class="mono">XEN_ADMIN_TOKEN</span>. The console sends it, browsers never see
        it.
      </span>
    </div>
    <span class={['badge', admin.set && 'ok']}>{admin.set ? '✓ set' : 'not set'}</span>
  </div>
  <p class="lbl wide">
    With it, Chat, benchmarks and Lab appear under their own names in Power and cost, and the console may read
    requests by client and drain the server from another machine. Without it, only programs on the server's
    own machine may.
    {#if admin.changed_at_ms !== null}Last changed {f.when(admin.changed_at_ms, app.now())}.{/if}
  </p>
  {#if notice}
    <Alert level={notice.level} title={notice.title} text={notice.text} ondismiss={() => (notice = null)} />
  {/if}
  {#if admin.restart_needed}
    <Alert
      level="warning"
      title="The running server still has the earlier one"
      text="It takes the new one at its next start."
    >
      {#snippet actions()}<a class="btn clear" href="#/serve">Open Serve</a>{/snippet}
    </Alert>
  {/if}
  {#if admin.can_change}
    <form class="form" onsubmit={save}>
      <SecretField
        label={admin.set ? 'New admin token' : 'Admin token'}
        bind:value={token}
        bind:touched
        hint="Put in your own, or generate one. It is kept in a file only its owner can read."
      />
      <div class="row">
        <button type="submit" class="btn primary" disabled={busy || token === ''}>
          {admin.set ? 'Change admin token' : 'Set admin token'}
        </button>
        {#if admin.set}
          <button type="button" class="btn danger" disabled={busy} onclick={() => (removing = true)}>
            Remove it
          </button>
        {/if}
      </div>
    </form>
  {:else}
    <Alert
      level="neutral"
      title="The admin token cannot be changed here"
      text={admin.cannot_change_reason ?? 'The environment decides it.'}
    />
  {/if}
</section>

{#if removing}
  <Dialog title="Remove the admin token?" onclose={() => (removing = false)}>
    <p>
      From the server's next start, Chat appears under this console's address, and a console on another
      machine can no longer read requests by client or drain the server.
    </p>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (removing = false)}>Keep it</button>
      <button
        type="button"
        class="btn danger"
        onclick={() => {
          removing = false;
          void act('Not removed', 'Admin token removed', () => api.keys.removeAdmin());
        }}
      >
        Remove token
      </button>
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
  .wide {
    max-width: 86ch;
  }
  .form {
    display: flex;
    flex-direction: column;
    gap: 10px;
    max-width: 620px;
  }
  .clear {
    background: transparent;
  }
</style>
