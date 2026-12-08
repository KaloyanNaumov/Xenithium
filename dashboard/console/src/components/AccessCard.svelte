<script lang="ts">
  /** Who may use this console: anyone who reaches it, or browsers that signed in with a token. */
  import { onMount } from 'svelte';
  import * as api from '../lib/api/console.ts';
  import { ApiError, errorText } from '../lib/api/http.ts';
  import type { Access } from '../lib/api/types.ts';
  import { badToken } from '../lib/logic/access.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import Alert from './Alert.svelte';
  import Dialog from './Dialog.svelte';
  import SecretField from './SecretField.svelte';

  const app = getApp();
  let access = $state.raw<Access | null>(null);
  let error = $state<string | null>(null);
  let notice = $state.raw<{ level: 'ok' | 'error'; title: string; text: string } | null>(null);
  let busy = $state(false);

  let want = $state<'off' | 'token' | null>(null);
  let token = $state('');
  let touched = $state(false);
  let confirmOff = $state(false);

  async function load(): Promise<void> {
    try {
      access = await api.access.get();
      error = null;
    } catch (e) {
      error = errorText(e);
    }
  }
  onMount(() => void load());

  const mode = $derived(want ?? access?.auth ?? 'off');
  const bad = $derived(badToken(token));
  const changing = $derived(access?.auth === 'token');

  function pick(next: 'off' | 'token'): void {
    want = next;
    notice = null;
  }

  async function act(
    title: string,
    fn: () => Promise<Access>,
    done: { title: string; text: string },
  ): Promise<void> {
    busy = true;
    notice = null;
    try {
      access = await fn();
      want = null;
      token = '';
      touched = false;
      notice = { level: 'ok', ...done };
    } catch (e) {
      notice = { level: 'error', title, text: errorText(e) };
      if (e instanceof ApiError && e.status === 403) void load();
    } finally {
      busy = false;
    }
  }

  function saveToken(e: SubmitEvent): void {
    e.preventDefault();
    touched = true;
    if (bad) return;
    const value = token;
    void act('Token not saved', () => api.access.useToken(value), {
      title: changing ? 'Token changed' : 'The console asks for its token',
      text: 'This browser stays signed in. Every other browser has to sign in with the new token.',
    });
  }

  function turnOff(): void {
    if (access && !access.loopback_only) confirmOff = true;
    else off(false);
  }

  function off(confirmed: boolean): void {
    confirmOff = false;
    void act('Not turned off', () => api.access.turnOff(confirmed), {
      title: 'The console asks for no token',
      text: access?.loopback_only
        ? 'Only programs on this machine reach it.'
        : `Anyone who reaches ${access?.bind ?? 'it'} can use it.`,
    });
  }

  async function signOut(): Promise<void> {
    try {
      await api.signOut();
      app.needsToken = true;
    } catch (e) {
      notice = { level: 'error', title: 'Not signed out', text: errorText(e) };
    }
  }
</script>

{#if error}
  <Alert level="error" title="Access did not load" text={error}>
    {#snippet actions()}<button type="button" class="btn" onclick={load}>Try again</button>{/snippet}
  </Alert>
{/if}
{#if notice}
  <Alert level={notice.level} title={notice.title} text={notice.text} ondismiss={() => (notice = null)} />
{/if}

{#if access}
  <section class="card panel" aria-labelledby="access">
    <div class="spread">
      <div>
        <h2 class="big" id="access">Sign-in to this console</h2>
        <span class="lbl">
          Who may open this console. It listens on <span class="mono">{access.bind}</span>,
          {access.loopback_only ? 'reachable from this machine only' : 'reachable from the network'}
        </span>
      </div>
      <span
        class={[
          'badge',
          access.auth === 'token' && 'ok',
          access.auth === 'off' && !access.loopback_only && 'warning',
        ]}
      >
        {access.auth === 'token' ? '✓ token required' : access.loopback_only ? 'no token' : '! no token'}
      </span>
    </div>

    {#if access.auth === 'off' && !access.loopback_only && mode === 'off'}
      <Alert
        level="warning"
        title="Anyone who reaches {access.bind} can use this console"
        text="They can start and stop the server, change its settings and read every client's requests. Turn the token on, or listen on 127.0.0.1."
      />
    {/if}
    {#if !access.can_change}
      <Alert
        level="neutral"
        title="Access cannot be changed here"
        text={access.cannot_change_reason ?? 'The environment decides it.'}
      />
    {/if}

    <fieldset disabled={!access.can_change || busy}>
      <legend class="vh">Access</legend>
      <label class={['choice', mode === 'off' && 'on']}>
        <input type="radio" name="auth" checked={mode === 'off'} onchange={() => pick('off')} />
        <span>
          <b>No token</b>
          <span class="lbl">
            {access.loopback_only
              ? 'The default while the console listens on this machine only.'
              : 'Everyone on the network can use the console.'}
          </span>
        </span>
      </label>
      <label class={['choice', mode === 'token' && 'on']}>
        <input type="radio" name="auth" checked={mode === 'token'} onchange={() => pick('token')} />
        <span>
          <b>Ask for a token</b>
          <span class="lbl">
            Browsers sign in once with it. Use this when the console listens on the network.
          </span>
        </span>
      </label>

      {#if mode === 'token'}
        <form class="token" onsubmit={saveToken}>
          <SecretField
            label={changing ? 'New console token' : 'Console token'}
            bind:value={token}
            bind:touched
            hint="Copy it now: only a hash of it is kept, so it cannot be shown again."
          />
          <div class="row">
            <button type="submit" class="btn primary" disabled={token === ''}>
              {changing ? 'Change token' : 'Turn the token on'}
            </button>
            {#if access.signed_in}
              <button type="button" class="btn" onclick={signOut}>Sign out of this browser</button>
            {/if}
          </div>
        </form>
      {:else if access.auth === 'token'}
        <div class="row">
          <button type="button" class="btn danger" onclick={turnOff}>Turn the token off</button>
        </div>
      {/if}
    </fieldset>

    <details>
      <summary>Setting it without this screen</summary>
      <p class="lbl">
        Start the launcher with <code class="mono">XEN_CONSOLE_TOKEN</code> set to the token, or with
        <code class="mono">XEN_CONSOLE_AUTH=off</code> to ask for none. Either wins over this screen, which then
        shows it and cannot change it. Listening on the network with neither set, the launcher refuses to start.
      </p>
    </details>
  </section>
{/if}

{#if confirmOff && access}
  <Dialog title="Turn the token off?" onclose={() => (confirmOff = false)}>
    <p>
      The console listens on <span class="mono">{access.bind}</span>. Without a token, anyone who reaches it
      can start and stop the server, change its settings and read every client's requests.
    </p>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (confirmOff = false)}>Keep the token</button>
      <button type="button" class="btn danger" onclick={() => off(true)}>Turn it off</button>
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
  fieldset {
    border: 0;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }
  .choice {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    border: 1px solid var(--line-rule);
    border-radius: 8px;
    cursor: pointer;
    font-size: 13.5px;
  }
  .choice.on {
    border-color: var(--ink);
  }
  .choice b {
    display: block;
  }
  .token {
    display: flex;
    flex-direction: column;
    gap: 10px;
    max-width: 620px;
    padding-top: 4px;
  }
  summary {
    cursor: pointer;
    font-size: 13px;
    color: var(--muted);
  }
  details p {
    margin-top: 6px;
    max-width: 78ch;
  }
</style>
