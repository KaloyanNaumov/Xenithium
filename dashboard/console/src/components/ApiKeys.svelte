<script lang="ts">
  /** The keys clients send to the server: who they are, whether one is needed, and turning one off. */
  import { flip } from 'svelte/animate';
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { ApiKey, ServerKeys } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { badKeyName, badToken } from '../lib/logic/access.ts';
  import { moving, rise } from '../lib/motion.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import Alert from './Alert.svelte';
  import CopyButton from './CopyButton.svelte';
  import Dialog from './Dialog.svelte';
  import Icon from './Icon.svelte';
  import SecretField from './SecretField.svelte';

  let { keys, onchange }: { keys: ServerKeys; onchange: (k: ServerKeys) => void } = $props();
  const app = getApp();

  let error = $state<string | null>(null);
  let busy = $state(false);
  let adding = $state(false);
  let removing = $state.raw<ApiKey | null>(null);
  let requiring = $state(false);
  /** The key just made, shown this once */
  let made = $state.raw<{ name: string; key: string } | null>(null);

  let name = $state('');
  let key = $state('');
  let touched = $state(false);

  const locked = $derived(!keys.can_change || !keys.supported);
  const currency = $derived(app.power?.currency ?? 'USD');
  // The server listens on every address; a client needs one it can reach, as this browser did.
  const base = $derived(
    (app.server?.url ?? 'http://SERVER:8000').replace('//0.0.0.0', `//${location.hostname}`),
  );
  const badName = $derived(
    badKeyName(
      name,
      keys.keys.map((k) => k.name),
    ),
  );
  const example = $derived(`curl ${base}/v1/models -H "Authorization: Bearer ${made?.key ?? 'KEY'}"`);

  async function act(fn: () => Promise<ServerKeys>): Promise<boolean> {
    busy = true;
    error = null;
    try {
      onchange(await fn());
      return true;
    } catch (e) {
      error = errorText(e);
      return false;
    } finally {
      busy = false;
    }
  }

  function open(): void {
    name = '';
    key = '';
    touched = false;
    error = null;
    adding = true;
  }

  async function add(e?: SubmitEvent): Promise<void> {
    e?.preventDefault();
    touched = true;
    if (badName || badToken(key)) return;
    const done = { name: name.trim(), key };
    if (await act(() => api.keys.add(done.name, done.key))) {
      adding = false;
      made = done;
    }
  }

  async function remove(): Promise<void> {
    const gone = removing;
    removing = null;
    if (gone && (await act(() => api.keys.remove(gone.id))) && made?.name === gone.name) made = null;
  }

  function setRequire(on: boolean): void {
    if (on) requiring = true;
    else void act(() => api.keys.require(false));
  }
</script>

<section class="card panel" aria-labelledby="api-keys">
  <div class="spread">
    <div>
      <h2 class="big" id="api-keys">Who can use the model server</h2>
      <span class="lbl">
        Programs: your apps, agents and scripts send an API key as
        <span class="mono">Authorization: Bearer &lt;key&gt;</span> to the server's
        <span class="mono">/v1</span> API. Its name shows what each one used and cost.
      </span>
    </div>
    <span class={['badge', keys.require && 'ok']}>{keys.require ? '✓ key required' : 'keys optional'}</span>
  </div>

  {#if !keys.supported}
    <Alert
      level="neutral"
      title="This server does not check API keys yet"
      text={keys.unsupported_reason ?? 'Update the engine to use them.'}
    />
  {:else if !keys.can_change}
    <Alert
      level="neutral"
      title="Keys cannot be changed here"
      text={keys.cannot_change_reason ?? 'The environment decides them.'}
    />
  {/if}
  {#if error && !adding}<Alert level="error" title="Not changed" text={error} />{/if}

  {#if made}
    <div class="made" in:rise>
      <div class="spread">
        <b><span aria-hidden="true">✓</span> Key for {made.name}</b>
        <button type="button" class="btn quiet small" onclick={() => (made = null)}>Done</button>
      </div>
      <p class="lbl">Copy it now: only a hash of it is kept, so it cannot be shown again.</p>
      <div class="secret">
        <code class="mono">{made.key}</code>
        <CopyButton text={made.key} what="key" />
      </div>
      <p class="lbl">To try it:</p>
      <div class="secret">
        <code class="mono">{example}</code>
        <CopyButton text={example} what="command" />
      </div>
    </div>
  {/if}

  {#if keys.keys.length === 0}
    <p class="sub">
      No keys yet. Without them every client can use the server, and Power and cost lists clients by address.
    </p>
  {:else}
    <div class="scroll-x">
      <table class="t">
        <thead>
          <tr>
            <th>Name</th>
            <th>Key</th>
            <th class="r">Requests today</th>
            <th class="r">Cost today</th>
            <th>Last used</th>
            <th>On</th>
            <th><span class="vh">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          {#each keys.keys as k (k.id)}
            <tr animate:flip={moving()} class={{ off: !k.enabled }}>
              <td><b>{k.name}</b></td>
              <td class="mono hint">{k.hint}</td>
              <td class="r">{f.int(k.requests_today)}</td>
              <td class="r">
                {k.cost_today === null ? f.DASH : f.estimate(f.money(k.cost_today, currency))}
              </td>
              <td>{k.last_used_at_ms === null ? 'never' : f.when(k.last_used_at_ms, app.now())}</td>
              <td>
                <input
                  type="checkbox"
                  role="switch"
                  class="switch"
                  aria-label="{k.name} may use the server"
                  checked={k.enabled}
                  disabled={locked || busy}
                  onclick={(e) => {
                    // It moves when the change is made, not when it is asked for.
                    e.preventDefault();
                    void act(() => api.keys.update(k.id, { enabled: !k.enabled }));
                  }}
                />
              </td>
              <td class="r">
                <button
                  type="button"
                  class="btn quiet small danger"
                  disabled={locked || busy}
                  aria-label="Delete key {k.name}"
                  onclick={() => (removing = k)}
                >
                  Delete
                </button>
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}

  <div class="spread foot">
    <label class="check">
      <input
        type="checkbox"
        role="switch"
        class="switch"
        checked={keys.require}
        disabled={locked || busy || (!keys.require && !keys.keys.some((k) => k.enabled))}
        onclick={(e) => {
          e.preventDefault();
          setRequire(!keys.require);
        }}
      />
      <span>
        Ask every client for a key
        {#if !keys.require && !keys.keys.some((k) => k.enabled)}
          <span class="lbl">: add one first</span>
        {/if}
      </span>
    </label>
    <button type="button" class="btn primary" disabled={locked} onclick={open}>
      <Icon name="plus" />Add a key
    </button>
  </div>
</section>

{#if adding}
  <Dialog title="Add an API key" width={560} onclose={() => (adding = false)}>
    <form id="add-key" class="stack" onsubmit={add}>
      {#if error}<Alert level="error" title="Not added" text={error} />{/if}
      <label class="field">
        Name
        <input
          class="inp"
          bind:value={name}
          placeholder="agent-runner"
          autocomplete="off"
          aria-invalid={touched && badName !== null}
        />
        {#if touched && badName}<span class="t-error">× {badName}</span>{/if}
      </label>
      <SecretField
        label="Key"
        bind:value={key}
        bind:touched
        prefix="xen-"
        hint="Put in your own, or generate one."
      />
    </form>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (adding = false)}>Cancel</button>
      <button type="submit" form="add-key" class="btn primary" disabled={busy}>Add key</button>
    {/snippet}
  </Dialog>
{/if}

{#if removing}
  <Dialog title="Delete the key of {removing.name}?" onclose={() => (removing = null)}>
    <p>
      {keys.require
        ? 'Clients that send it get 401 at once.'
        : 'Clients that send it are no longer known by name.'}
      Its past requests keep the name in Power and cost. To stop it for a while, turn it off instead.
    </p>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (removing = null)}>Keep it</button>
      <button type="button" class="btn danger" onclick={remove}>Delete key</button>
    {/snippet}
  </Dialog>
{/if}

{#if requiring}
  <Dialog title="Ask every client for a key?" onclose={() => (requiring = false)}>
    <p>
      From now on, requests without a key that is on get 401. Chat, benchmarks and Lab go on working: the
      console sends its own admin token. Running replies finish.
    </p>
    {#if keys.admin.restart_needed}
      <Alert
        level="warning"
        title="The running server still has the earlier admin token"
        text="Until it restarts, Chat, benchmarks and Lab get 401 too. Restart it in Serve after this."
      />
    {/if}
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (requiring = false)}>Cancel</button>
      <button
        type="button"
        class="btn primary"
        onclick={() => {
          requiring = false;
          void act(() => api.keys.require(true));
        }}
      >
        Ask for a key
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
  .foot {
    align-items: center;
  }
  .hint {
    font-size: 12.5px;
    white-space: nowrap;
  }
  .off td {
    color: var(--muted);
  }
  .made {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 12px 14px;
    border-radius: 9px;
    background: var(--fill-inset);
    border: 1px solid var(--line-rule);
  }
  .secret {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  code {
    flex: 1 1 260px;
    min-width: 0;
    overflow-wrap: anywhere;
    font-size: 12.5px;
    background: var(--night);
    color: var(--on-dark);
    border-radius: 8px;
    padding: 10px 12px;
  }
</style>
