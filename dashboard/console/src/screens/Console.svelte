<script lang="ts">
  /** The console's own settings: where everything is kept. Keys have their own screen. */
  import { onMount } from 'svelte';
  import Alert from '../components/Alert.svelte';
  import Icon from '../components/Icon.svelte';
  import PageHead from '../components/PageHead.svelte';
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { StorageItem } from '../lib/api/types.ts';
  import { KEYS } from '../lib/features.ts';
  import * as f from '../lib/format/format.ts';
  import { browserUse, bytesText } from '../lib/logic/access.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';

  const app = getApp();
  let items = $state.raw<StorageItem[] | null>(null);
  let error = $state<string | null>(null);

  async function load(): Promise<void> {
    try {
      items = await api.storage();
      error = null;
    } catch (e) {
      error = errorText(e);
    }
  }
  onMount(() => void load());

  function sizeOf(x: StorageItem): string {
    if (x.written_by === 'operator') return x.exists ? 'set' : 'not set';
    if (!x.exists) return 'none yet';
    return x.bytes === null ? f.DASH : bytesText(x.bytes);
  }

  const WRITER = { console: 'console', engine: 'engine', operator: 'you' } as const;

  // Read once per visit: the numbers are a snapshot.
  const browser = browserUse(localStorage);
  const BROWSER: Record<string, string> = {
    'xenithium.chat/1': 'Conversations and their settings',
    'xenithium.chat.overlay': 'Whether "Show how it was generated" is on',
  };
</script>

<PageHead title="Console settings" sub="Where this console keeps what.">
  {#snippet actions()}
    {#if KEYS}<a class="btn" href={href('keys')}><Icon name="key" />Keys and sign-in</a>{/if}
  {/snippet}
</PageHead>

{#if error}
  <Alert level="error" title="Console settings did not load" text={error}>
    {#snippet actions()}<button type="button" class="btn" onclick={load}>Try again</button>{/snippet}
  </Alert>
{/if}

{#if items}
  <section class="card panel" aria-labelledby="storage">
    <div>
      <h2 class="big" id="storage">Where things are kept</h2>
      <span class="lbl">
        On the machine that runs the console. Paths are relative to the launcher's folder.
      </span>
    </div>
    <div class="scroll-x">
      <table class="t">
        <thead>
          <tr><th>What</th><th>Where</th><th>Written by</th><th class="r">Size</th></tr>
        </thead>
        <tbody>
          {#each items as x (x.id)}
            <tr>
              <td>{x.what}</td>
              <td class="mono path">{x.path}</td>
              <td class="t-muted">{WRITER[x.written_by]}</td>
              <td class="r">{sizeOf(x)}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
    <div>
      <h3>In this browser</h3>
      <span class="lbl">Never sent to the machine. Another browser does not see it.</span>
    </div>
    <div class="scroll-x">
      <table class="t">
        <thead>
          <tr><th>What</th><th>Where</th><th class="r">Size</th></tr>
        </thead>
        <tbody>
          {#each browser as b (b.key)}
            <tr>
              <td>{BROWSER[b.key] ?? b.key}</td>
              <td class="mono path">localStorage, {b.key}</td>
              <td class="r">{bytesText(b.bytes)}</td>
            </tr>
          {/each}
          <tr>
            <td>Edits in Configure that are not saved</td>
            <td class="path">this page's memory, gone when it closes</td>
            <td class="r">{app.draft.dirty ? f.plural(app.draft.count, 'change') : 'none'}</td>
          </tr>
          <tr>
            <td>Live numbers, last 15 minutes</td>
            <td class="path">this page's memory, gone when it closes</td>
            <td class="r">{f.plural(app.history.length, 'point')}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
{/if}

<style>
  .panel {
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  h3 {
    margin: 0;
    font-size: 15px;
  }
  .path {
    font-size: 12.5px;
    overflow-wrap: anywhere;
  }
</style>
