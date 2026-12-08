<script lang="ts">
  /** Every key in one place: who may open the console, who may use the server, and the server's admin token. */
  import { onMount } from 'svelte';
  import AccessCard from '../components/AccessCard.svelte';
  import AdminToken from '../components/AdminToken.svelte';
  import Alert from '../components/Alert.svelte';
  import ApiKeys from '../components/ApiKeys.svelte';
  import PageHead from '../components/PageHead.svelte';
  import * as api from '../lib/api/console.ts';
  import { errorText } from '../lib/api/http.ts';
  import type { ServerKeys } from '../lib/api/types.ts';

  let keys = $state.raw<ServerKeys | null>(null);
  let error = $state<string | null>(null);

  async function load(): Promise<void> {
    try {
      keys = await api.keys.get();
      error = null;
    } catch (e) {
      error = errorText(e);
    }
  }
  onMount(() => void load());
</script>

<PageHead title="Keys" sub="Who may open this console, and who may use the server." />

{#if error}
  <Alert level="error" title="Keys did not load" text={error}>
    {#snippet actions()}<button type="button" class="btn" onclick={load}>Try again</button>{/snippet}
  </Alert>
{/if}
{#if keys}
  <ApiKeys {keys} onchange={(k) => (keys = k)} />
{/if}
<AccessCard />
{#if keys}
  <AdminToken {keys} onchange={(k) => (keys = k)} />
{/if}
