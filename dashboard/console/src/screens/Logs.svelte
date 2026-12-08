<script lang="ts">
  /** The server's and the console's log. It keeps every alert after it clears. */
  import Alert from '../components/Alert.svelte';
  import CopyButton from '../components/CopyButton.svelte';
  import PageHead from '../components/PageHead.svelte';
  import type { LogLine } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { getApp } from '../lib/state/app.svelte.ts';

  const app = getApp();
  let query = $state('');
  let level = $state<'all' | 'problems' | 'error'>('all');
  let source = $state<'all' | LogLine['source']>('all');
  let follow = $state(true);
  let box = $state.raw<HTMLElement | null>(null);

  const lines = $derived.by(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    return app.log.filter(
      (l) =>
        (level === 'all' || l.level === 'error' || (level === 'problems' && l.level === 'warn')) &&
        (source === 'all' || l.source === source) &&
        words.every((w) => l.text.toLowerCase().includes(w)),
    );
  });
  const text = $derived(
    lines.map((l) => `${f.dayClock(l.at_ms)} ${l.level.toUpperCase()} ${l.source} ${l.text}`).join('\n'),
  );
  const ICON = { info: '·', ok: '✓', warn: '!', error: '×' } as const;
  const CLASS = { info: 't-muted', ok: 't-ok', warn: 't-warning', error: 't-error' } as const;
  const multiDay = $derived(
    lines.length > 1 && f.day(lines[0]?.at_ms ?? 0) !== f.day(lines.at(-1)?.at_ms ?? 0),
  );

  // Keeps the newest line in view while following.
  $effect(() => {
    void lines.length;
    if (follow && box) box.scrollTop = box.scrollHeight;
  });

  function onscroll(): void {
    if (!box) return;
    follow = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
  }
</script>

<PageHead
  title="Logs"
  sub="{app.modelId ?? 'The server'} and the console, newest last. The log keeps every alert after it clears."
>
  {#snippet actions()}<CopyButton {text} what="the lines shown" />{/snippet}
</PageHead>

{#if app.server?.error}
  <Alert
    level="error"
    title="The server stopped at {f.clock(app.server.error.at_ms)}"
    text={app.server.error.message}
    details={app.server.error.log_line}
  />
{/if}

<section class="card" aria-label="Log">
  <div class="row tools">
    <label class="grow">
      <span class="vh">Find in the log</span>
      <input class="inp" placeholder="Find in the log" bind:value={query} />
    </label>
    <label class="lbl row">
      Level
      <select class="inp" bind:value={level}>
        <option value="all">everything</option>
        <option value="problems">warnings and errors</option>
        <option value="error">errors</option>
      </select>
    </label>
    <label class="lbl row">
      From
      <select class="inp" bind:value={source}>
        <option value="all">everywhere</option>
        <option value="server">server</option>
        <option value="requests">requests</option>
        <option value="console">console</option>
        <option value="bench">benchmarks</option>
      </select>
    </label>
    <label class="check">
      <input
        type="checkbox"
        bind:checked={follow}
        onchange={() => {
          if (follow && box) box.scrollTop = box.scrollHeight;
        }}
      />
      Follow
    </label>
  </div>
  <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
  <div class="lines" bind:this={box} {onscroll} role="log" aria-label="Log lines" tabindex="0">
    {#each lines as l (l.id)}
      <div class="line">
        <span class="num t-muted time" title={f.dayClock(l.at_ms)}>
          {multiDay ? `${f.day(l.at_ms)} ` : ''}{f.clockSeconds(l.at_ms)}
        </span>
        <span class={['icon', CLASS[l.level]]} title={l.level}>
          <span aria-hidden="true">{ICON[l.level]}</span><span class="vh">{l.level}</span>
        </span>
        <span class="t-muted src">{l.source}</span>
        <span class="text">{l.text}</span>
      </div>
    {:else}
      <p class="sub">
        {app.log.length === 0
          ? 'Nothing logged yet. Launch a model on Serve to start.'
          : 'No line matches. Clear the filters to see everything.'}
      </p>
    {/each}
  </div>
</section>

<style>
  section {
    display: flex;
    flex-direction: column;
  }
  .tools {
    padding: 10px 14px;
    border-bottom: 1px solid var(--line-soft);
  }
  .grow {
    flex: 1 1 220px;
  }
  .grow .inp {
    width: 100%;
  }
  .lines {
    height: max(360px, calc(100vh - 300px));
    overflow: auto;
    padding: 10px 14px;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 1.6;
  }
  .line {
    display: grid;
    grid-template-columns: max-content 14px 72px minmax(0, 1fr);
    gap: 10px;
  }
  .icon {
    font-weight: 600;
    text-align: center;
  }
  .text {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  @media (max-width: 560px) {
    .line {
      grid-template-columns: max-content 14px minmax(0, 1fr);
    }
    .src {
      display: none;
    }
  }
</style>
