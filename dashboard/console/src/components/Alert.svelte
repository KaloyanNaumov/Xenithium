<script lang="ts">
  /** Icon, what happened, what to do, and the action. */
  import type { Snippet } from 'svelte';
  import { expand } from '../lib/motion.ts';

  interface Props {
    level: 'ok' | 'warning' | 'error' | 'neutral';
    title: string;
    text?: string | null;
    details?: string | null;
    actions?: Snippet;
    /** Serving stopped: announced at once */
    assertive?: boolean;
    ondismiss?: (() => void) | null;
  }
  let {
    level,
    title,
    text = null,
    details = null,
    actions,
    assertive = false,
    ondismiss = null,
  }: Props = $props();
  const icon = $derived({ ok: '✓', warning: '!', error: '×', neutral: '·' }[level]);
</script>

<div class={['alert', level]} role={assertive ? 'alert' : 'status'} transition:expand>
  <span class="icon" aria-hidden="true">{icon}</span>
  <div class="words">
    <b>{title}</b>
    {#if text}<span>{text}</span>{/if}
    {#if details}
      <details>
        <summary>Details</summary>
        <code class="mono">{details}</code>
      </details>
    {/if}
  </div>
  {#if actions || ondismiss}
    <div class="row">
      {@render actions?.()}
      {#if ondismiss}
        <button type="button" class="btn quiet small" onclick={ondismiss}>Dismiss</button>
      {/if}
    </div>
  {/if}
</div>

<style>
  .alert {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: flex-start;
    padding: 11px 14px;
    border-radius: 9px;
    font-size: 13.5px;
    background: var(--line-soft);
    color: var(--ink-2);
  }
  .ok {
    background: var(--ok-bg);
    color: var(--ok);
  }
  .warning {
    background: var(--warning-bg);
    color: var(--warning);
  }
  .error {
    background: var(--error-bg);
    color: var(--error);
  }
  .icon {
    font-weight: 700;
  }
  .words {
    flex: 1 1 min(280px, calc(100% - 30px));
    min-width: 0;
  }
  b {
    display: block;
  }
  summary {
    cursor: pointer;
    margin-top: 4px;
  }
  code {
    display: block;
    margin-top: 4px;
    font-size: 12px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  @media (max-width: 560px) {
    .alert {
      flex-wrap: wrap;
    }
    .words {
      flex-basis: calc(100% - 30px);
    }
  }
</style>
