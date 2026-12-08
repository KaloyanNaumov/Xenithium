<script lang="ts">
  /** Models grouped by architecture. The ones the engine cannot serve are greyed, with the reason. */
  import type { Model } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { rise } from '../lib/motion.ts';
  import Icon from './Icon.svelte';

  interface Props {
    models: Model[];
    value: string | null;
    onpick: (id: string) => void;
  }
  let { models, value, onpick }: Props = $props();
  let open = $state(false);
  let root: HTMLElement;

  const groups = $derived([...new Set(models.map((m) => m.arch))]);

  function leave(e: FocusEvent): void {
    if (!(e.relatedTarget instanceof Node) || !root.contains(e.relatedTarget)) open = false;
  }
</script>

<div
  class="picker"
  bind:this={root}
  onfocusout={leave}
  onkeydown={(e) => {
    if (e.key === 'Escape' && open) {
      e.stopPropagation();
      open = false;
    }
  }}
  role="presentation"
>
  <button type="button" class="btn mono" aria-expanded={open} onclick={() => (open = !open)}>
    <span class="lbl">Model<span class="vh">:</span></span>{value ?? 'Choose a model'}
    <span class={['chev', open && 'open']}><Icon name="chevron" /></span>
  </button>
  {#if open}
    <div class="menu card" transition:rise={{ y: -6 }}>
      {#each groups as arch (arch)}
        <p class="list-head mono">{arch}</p>
        {#each models.filter((m) => m.arch === arch) as m (m.id)}
          <button
            type="button"
            class="list-row"
            aria-current={m.id === value}
            disabled={!m.servable}
            onclick={() => {
              open = false;
              if (m.id !== value) onpick(m.id);
            }}
          >
            <span>
              <span class="mono name">{m.id}</span>
              {#if !m.servable && m.reason}<span class="lbl why">{m.reason}</span>{/if}
            </span>
            <span class="lbl num">{f.fixed(m.size_gb, 1)} GB · {f.plural(m.cards, 'card')}</span>
          </button>
        {/each}
      {/each}
    </div>
  {/if}
</div>

<style>
  .picker {
    position: relative;
  }
  .btn {
    font-size: 13px;
  }
  .btn .lbl {
    font-family: var(--ui);
    font-weight: 500;
  }
  .chev {
    display: inline-flex;
    transform: rotate(90deg);
    transition: transform var(--base) var(--ease);
  }
  .chev.open {
    transform: rotate(-90deg);
  }
  .menu {
    position: absolute;
    top: calc(100% + 6px);
    left: 0;
    z-index: 20;
    width: max-content;
    max-width: calc(100vw - 48px);
    min-width: 320px;
    padding: 4px 0 8px;
    box-shadow: 0 10px 30px rgb(18 24 38 / 0.16);
  }
  .list-row {
    gap: 24px;
  }
  .list-row:disabled {
    color: var(--muted);
    cursor: not-allowed;
  }
  .name {
    font-size: 13px;
  }
  .why {
    display: block;
  }
</style>
