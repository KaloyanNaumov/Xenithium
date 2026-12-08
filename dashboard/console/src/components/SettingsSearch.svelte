<script lang="ts">
  /** Settings search, from every screen: by name, key or what a setting does. */
  import * as api from '../lib/api/console.ts';
  import type { SettingDef } from '../lib/api/types.ts';
  import { display, valueOf } from '../lib/logic/settings.ts';
  import { modal } from '../lib/motion.ts';
  import { getApp } from '../lib/state/app.svelte.ts';

  const app = getApp();
  const id = $props.id();
  let query = $state('');
  let at = $state(0);
  let settings = $state.raw<SettingDef[]>([]);

  const draftHere = $derived(app.draft.modelId === app.modelId && app.draft.catalogue !== null);
  const all = $derived(draftHere ? (app.draft.catalogue?.settings ?? []) : settings);
  const hits = $derived.by(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    const rank = (s: SettingDef) => {
      const name = s.name.toLowerCase();
      const text = `${name} ${s.key.toLowerCase()} ${s.help.toLowerCase()} ${s.gives.toLowerCase()} ${s.group.toLowerCase()}`;
      if (!words.every((w) => text.includes(w))) return 0;
      return words.every((w) => name.includes(w))
        ? 3
        : words.every((w) => s.key.toLowerCase().includes(w))
          ? 2
          : 1;
    };
    return all
      .filter((s) => s.relevant)
      .map((s) => ({ s, r: words.length === 0 ? 1 : rank(s) }))
      .filter((x) => x.r > 0)
      .sort((a, b) => b.r - a.r)
      .map((x) => x.s)
      .slice(0, 12);
  });
  const current = $derived(Math.min(at, Math.max(0, hits.length - 1)));

  function open(node: HTMLDialogElement): () => void {
    const before = document.activeElement;
    node.showModal();
    if (!draftHere && app.modelId)
      void api.catalogue(app.modelId).then(
        (c) => (settings = c.settings),
        () => undefined,
      );
    return () => {
      node.close();
      if (before instanceof HTMLElement) before.focus();
    };
  }

  function close(): void {
    app.searchOpen = false;
  }

  function choose(s: SettingDef | undefined): void {
    if (!s) return;
    close();
    app.router.go('configure', app.modelId, { setting: s.key });
  }

  function key(e: KeyboardEvent): void {
    if (e.key === 'ArrowDown') at = Math.min(hits.length - 1, current + 1);
    else if (e.key === 'ArrowUp') at = Math.max(0, current - 1);
    else if (e.key === 'Enter') choose(hits[current]);
    else return;
    e.preventDefault();
  }
</script>

<dialog
  {@attach open}
  transition:modal={{ side: null }}
  aria-label="Search settings"
  oncancel={(e) => {
    e.preventDefault();
    close();
  }}
  onpointerdown={(e) => {
    if (e.target === e.currentTarget) close();
  }}
>
  <div class="box">
    <input
      class="inp"
      placeholder="Name, key or what it does"
      aria-label="Search settings"
      role="combobox"
      aria-expanded="true"
      aria-controls="{id}-list"
      aria-activedescendant={hits.length > 0 ? `${id}-${current}` : undefined}
      bind:value={query}
      oninput={() => (at = 0)}
      onkeydown={key}
    />
    <div id="{id}-list" role="listbox" aria-label="Settings" class="list">
      {#each hits as s, i (s.key)}
        <!-- svelte-ignore a11y_click_events_have_key_events -->
        <div
          id="{id}-{i}"
          role="option"
          tabindex="-1"
          aria-selected={i === current}
          class={['hit', i === current && 'on']}
          onpointerenter={() => (at = i)}
          onclick={() => choose(s)}
        >
          <span>{s.name}<span class="mono lbl">{s.key}</span></span>
          {#if draftHere}<span class="mono num value">{display(s, valueOf(s, app.draft.values))}</span>{/if}
        </div>
      {:else}
        <p class="lbl none">No setting matches "{query}". Try a part of its name or key.</p>
      {/each}
    </div>
  </div>
</dialog>

<style>
  dialog {
    width: calc(100vw - 32px);
    max-width: 560px;
    margin-top: 12vh;
    padding: 0;
    border: 1px solid var(--line-rule);
    border-radius: 12px;
    color: var(--ink);
    box-shadow: 0 16px 48px rgb(18 24 38 / 0.24);
  }
  dialog::backdrop {
    background: rgb(14 20 32 / calc(0.45 * var(--shade, 1)));
  }
  .box {
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .list {
    max-height: 50vh;
    overflow: auto;
  }
  .hit {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 8px 10px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13.5px;
  }
  .hit.on {
    background: var(--data-decode-model-soft);
  }
  .hit .lbl {
    display: block;
    font-size: 11.5px;
  }
  /* Muted text does not reach 4.5:1 on the selected ground. */
  .hit.on .lbl {
    color: var(--ink-2);
  }
  .value {
    font-size: 12.5px;
    color: var(--ink-2);
  }
  .none {
    padding: 8px 10px;
  }
</style>
