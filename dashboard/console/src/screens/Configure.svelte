<script lang="ts">
  /** What can change, what a change costs, and what the machine will look like. */
  import { tick, untrack } from 'svelte';
  import Alert from '../components/Alert.svelte';
  import ConfigureTabs from '../components/ConfigureTabs.svelte';
  import Dialog from '../components/Dialog.svelte';
  import HoldHeight from '../components/HoldHeight.svelte';
  import Icon from '../components/Icon.svelte';
  import MemoryPlanCard from '../components/MemoryPlanCard.svelte';
  import ModelBar from '../components/ModelBar.svelte';
  import NameDialog from '../components/NameDialog.svelte';
  import PageHead from '../components/PageHead.svelte';
  import PlanGlance from '../components/PlanGlance.svelte';
  import SettingCard from '../components/SettingCard.svelte';
  import SettingGroupCard from '../components/SettingGroupCard.svelte';
  import type { SettingDef } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import {
    changedCount,
    changeText,
    display,
    equal,
    find,
    HOT_EXPERTS_KEY,
    KV_LEND_KEY,
    normalise,
    priceRows,
    settingGroups,
    unreadGroupsText,
    valueOf,
    valueTable,
    type SettingGroup,
    type SettingRow,
  } from '../lib/logic/settings.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { ConfigureState } from './configure.svelte.ts';

  /** The category grid's width from which two cards sit side by side: a window about 1,100 px wide, beside the menu. */
  const TWO_COLUMNS_MIN_PX = 840;
  /** A selected setting's card whose top is below this share of the window is scrolled up to be read. */
  const READABLE_TOP_SHARE = 0.6;
  /** Room kept between what is scrolled into view and the bar at the bottom: its 12 px offset plus a margin. */
  const DOCK_CLEARANCE_PX = 24;

  const app = getApp();
  const s = new ConfigureState(app);
  const draft = app.draft;

  let switchTo = $state<string | null>(null);
  let naming = $state(false);
  let problemsOpen = $state(false);
  let grid = $state.raw<HTMLElement | null>(null);
  let gridWidth = $state(0);
  let editor = $state.raw<HTMLElement | null>(null);
  let planCard = $state.raw<HTMLElement | null>(null);
  let dockHeight = $state(0);
  /** The ?setting= value already revealed: a later reload of the catalogue keeps what the user chose since. */
  let revealedFor = '';

  const wanted = $derived(app.router.route.arg ?? draft.modelId ?? app.modelId);
  const asked = $derived(app.router.route.query.get('setting'));

  // Opening a model by its link asks first when edits would be lost.
  $effect(() => {
    if (!wanted || wanted === draft.modelId) return;
    if (draft.dirty) switchTo = wanted;
    else void draft.open(wanted);
  });
  $effect(() => {
    const key = asked;
    if (!key || !draft.catalogue || key === revealedFor) return;
    revealedFor = key;
    untrack(() => goTo(key));
  });
  $effect(() => {
    if (app.live) void s.loadRunning();
  });
  // Every edit and every selection re-runs the plan.
  $effect(() => {
    void draft.values;
    void draft.saved;
    void s.selected;
    if (draft.saved) s.schedule();
  });
  // Saved elsewhere: in another tab, the terminal, or an editor.
  $effect(() => {
    const v = app.settingsVersion;
    const saved = draft.saved;
    if (v && saved && v.model_id === draft.modelId && v.version !== saved.version && !s.busy) {
      if (draft.dirty) s.stale = true;
      else void draft.reload();
    }
  });
  $effect(() => () => s.dispose());
  // What the keyboard reaches and what a link scrolls to stays clear of the bar at the bottom, however tall it wraps.
  $effect(() => {
    const root = document.documentElement;
    root.style.scrollPaddingBottom = `${dockHeight + DOCK_CLEARANCE_PX}px`;
    return () => {
      root.style.scrollPaddingBottom = '';
    };
  });

  /* ---------- the category cards ---------- */

  const groups = $derived(draft.catalogue ? settingGroups(draft.catalogue, s.query) : []);
  // Categories this model reads nothing of fold into one line until asked for.
  const unreadOnly = $derived(groups.filter((g) => g.read.length === 0));
  const cards = $derived(groups.filter((g) => g.read.length > 0 || s.unreadGroupsShown));
  const columns = $derived(gridWidth >= TWO_COLUMNS_MIN_PX ? 2 : 1);
  // The selected setting's card goes right under the grid row that holds its category, across every column. It is
  // not shown while its row is not (a search hides it, or its card folds the settings this model does not read).
  const editorAfter = $derived.by(() => {
    const at = cards.findIndex((g) => g.name === def?.group);
    const g = cards[at];
    if (!g || !def || !isExpanded(g) || !rowsOf(g).some((r) => r.def.key === def.key)) return -1;
    return Math.min(cards.length - 1, (Math.floor(at / columns) + 1) * columns - 1);
  });

  function settingsOf(group: string): SettingDef[] {
    return draft.catalogue?.settings.filter((d) => d.group === group) ?? [];
  }

  function rowOf(d: SettingDef): SettingRow {
    const v = draft.get(d.key);
    return {
      def: d,
      shown: display(d, v),
      changed: draft.saved !== null && !equal(d, v, valueOf(d, draft.saved.values)),
      problem: d.relevant ? (s.problemOf(d.key)?.level ?? null) : null,
    };
  }

  function isOpen(g: SettingGroup): boolean {
    return g.read.length === 0 || s.openGroups.has(g.name);
  }

  /** A search shows every card it matches unfolded: the user is looking for a row. */
  function isExpanded(g: SettingGroup): boolean {
    return s.query.trim() !== '' || s.expandedGroups.has(g.name);
  }

  function toggleExpanded(group: string): void {
    if (s.expandedGroups.has(group)) s.expandedGroups.delete(group);
    else s.expandedGroups.add(group);
  }

  const allExpanded = $derived(cards.length > 0 && cards.every((g) => s.expandedGroups.has(g.name)));

  function expandAll(on: boolean): void {
    if (on) for (const g of cards) s.expandedGroups.add(g.name);
    else s.expandedGroups.clear();
  }

  function rowsOf(g: SettingGroup): SettingRow[] {
    return [...g.read, ...(isOpen(g) ? g.unread : [])].map(rowOf);
  }

  function changedIn(group: string): number {
    return draft.saved ? changedCount(settingsOf(group), draft.values, draft.saved.values) : 0;
  }

  function problemsIn(group: string): number {
    const keys = new Set(settingsOf(group).map((d) => d.key));
    return s.problems.filter((p) => p.setting !== null && keys.has(p.setting)).length;
  }

  function toggleUnread(group: string): void {
    if (s.openGroups.has(group)) s.openGroups.delete(group);
    else s.openGroups.add(group);
  }

  /* ---------- the selected setting ---------- */

  const def = $derived(s.def);
  const value = $derived(def ? draft.get(def.key) : '');
  const savedValue = $derived(def && draft.saved ? valueOf(def, draft.saved.values) : '');
  const rows = $derived(def ? priceRows(def, value, s.plan, s.savedPlan) : null);
  const table = $derived(
    def && s.variants?.key === def.key ? valueTable(def, s.variants.rows, value, savedValue) : [],
  );

  const willRestart = $derived(app.live && app.server?.model_id === draft.modelId);
  // What the experts panel offers: the hot-expert count to set, and whether KV lending lends cold experts VRAM.
  const canSetHot = $derived(!!(draft.catalogue && find(draft.catalogue, HOT_EXPERTS_KEY)?.relevant));
  const lending = $derived.by(() => {
    const d = draft.catalogue ? find(draft.catalogue, KV_LEND_KEY) : undefined;
    return !!d?.relevant && normalise(d, draft.get(d.key)) === 'on';
  });
  const startWord = $derived(willRestart ? 'restart' : 'launch');
  const starting = $derived(
    ['loading', 'warming', 'restarting', 'draining', 'stopping'].includes(app.server?.state ?? ''),
  );
  const blockedWhy = $derived(
    s.unservable
      ? `The engine cannot serve ${draft.modelId}: ${s.unservable}.`
      : (s.errors[0]?.text ?? (starting ? 'The server is already starting.' : null)),
  );

  function setValue(v: string): void {
    if (def) draft.set(def.key, v);
  }

  /** Brings the selected setting's card into view when its top is out of sight or low in the window. */
  async function showEditor(): Promise<void> {
    await tick();
    if (!editor) return;
    const top = editor.getBoundingClientRect().top;
    if (top >= 0 && top <= window.innerHeight * READABLE_TOP_SHARE) return;
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    editor.scrollIntoView({ block: 'start', behavior: still ? 'auto' : 'smooth' });
  }

  function choose(key: string): void {
    s.selected = key;
    void showEditor();
  }

  /** From the bar at the bottom: the whole memory plan, with the experts and the command. */
  function showPlan(): void {
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    planCard?.scrollIntoView({ block: 'start', behavior: still ? 'auto' : 'smooth' });
  }

  /** From a link, a problem or the Problems dialog: the setting is made visible, selected and brought into view. */
  function goTo(key: string): void {
    s.reveal(key);
    void showEditor();
  }

  function pickModel(id: string): void {
    if (draft.dirty) switchTo = id;
    else app.router.go('configure', id);
  }

  async function leave(how: 'save' | 'discard'): Promise<void> {
    const to = switchTo;
    if (!to) return;
    if (how === 'save' && !(await s.save())) return;
    draft.discard();
    switchTo = null;
    s.plan = null;
    s.savedPlan = null;
    app.router.go('configure', to);
    void draft.open(to);
  }

  function stay(): void {
    switchTo = null;
    if (draft.modelId) app.router.go('configure', draft.modelId);
  }

  /** Up and down move through the rows of every shown card, in reading order. */
  function arrows(e: KeyboardEvent): void {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const from = e.target;
    if (!(from instanceof HTMLElement) || !from.dataset.key || !grid) return;
    e.preventDefault();
    const all = [...grid.querySelectorAll<HTMLElement>('button[data-key]')];
    const i = all.indexOf(from);
    const next = all[Math.max(0, Math.min(all.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)))];
    if (!next?.dataset.key) return;
    s.selected = next.dataset.key;
    next.focus();
  }

  function shortcut(e: KeyboardEvent): void {
    if (e.metaKey || e.ctrlKey || e.altKey || document.querySelector('dialog[open]')) return;
    const t = e.target;
    if (t instanceof HTMLElement && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return;
    if (e.key === 's' && draft.dirty && !s.busy) void s.save();
    else if (e.key === 'L' && !blockedWhy && !s.busy) void s.saveAndStart();
    else if (e.key === 'i') problemsOpen = true;
    else return;
    e.preventDefault();
  }
</script>

<svelte:window onkeydown={shortcut} />

<PageHead
  title="Configure"
  sub={draft.saved
    ? `Saved in ${draft.saved.file}`
    : draft.modelId && !draft.error
      ? `Loading the settings of ${draft.modelId}…`
      : null}
>
  {#snippet actions()}<ConfigureTabs on="configure" modelId={draft.modelId} />{/snippet}
</PageHead>

<ModelBar models={app.models} value={draft.modelId} onpick={pickModel} />

{#if draft.error}
  <Alert level="error" title="Settings did not load" text={draft.error}>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => draft.reload()}>Try again</button>
    {/snippet}
  </Alert>
{/if}
{#if s.stale}
  <Alert
    level="warning"
    title="{draft.saved?.file ?? 'The settings file'} changed since you opened it"
    text="Reload takes the file as it is now and puts your edits back on top."
  >
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => s.reloadKeepingEdits()}>Reload</button>
    {/snippet}
  </Alert>
{/if}
{#if s.notice}
  <Alert
    level={s.notice.level}
    title={s.notice.title}
    text={s.notice.text}
    ondismiss={() => (s.notice = null)}
  >
    {#snippet actions()}
      {#if s.notice?.level === 'ok' && app.server?.restart_pending && willRestart && !draft.dirty}
        <button type="button" class="btn" disabled={s.busy || !!blockedWhy} onclick={() => s.saveAndStart()}>
          Restart now
        </button>
      {/if}
    {/snippet}
  </Alert>
{/if}

{#snippet editorCard()}
  {#if def && rows}
    <div class="editor" bind:this={editor}>
      {#key def.key}
        <SettingCard
          {def}
          {value}
          {savedValue}
          runningValue={s.runningValue(def)}
          problem={s.problemOf(def.key)}
          {rows}
          {table}
          onchange={setValue}
          onfix={(key, v) => draft.set(key, v)}
        />
      {/key}
    </div>
  {/if}
{/snippet}

<HoldHeight holding={!draft.catalogue && !draft.error}>
  <div class="plan-anchor" bind:this={planCard}>
    <MemoryPlanCard
      plan={s.plan}
      planning={s.planning}
      planError={s.planError}
      unservable={s.unservable}
      problems={s.problems.filter((p) => p.source === 'plan' && (editorAfter < 0 || p.setting !== def?.key))}
      waiting={s.invalid.length > 0}
      cardName={app.machine?.cards[0]?.short ?? 'card'}
      startLabel={willRestart ? 'Save and restart' : 'Save and launch'}
      {lending}
      {canSetHot}
      onfix={(key, v) => draft.set(key, v)}
      ongoto={goTo}
    />
  </div>

  <div class="find-row">
    <label class="field find">
      Find a setting
      <input class="inp" placeholder="Name, key or what it does" bind:value={s.query} />
    </label>
    {#if cards.length > 0 && s.query.trim() === ''}
      <button
        type="button"
        class="btn quiet"
        aria-expanded={allExpanded}
        onclick={() => expandAll(!allExpanded)}
      >
        {allExpanded ? 'Fold all' : 'Unfold all'}
      </button>
    {/if}
  </div>

  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div
    class="grid"
    bind:this={grid}
    bind:clientWidth={gridWidth}
    style:grid-template-columns="repeat({columns}, minmax(0, 1fr))"
    onkeydown={arrows}
  >
    {#each cards as g, i (g.name)}
      <SettingGroupCard
        name={g.name}
        rows={rowsOf(g)}
        unread={g.unread.length}
        open={isOpen(g)}
        expanded={isExpanded(g)}
        changed={changedIn(g.name)}
        problems={problemsIn(g.name)}
        selected={def?.key ?? null}
        onselect={choose}
        ontoggle={() => toggleUnread(g.name)}
        onexpand={() => toggleExpanded(g.name)}
      />
      {#if i === editorAfter}{@render editorCard()}{/if}
    {/each}
  </div>
  {#if !draft.catalogue}
    <p class="lbl foot">Loading settings…</p>
  {:else if groups.length === 0}
    <p class="lbl foot">No setting matches "{s.query}".</p>
  {/if}
  {#if unreadOnly.length > 0}
    <p class="lbl foot">
      Not read by this model: {unreadGroupsText(unreadOnly)} ·
      <button
        type="button"
        class="link"
        aria-expanded={s.unreadGroupsShown}
        onclick={() => (s.unreadGroupsShown = !s.unreadGroupsShown)}
      >
        {s.unreadGroupsShown ? 'Hide' : 'Show'}
      </button>
    </p>
  {/if}
</HoldHeight>

<div class="card dock" role="region" aria-label="Plan and launch" bind:clientHeight={dockHeight}>
  <PlanGlance
    plan={s.plan}
    saved={draft.dirty ? s.savedPlan : null}
    planning={s.planning}
    unservable={s.unservable !== null}
    ondetails={showPlan}
  />
  <div class="actions">
    <span class="what">
      {#if draft.dirty}
        <span class="dot" aria-hidden="true">●</span>
        <b>{f.plural(draft.count, 'unsaved change')}:</b>
        <span class="num">
          {draft.catalogue
            ? draft.changes
                .slice(0, 2)
                .map((c) => changeText(draft.catalogue!, c))
                .join(' · ')
            : ''}{draft.count > 2 ? ` and ${draft.count - 2} more` : ''}
        </span>
      {:else}
        <span class="t-muted">No unsaved changes</span>
      {/if}
      {#if s.problems.length > 0}
        <button type="button" class="link probs" onclick={() => (problemsOpen = true)}>
          {f.plural(s.problems.length, 'problem')}
        </button>
      {/if}
    </span>
    <div class="row">
      {#if draft.dirty}
        <button type="button" class="btn quiet" disabled={s.busy} onclick={() => draft.discard()}>
          Discard
        </button>
      {/if}
      <button type="button" class="btn" disabled={s.busy || !draft.saved} onclick={() => (naming = true)}>
        Save as preset
      </button>
      <button
        type="button"
        class="btn"
        disabled={s.busy || !draft.dirty || s.invalid.length > 0}
        onclick={() => s.save()}
      >
        Save
      </button>
      <span title={blockedWhy}>
        <button
          type="button"
          class="btn primary"
          disabled={s.busy || !!blockedWhy || !draft.saved}
          aria-describedby={blockedWhy ? 'why' : undefined}
          onclick={() => s.saveAndStart()}
        >
          <Icon name={willRestart ? 'restart' : 'play'} />{draft.dirty
            ? `Save and ${startWord}`
            : willRestart
              ? 'Restart'
              : 'Launch'}
        </button>
      </span>
      {#if blockedWhy}<span class="vh" id="why">{blockedWhy}</span>{/if}
    </div>
  </div>
</div>

{#if switchTo}
  <Dialog title="Save changes to {draft.modelId}?" onclose={stay}>
    <p>
      {f.plural(draft.count, 'change')} to {draft.saved?.file}
      {draft.count === 1 ? 'is' : 'are'} not saved. Values never carry over to {switchTo}.
    </p>
    {#snippet actions()}
      <button type="button" class="btn quiet" onclick={stay}>Cancel</button>
      <button type="button" class="btn" onclick={() => leave('discard')}>Discard</button>
      <button type="button" class="btn primary" disabled={s.invalid.length > 0} onclick={() => leave('save')}>
        Save
      </button>
    {/snippet}
  </Dialog>
{/if}

{#if naming}
  <NameDialog
    title="Save as preset"
    label="Preset name"
    hint="Kept under Yours for {draft.modelId}."
    action="Save as preset"
    onsubmit={(name) => s.saveAsPreset(name)}
    onclose={() => (naming = false)}
  />
{/if}

{#if problemsOpen}
  <Dialog title="Problems" onclose={() => (problemsOpen = false)} width={620}>
    {#if s.problems.length === 0}<p class="sub">✓ No problems. Ready to launch.</p>{/if}
    <div class="stack">
      {#each s.problems as p (`${p.setting}${p.text}`)}
        <Alert level={p.level} title={p.text}>
          {#snippet actions()}
            {#if p.setting}
              {@const key = p.setting}
              <button
                type="button"
                class="btn small"
                onclick={() => {
                  problemsOpen = false;
                  goTo(key);
                }}
              >
                Go to setting
              </button>
            {/if}
          {/snippet}
        </Alert>
      {/each}
    </div>
    {#snippet actions()}
      <button type="button" class="btn primary" onclick={() => (problemsOpen = false)}>Close</button>
    {/snippet}
  </Dialog>
{/if}

<style>
  .find-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: flex-end;
    justify-content: space-between;
  }
  .find {
    flex: 0 1 420px;
  }
  .find .inp {
    width: 100%;
  }
  .grid {
    display: grid;
    gap: 12px;
    /* A folded card beside an unfolded one keeps its own height. */
    align-items: start;
  }
  .editor {
    grid-column: 1 / -1;
    min-width: 0;
    scroll-margin-top: 12px;
  }
  .plan-anchor {
    scroll-margin-top: 12px;
  }
  .dot {
    color: var(--changed-mark);
    animation: fade var(--base) var(--ease);
  }
  .foot {
    padding: 2px 4px;
  }
  /* The plan at a glance and the actions, always in view: every edit's effect is read here, not at the top. */
  .dock {
    position: sticky;
    bottom: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 10px 14px;
    box-shadow: 0 6px 20px rgb(18 24 38 / 0.12);
    z-index: 5;
  }
  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    border-top: 1px solid var(--line-soft);
    padding-top: 8px;
  }
  .what {
    font-size: 13.5px;
  }
  .probs {
    margin-left: 10px;
  }
</style>
