<script lang="ts">
  /** A saved setup for each model. Applying one is never blind. */
  import Alert from '../components/Alert.svelte';
  import ConfigureTabs from '../components/ConfigureTabs.svelte';
  import Dialog from '../components/Dialog.svelte';
  import FilePick from '../components/FilePick.svelte';
  import HoldHeight from '../components/HoldHeight.svelte';
  import Icon from '../components/Icon.svelte';
  import ModelBar from '../components/ModelBar.svelte';
  import NameDialog from '../components/NameDialog.svelte';
  import PageHead from '../components/PageHead.svelte';
  import type { Plan, Preset, PresetSource } from '../lib/api/types.ts';
  import { downloadText } from '../lib/download.ts';
  import * as f from '../lib/format/format.ts';
  import { exportFileName, machineText, sameMachine, toPresetFile } from '../lib/logic/presets.ts';
  import { display, tightest } from '../lib/logic/settings.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';
  import { PresetsState } from './presets.svelte.ts';

  const app = getApp();
  const s = new PresetsState(app);

  let dialog = $state<'save' | 'copy' | 'rename' | 'delete' | null>(null);
  let dragging = $state(0);

  const wanted = $derived(app.router.route.arg ?? app.draft.modelId ?? app.modelId);
  const askedId = $derived(app.router.route.query.get('id'));
  /** Another model's presets are on their way: the page keeps its size until they are here. */
  const loading = $derived(s.modelId !== null && s.catalogue === null && s.loadError === null);

  $effect(() => {
    if (wanted && wanted !== s.modelId) void s.open(wanted);
  });
  $effect(() => {
    if (askedId) s.selectedId = askedId;
  });
  $effect(() => {
    void s.diff;
    void s.ticks;
    if (s.saved) void s.runPlan();
  });
  $effect(() => {
    const v = app.settingsVersion;
    if (v && s.saved && v.model_id === s.modelId && v.version !== s.saved.version && !s.busy)
      void s.refresh();
  });
  // A finished benchmark adds a run, and may replace another machine's results.
  $effect(() => {
    if (app.bench?.state === 'done') void s.refresh();
  });
  $effect(() => () => s.dispose());

  const GROUPS: [PresetSource, string, string][] = [
    ['builtin', 'Built in', 'None for this model.'],
    ['user', 'Yours', 'Nothing saved yet. "Save current settings" keeps this setup here.'],
    ['bench', 'From benchmarks', 'No runs for this model yet. A quick run takes about 6 minutes.'],
    ['import', 'Imported', 'No files yet. Drop one below.'],
  ];
  const SOURCE: Record<PresetSource, string> = {
    builtin: 'Built in',
    user: 'Yours',
    bench: 'Benchmark',
    import: 'Imported file',
  };

  const hiddenCount = $derived(s.list.filter((p) => p.hidden).length);
  const p = $derived(s.selected);
  const activeId = $derived(s.activeId);

  function side(x: Preset): { text: string; cls: string } {
    if (x.id === activeId) return { text: '✓ active', cls: 't-ok' };
    if (x.foreign_model) return { text: '× other model', cls: 't-error' };
    if (x.machine && s.model && app.machine && !sameMachine(x.machine, s.model, app.machine))
      return { text: `! ${x.machine.gpu.replace('Arc Pro ', '')}`, cls: 't-warning' };
    const one = x.results?.streams.find((r) => r.streams === 1);
    if (one && x.source !== 'user') return { text: f.tokPerSec(one.all_tok_s), cls: 't-muted' };
    if (x.tag) return { text: x.tag, cls: 't-muted' };
    return { text: x.saved_at_ms === null ? '' : f.day(x.saved_at_ms), cls: 't-muted' };
  }

  const applied = $derived(p && s.applied?.id === p.id ? s.applied : null);
  const shown = $derived(s.shown);
  const rows = $derived(shown?.diff?.rows ?? []);
  const skipped = $derived(shown?.diff?.skipped ?? []);
  const label = $derived(s.saved?.preset?.name ?? '');
  const n = $derived(s.ticked.length);
  const pending = $derived(app.server?.restart_pending ?? false);
  const restarting = $derived(
    ['draining', 'restarting', 'loading', 'warming'].includes(app.server?.state ?? ''),
  );

  const freeOf = (plan: Plan) => f.gib(tightest(plan)?.free_gib ?? null);
  const ICON = { ok: '✓', warning: '!', error: '×', info: '·' } as const;
  const WORD = { ok: 'Passed:', warning: 'Warning:', error: 'Error:', info: 'Note:' } as const;

  function exportPreset(): void {
    if (!p || !s.model || !app.machine) return;
    const file = toPresetFile(p, { model: s.model, machine: app.machine });
    downloadText(exportFileName(p.name), `${JSON.stringify(file, null, 2)}\n`);
  }

  function drop(e: DragEvent): void {
    e.preventDefault();
    dragging = 0;
    for (const file of e.dataTransfer?.files ?? []) void s.importFile(file);
  }
</script>

<PageHead title="Presets">
  {#snippet actions()}<ConfigureTabs on="presets" modelId={s.modelId} />{/snippet}
</PageHead>

<ModelBar
  models={app.models}
  value={s.modelId}
  onpick={(id) => app.router.go('presets', id)}
  hint="Each model keeps its own presets. Choose whose to see."
/>

{#if s.loadError}
  <Alert level="error" title="Presets did not load" text={s.loadError}>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => wanted && s.open(wanted)}>Try again</button>
    {/snippet}
  </Alert>
{/if}

<HoldHeight holding={loading}>
  <div class="cols">
    <section
      class={['card list', dragging > 0 && 'drag']}
      aria-label="Presets"
      ondragenter={(e) => {
        e.preventDefault();
        dragging++;
      }}
      ondragover={(e) => e.preventDefault()}
      ondragleave={() => (dragging = Math.max(0, dragging - 1))}
      ondrop={drop}
    >
      <div class="row tools">
        <button type="button" class="btn" disabled={!s.saved} onclick={() => (dialog = 'save')}>
          Save current settings
        </button>
        <FilePick label="Import file" disabled={s.busy} onfile={(file) => void s.importFile(file)} />
      </div>
      {#each GROUPS as [source, title, empty] (source)}
        {@const items = s.list.filter((x) => x.source === source && (!x.hidden || s.showHidden))}
        <h2 class="list-head">{title}</h2>
        {#each items as x (x.id)}
          {@const right = side(x)}
          <button type="button" class="list-row" aria-current={x.id === p?.id} onclick={() => s.select(x.id)}>
            <span class={{ 't-muted': x.hidden }}>{x.name}{x.hidden ? ' (hidden)' : ''}</span>
            <span class={['num tag', right.cls]}>{right.text}</span>
          </button>
        {:else}
          <p class="lbl none">
            {empty}
            {#if source === 'bench'}<a href={href('benchmarks')}>Run quick benchmark</a>{/if}
          </p>
        {/each}
      {/each}
      {#if hiddenCount > 0}
        <p class="lbl none">
          <button type="button" class="link" onclick={() => (s.showHidden = !s.showHidden)}>
            {s.showHidden ? 'Keep hidden ones out' : `Show ${f.plural(hiddenCount, 'hidden preset')}`}
          </button>
        </p>
      {/if}
      <div class="drop">
        <b>Drop a .json here</b>
        <span class="lbl">
          A preset from another console, or a benchmark result. It is filed under the model it names.
        </span>
      </div>
    </section>

    {#if p}
      <section class="card detail" aria-label={p.name}>
        {#if s.notice}
          <Alert
            level={s.notice.level}
            title={s.notice.title}
            text={s.notice.text}
            ondismiss={() => (s.notice = null)}
          />
        {/if}
        <div>
          <div class="row">
            <h2 class="big">{p.name}</h2>
            <span class="badge">{SOURCE[p.source]}</span>
            {#if p.id === activeId}<span class="badge ok">✓ active</span>{/if}
          </div>
          <p class="lbl meta">
            {#if p.source === 'builtin'}
              {p.description}
            {:else if p.source === 'bench'}
              From <a href={href('benchmarks', null, { runs: String(p.run_id) })}>
                run {p.run_id}
              </a>{p.saved_at_ms ? `, ${f.day(p.saved_at_ms)}` : ''}{p.results
                ? `, ${p.results.corpus} corpus`
                : ''}. The preset keeps the run's settings and results.
            {:else if p.source === 'import'}
              Imported from <span class="mono">{p.file_name}</span>{p.engine?.commit
                ? `, made with engine ${p.engine.commit}`
                : ''}.
            {:else}
              Saved {p.saved_at_ms ? f.day(p.saved_at_ms) : ''} from Configure.
            {/if}
          </p>
        </div>

        {#if applied}
          {#if pending || restarting}
            <Alert
              level="ok"
              title="Applied {f.plural(applied.n, 'change')} to {s.modelId}"
              text={app.live || restarting
                ? 'The server keeps running with the old settings until it restarts. Restart waits for running replies to finish.'
                : 'They take effect at the next launch.'}
            >
              {#snippet actions()}
                <button
                  type="button"
                  class="btn primary"
                  disabled={s.busy || restarting}
                  onclick={() => s.restart()}
                >
                  <Icon name="restart" />{restarting ? 'Restarting…' : 'Restart now'}
                </button>
                <button type="button" class="btn" disabled={s.busy || restarting} onclick={() => s.undo()}>
                  Undo
                </button>
              {/snippet}
            </Alert>
          {:else if app.server?.state === 'stopped'}
            <Alert
              level="ok"
              title="Applied {f.plural(applied.n, 'change')} to {s.modelId}"
              text="They take effect at the next launch."
            >
              {#snippet actions()}
                <button type="button" class="btn primary" disabled={s.busy} onclick={() => s.restart()}>
                  Launch
                </button>
                <button type="button" class="btn" disabled={s.busy} onclick={() => s.undo()}>Undo</button>
              {/snippet}
            </Alert>
          {:else}
            <Alert
              level="ok"
              title="Serving with {app.server?.preset?.label ?? label}"
              text="Undo is gone after a launch. The settings file keeps its earlier versions."
            />
          {/if}
        {/if}

        {#if shown?.measured}
          {@const m = shown.measured}
          <div class="inset">
            <div class="spread">
              <b>
                {m.cmp
                  ? `Measured here, against ${m.base?.preset ?? m.base?.name ?? ''} (run ${m.base?.id})`
                  : s.elsewhere && p.machine
                    ? `Measured on ${machineText(p.machine)}, not here`
                    : 'Measured here'}
              </b>
              <span class="lbl">
                {m.cmp ? 'same corpus, same cards, all streams' : `${m.results.corpus} corpus, all streams`}
              </span>
            </div>
            <div class="scroll-x">
              <table class="t clear">
                <thead>
                  <tr>
                    <th><span class="vh">Streams</span></th>
                    {#if m.cmp}<th class="r">{m.base?.preset ?? m.base?.name}</th>{/if}
                    <th class="r">This preset</th>
                    {#if m.cmp}<th class="r">Change</th>{/if}
                  </tr>
                </thead>
                <tbody>
                  {#each m.results.streams as r (r.streams)}
                    {@const c = m.cmp?.byStreams.find((x) => x.streams === r.streams)}
                    <tr>
                      <td>{f.plural(r.streams, 'stream')}</td>
                      {#if m.cmp}<td class="r">{f.tokPerSec(c?.a)}</td>{/if}
                      <td class="r"><b>{f.tokPerSec(r.all_tok_s)}</b></td>
                      {#if m.cmp}
                        <td
                          class={[
                            'r bold',
                            (c?.change ?? 0) > 0.005 && 't-ok',
                            (c?.change ?? 0) < -0.005 && 't-warning',
                          ]}
                        >
                          {f.change(c?.change)}
                        </td>
                      {/if}
                    </tr>
                  {/each}
                </tbody>
              </table>
            </div>
            {#if s.elsewhere}
              <div class="row">
                <button type="button" class="btn small" disabled={s.busy} onclick={() => s.benchmarkHere()}>
                  Benchmark here
                </button>
                <span class="lbl">A quick run, about 6 minutes. Its results replace these.</span>
              </div>
            {/if}
          </div>
        {/if}

        <ul class="checks">
          {#each shown?.checks ?? [] as c (c.text)}
            <li>
              <span class={['icon', c.level === 'info' ? 't-muted' : `t-${c.level}`]} aria-hidden="true">
                {ICON[c.level]}
              </span>
              <span><span class="vh">{WORD[c.level]}</span> {c.text}</span>
            </li>
          {/each}
        </ul>

        {#if rows.length > 0}
          <div class="scroll-x">
            <table class="t">
              <thead>
                <tr>
                  <th class="tickcol"><span class="vh">Apply</span></th>
                  <th>Setting</th>
                  <th>Now</th>
                  <th>Preset</th>
                  <th>Effect alone</th>
                </tr>
              </thead>
              <tbody>
                {#each rows as r (r.key)}
                  {@const on = (shown?.ticks[r.key] ?? false) && r.bad === null}
                  <tr class={{ off: !on }}>
                    <td>
                      <input
                        type="checkbox"
                        checked={on}
                        disabled={r.bad !== null || applied !== null}
                        aria-label="Apply {r.def.name}"
                        onchange={(e) => s.tick(r.key, e.currentTarget.checked)}
                      />
                    </td>
                    <td>{r.def.name}<span class="mono lbl key">{r.key}</span></td>
                    <td class="mono num">{display(r.def, r.from)}</td>
                    <td class="mono num to">→ {display(r.def, r.to)}</td>
                    <td class="eff">
                      {#if r.bad}
                        <span class="t-error">× {r.bad}</span>
                      {:else}
                        {shown?.effects[r.key]}
                        {#if r.changesOutput}<span class="badge warning">! changes output</span>{/if}
                        {#if r.becomesExact}<span class="badge ok">✓ exact</span>{/if}
                      {/if}
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        {:else if !p.foreign_model && s.saved}
          <p class="sub">
            {skipped.length > 0
              ? 'No setting would change.'
              : 'Matches the current settings. Nothing to apply.'}
          </p>
        {/if}

        {#if skipped.length > 0}
          <div>
            <span class="lbl">Not applied</span>
            <ul class="skip">
              {#each skipped as k (k.key)}<li><code class="mono">{k.key}</code>: {k.reason}</li>{/each}
            </ul>
          </div>
        {/if}

        {#if s.planError}<Alert level="error" title="The plan did not run" text={s.planError} />{/if}
        {#if rows.length > 0 && shown?.plan && shown.currentPlan && (n > 0 || applied)}
          <div class="row num after">
            <b>Free VRAM per card after applying</b>
            <span>{freeOf(shown.currentPlan)} → {freeOf(shown.plan)}</span>
            {#if shown.plan.kv.pool_tokens !== shown.currentPlan.kv.pool_tokens}
              <span>
                KV pool {f.int(shown.currentPlan.kv.pool_tokens)} → {f.tokens(shown.plan.kv.pool_tokens)}
              </span>
            {/if}
            {#if shown.plan.loads}<span class="t-ok">✓ loads</span>{:else}<span class="t-error">
                × will not load
              </span>{/if}
            {#if s.planning && !applied}<span class="lbl">updating…</span>{/if}
          </div>
        {/if}

        <div class="row">
          <button
            type="button"
            class="btn primary"
            disabled={s.busy || n === 0 || s.blocked !== null || applied !== null}
            title={s.blocked}
            onclick={() => s.apply()}
          >
            {applied ? 'Applied' : n > 0 ? `Apply ${f.plural(n, 'change')}` : 'Apply'}
          </button>
          <button type="button" class="btn" onclick={exportPreset}>
            <Icon name="download" />Export .json
          </button>
          <button type="button" class="btn" onclick={() => (dialog = 'copy')}>Save a copy</button>
          {#if p.source === 'user' || p.source === 'import'}
            <button type="button" class="btn" onclick={() => (dialog = 'rename')}>Rename</button>
            <button type="button" class="btn danger" onclick={() => (dialog = 'delete')}>Delete</button>
          {:else if p.source === 'builtin'}
            <button type="button" class="btn quiet" disabled={s.busy} onclick={() => s.hide(!p.hidden)}>
              {p.hidden ? 'Show in the list' : 'Hide'}
            </button>
          {/if}
          {#if s.blocked}
            <span class="t-error">× {s.blocked}</span>
          {:else if s.saved}
            <span class="lbl">Writes {s.saved.file}. Never restarts by itself.</span>
          {/if}
        </div>
      </section>
    {:else if loading}
      <section class="card detail" aria-label="Loading presets">
        <p class="lbl">Loading the presets of {s.modelId}…</p>
      </section>
    {/if}
  </div>
</HoldHeight>

{#if dialog === 'save'}
  <NameDialog
    title="Save current settings"
    label="Preset name"
    hint={app.draft.dirty && app.draft.modelId === s.modelId
      ? 'Keeps what the settings file holds now. Edits in Configure that are not saved are left out.'
      : `Keeps what ${s.saved?.file ?? 'the settings file'} holds now.`}
    action="Save"
    onsubmit={(name) => s.saveCurrent(name)}
    onclose={() => (dialog = null)}
  />
{:else if dialog === 'copy' && p}
  <NameDialog
    title="Save a copy"
    label="Preset name"
    initial="{p.name} (copy)"
    action="Save a copy"
    onsubmit={(name) => s.copy(name)}
    onclose={() => (dialog = null)}
  />
{:else if dialog === 'rename' && p}
  <NameDialog
    title="Rename preset"
    label="Preset name"
    initial={p.name}
    action="Rename"
    onsubmit={(name) => s.rename(name)}
    onclose={() => (dialog = null)}
  />
{:else if dialog === 'delete' && p}
  <Dialog title={`Delete "${p.name}"?`} onclose={() => (dialog = null)}>
    <p>
      The preset is removed from this machine. The settings file does not change. Export it first to keep it.
    </p>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (dialog = null)}>Cancel</button>
      <button
        type="button"
        class="btn danger"
        onclick={() => {
          dialog = null;
          void s.remove();
        }}
      >
        Delete
      </button>
    {/snippet}
  </Dialog>
{/if}

<style>
  .cols {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: flex-start;
  }
  .list {
    /* A fixed width: the list must not widen while no preset is open (another model loading, or none at all). */
    flex: 0 0 300px;
    padding: 6px 0;
    display: flex;
    flex-direction: column;
  }
  .list.drag {
    border-color: var(--changed-mark);
    background: var(--fill-selected);
  }
  .tools {
    padding: 8px 12px 2px;
  }
  .tag {
    font-size: 12px;
    white-space: nowrap;
  }
  .none {
    padding: 4px 14px 6px;
  }
  .drop {
    margin: 14px 12px 8px;
    padding: 12px;
    border: 1.5px dashed var(--line-control);
    border-radius: 9px;
    font-size: 13px;
    color: var(--ink-2);
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .detail {
    flex: 999 1 520px;
    min-width: 0;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .meta {
    font-size: 13px;
    margin-top: 4px;
  }
  .inset {
    background: var(--fill-inset);
    border-radius: 9px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .inset b {
    font-size: 13.5px;
  }
  .bold {
    font-weight: 650;
  }
  .checks {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 5px;
    font-size: 13.5px;
  }
  .checks li {
    display: flex;
    gap: 8px;
  }
  .icon {
    font-weight: 700;
  }
  .tickcol {
    width: 36px;
  }
  .key {
    display: block;
    font-size: 11px;
  }
  .eff {
    color: var(--ink-2);
    font-size: 13px;
  }
  /* Unticked rows are quieter but stay readable: they can be ticked again. */
  .off td {
    color: var(--muted);
  }
  .off .to {
    text-decoration: line-through;
  }
  .skip {
    margin: 4px 0 0;
    padding-left: 18px;
    font-size: 13px;
    color: var(--ink-2);
  }
  .skip code {
    font-size: 12px;
  }
  .after {
    gap: 6px 14px;
    font-size: 13.5px;
  }
  @media (max-width: 800px) {
    .list {
      flex-basis: 100%;
    }
  }
</style>
