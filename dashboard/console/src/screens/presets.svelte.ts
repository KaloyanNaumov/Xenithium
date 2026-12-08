/** Presets' own data: the list, what applying the selected one would change, and what happened. */
import * as api from '../lib/api/console.ts';
import { errorText, isAbort } from '../lib/api/http.ts';
import type {
  BenchRun,
  Catalogue,
  Plan,
  Preset,
  PresetResults,
  SavedSettings,
  SettingValues,
} from '../lib/api/types.ts';
import * as f from '../lib/format/format.ts';
import { compare, type Comparison } from '../lib/logic/bench.ts';
import {
  blocked,
  checks,
  defaultTicks,
  diffPreset,
  parsePresetFile,
  sameMachine,
  withTicked,
  type Check,
  type PresetDiff,
} from '../lib/logic/presets.ts';
import { tightest } from '../lib/logic/settings.ts';
import type { AppState } from '../lib/state/app.svelte.ts';

export interface Notice {
  level: 'ok' | 'warning' | 'error';
  title: string;
  text: string;
}

/** Everything the detail shows about one preset. */
export interface Shown {
  id: string;
  diff: PresetDiff | null;
  ticks: Record<string, boolean>;
  checks: Check[];
  measured: Measured | null;
  effects: Record<string, string>;
  plan: Plan | null;
  currentPlan: Plan | null;
}

export interface Measured {
  results: PresetResults;
  run: BenchRun | null;
  base: BenchRun | null;
  cmp: Comparison | null;
}

export class PresetsState {
  readonly app: AppState;
  modelId = $state<string | null>(null);
  list = $state.raw<Preset[]>([]);
  runs = $state.raw<BenchRun[]>([]);
  catalogue = $state.raw<Catalogue | null>(null);
  saved = $state.raw<SavedSettings | null>(null);
  selectedId = $state<string | null>(null);
  showHidden = $state(false);
  loadError = $state<string | null>(null);
  notice = $state.raw<Notice | null>(null);
  busy = $state(false);

  /** Ticks per preset, kept while the screen is open */
  private ticksById = $state.raw<Record<string, Record<string, boolean>>>({});
  applied = $state.raw<{ id: string; n: number } | null>(null);

  plan = $state.raw<Plan | null>(null);
  currentPlan = $state.raw<Plan | null>(null);
  /** The plan with one row alone, by key */
  alone = $state.raw<Record<string, Plan>>({});
  planning = $state(false);
  planError = $state<string | null>(null);
  private abort: AbortController | null = null;
  private loadSeq = 0;

  constructor(app: AppState) {
    this.app = app;
  }

  readonly model = $derived.by(() => this.app.models.find((m) => m.id === this.modelId) ?? null);
  readonly selected = $derived.by((): Preset | null => {
    const active = this.saved?.preset?.id;
    return (
      this.list.find((p) => p.id === this.selectedId) ??
      this.list.find((p) => p.id === active) ??
      this.list[0] ??
      null
    );
  });

  readonly diff = $derived.by((): PresetDiff | null =>
    this.selected && this.model && this.catalogue && this.saved && !this.selected.foreign_model
      ? diffPreset(this.selected, this.model, this.catalogue, this.saved.values)
      : null,
  );
  readonly ticks = $derived.by((): Record<string, boolean> => {
    if (!this.diff || !this.selected) return {};
    return { ...defaultTicks(this.diff), ...this.ticksById[this.selected.id] };
  });
  readonly ticked = $derived.by(
    () => this.diff?.rows.filter((r) => this.ticks[r.key] && r.bad === null) ?? [],
  );
  readonly applicable = $derived.by(() => this.diff?.rows.filter((r) => r.bad === null).length ?? 0);

  readonly checks = $derived.by(() => {
    const { selected, diff, model, catalogue, saved } = this;
    const machine = this.app.machine;
    if (!selected || !model || !machine || !catalogue || !saved) return [];
    const empty: PresetDiff = { rows: [], skipped: [], renamed: [], sameWeights: null };
    return checks(
      selected,
      diff ?? empty,
      this.ticks,
      { model, machine, catalogue, current: saved.values },
      this.ticked.length > 0 ? this.plan : this.currentPlan,
      this.currentPlan,
    );
  });
  readonly blocked = $derived.by(() =>
    this.selected ? blocked(this.selected, this.ticked.length > 0 ? this.plan : null) : null,
  );

  /** Measured on other cards than the ones here */
  readonly elsewhere = $derived.by(() => {
    const p = this.selected;
    const machine = this.app.machine;
    return p?.machine && this.model && machine ? !sameMachine(p.machine, this.model, machine) : false;
  });

  /** The selected preset's run against the active preset's run on the same corpus and machine. */
  readonly measured = $derived.by((): Measured | null => {
    const p = this.selected;
    if (!p?.results || p.results.streams.length === 0) return null;
    const run = this.runs.find((r) => r.id === (p.run_id ?? p.results?.run_id));
    const base = run
      ? this.runs.find(
          (r) => r.id !== run.id && r.preset === this.saved?.preset?.name && compare(r, run).fair,
        )
      : undefined;
    return {
      results: p.results,
      run: run ?? null,
      base: base ?? null,
      cmp: run && base ? compare(base, run) : null,
    };
  });

  /* ---------- loading ---------- */

  async open(modelId: string): Promise<void> {
    const seq = ++this.loadSeq;
    this.modelId = modelId;
    this.loadError = null;
    this.applied = null;
    this.plan = null;
    this.currentPlan = null;
    this.list = [];
    this.saved = null;
    this.catalogue = null;
    try {
      const [list, catalogue, saved, runs] = await Promise.all([
        api.presets.list(modelId),
        api.catalogue(modelId),
        api.settings.get(modelId),
        api.bench.runs(modelId).catch(() => []),
      ]);
      if (seq !== this.loadSeq) return;
      this.list = list;
      this.catalogue = catalogue;
      this.saved = saved;
      this.runs = runs;
    } catch (e) {
      if (seq === this.loadSeq) this.loadError = errorText(e);
    }
  }

  async refresh(): Promise<void> {
    const id = this.modelId;
    if (!id) return;
    try {
      const [list, saved, runs] = await Promise.all([
        api.presets.list(id),
        api.settings.get(id),
        api.bench.runs(id).catch(() => this.runs),
      ]);
      if (this.modelId !== id) return;
      this.list = list;
      this.saved = saved;
      this.runs = runs;
    } catch (e) {
      this.fail('Presets did not reload', e);
    }
  }

  /** Runs the plan for the ticked changes, and one per row alone. */
  async runPlan(): Promise<void> {
    const { modelId, saved, diff } = this;
    this.abort?.abort();
    if (!modelId || !saved) return;
    const abort = new AbortController();
    this.abort = abort;
    this.planning = true;
    try {
      const ask = (values: SettingValues) =>
        api.plan({ model_id: modelId, values }, abort.signal).then((r) => r.plan);
      const after = diff ? withTicked(diff, this.ticks, saved.values) : saved.values;
      const rows = diff?.rows.filter((r) => r.bad === null && r.def.in_plan) ?? [];
      const [plan, current, ...each] = await Promise.all([
        ask(after),
        ask(saved.values),
        ...rows.map((r) => ask({ ...saved.values, [r.key]: r.to })),
      ]);
      if (abort.signal.aborted) return;
      this.plan = plan;
      this.currentPlan = current;
      this.alone = Object.fromEntries(
        rows.flatMap((r, i) => {
          const p = each[i];
          return p ? [[r.key, p]] : [];
        }),
      );
      this.planError = null;
    } catch (e) {
      if (!isAbort(e) && !abort.signal.aborted) this.planError = errorText(e);
    } finally {
      if (this.abort === abort) this.planning = false;
    }
  }

  dispose(): void {
    this.abort?.abort();
  }

  /** What one row does alone, in words. */
  effect(key: string): string {
    const parts: string[] = [];
    const m = this.measured;
    if (m?.cmp && m.cmp.settings.length === 1 && m.cmp.settings[0]?.key === key) {
      const first = m.cmp.byStreams[0];
      const last = m.cmp.byStreams.at(-1);
      if (first && last && first !== last)
        parts.push(
          `Measured ${f.change(first.change)} at ${f.plural(first.streams, 'stream')}, ${f.change(last.change)} at ${last.streams}`,
        );
    }
    const p = this.alone[key];
    const now = this.currentPlan;
    if (p && now) {
      if (!p.loads) return 'Will not load alone';
      const d = f.relative(now.kv.pool_tokens, p.kv.pool_tokens) ?? 0;
      const free = (tightest(now)?.free_gib ?? 0) - (tightest(p)?.free_gib ?? 0);
      if (Math.abs(d) >= 0.005) parts.push(`KV pool ${f.change(d)}`);
      if (Math.abs(free) >= 0.05)
        parts.push(`${f.gib(Math.abs(free))} ${free > 0 ? 'more' : 'less'} VRAM per card`);
      if (parts.length === 0) parts.push('KV pool and VRAM stay the same');
    }
    return parts.join(', ');
  }

  /* ---------- actions ---------- */

  private fail(title: string, e: unknown): void {
    this.notice = { level: 'error', title, text: errorText(e) };
  }

  private async act(title: string, fn: () => Promise<void>): Promise<void> {
    this.busy = true;
    this.notice = null;
    try {
      await fn();
    } catch (e) {
      this.fail(title, e);
    } finally {
      this.busy = false;
    }
  }

  select(id: string): void {
    this.selectedId = id;
    this.notice = null;
    if (this.applied && this.applied.id !== id) this.applied = null;
  }

  tick(key: string, on: boolean): void {
    const id = this.selected?.id;
    if (!id) return;
    this.ticksById = { ...this.ticksById, [id]: { ...this.ticksById[id], [key]: on } };
  }

  private took(saved: SavedSettings): void {
    this.saved = saved;
    const d = this.app.draft;
    if (d.modelId === saved.model_id && d.saved) {
      if (d.dirty) d.rebase(saved);
      else d.take(saved);
    }
  }

  apply(): Promise<void> {
    return this.act('Not applied', async () => {
      const { selected, saved, modelId, diff } = this;
      if (!selected || !saved || !modelId || !diff || this.ticked.length === 0) return;
      const changes = Object.fromEntries(this.ticked.map((r) => [r.key, r.to]));
      const n = this.ticked.length;
      // Taken before the write: afterwards there is nothing left to compare with.
      const shown: Shown = {
        id: selected.id,
        diff,
        ticks: this.ticks,
        checks: this.checks,
        measured: this.measured,
        effects: Object.fromEntries(diff.rows.map((r) => [r.key, this.effect(r.key)])),
        plan: this.plan,
        currentPlan: this.currentPlan,
      };
      this.took(await api.presets.apply(selected.id, modelId, saved.version, changes, this.applicable));
      this.frozen = shown;
      this.applied = { id: selected.id, n };
    });
  }

  /** What the table showed when Apply was pressed, so the result stays readable. */
  private frozen = $state.raw<Shown | null>(null);

  /** What the screen shows: the comparison now, or the one that was just applied. */
  readonly shown = $derived.by((): Shown | null => {
    const p = this.selected;
    if (!p) return null;
    if (this.applied?.id === p.id && this.frozen?.id === p.id) return this.frozen;
    return {
      id: p.id,
      diff: this.diff,
      ticks: this.ticks,
      checks: this.checks,
      measured: this.measured,
      effects: Object.fromEntries(this.diff?.rows.map((r) => [r.key, this.effect(r.key)]) ?? []),
      plan: this.plan,
      currentPlan: this.currentPlan,
    };
  });

  /** The preset the server runs with; after an apply that is still the old one, until the restart. */
  readonly activeId = $derived.by((): string | null => {
    const running = this.app.status?.preset;
    if (this.app.server?.restart_pending && running && this.app.server.model_id === this.modelId)
      return this.list.find((p) => p.name === running)?.id ?? null;
    return this.saved?.preset?.id ?? null;
  });

  undo(): Promise<void> {
    return this.act('Not undone', async () => {
      if (!this.modelId) return;
      this.took(await api.settings.undo(this.modelId));
      this.applied = null;
      this.frozen = null;
      this.notice = {
        level: 'ok',
        title: 'Undone',
        text: 'The settings file is back to the version before the apply.',
      };
    });
  }

  restart(): Promise<void> {
    return this.act('Not restarted', () =>
      this.app.live ? api.server.restart() : api.server.launch(this.modelId ?? ''),
    );
  }

  async saveCurrent(name: string): Promise<string | null> {
    const { modelId, model, saved } = this;
    const machine = this.app.machine;
    if (!modelId || !saved) return 'Settings are still loading.';
    const gpu = machine?.cards[0];
    try {
      const p = await api.presets.create(
        modelId,
        {
          format: 'xenithium.preset/1',
          name,
          model: { id: modelId, arch: model?.arch ?? null, weights_id: model?.weights_id ?? null },
          machine: gpu
            ? { cards: model?.cards ?? 1, gpu: gpu.name.replace(/^Intel /, ''), vram_gib: gpu.vram_gib }
            : null,
          engine: machine?.engine ?? null,
          settings: saved.values,
        },
        true,
      );
      await this.refresh();
      this.selectedId = p.id;
      this.notice = {
        level: 'ok',
        title: `Saved as "${name}"`,
        text: `It is now the active preset for ${modelId}.`,
      };
      return null;
    } catch (e) {
      return errorText(e);
    }
  }

  async copy(name: string): Promise<string | null> {
    const p = this.selected;
    if (!p || !this.modelId) return 'Choose a preset first.';
    try {
      const made = await api.presets.create(
        this.modelId,
        {
          format: 'xenithium.preset/1',
          name,
          model: p.model ?? { id: this.modelId },
          machine: p.machine,
          engine: p.engine,
          settings: p.settings,
          results: p.results,
        },
        false,
      );
      await this.refresh();
      this.selectedId = made.id;
      this.notice = {
        level: 'ok',
        title: `Saved a copy as "${name}"`,
        text: 'It is under Yours and can be edited.',
      };
      return null;
    } catch (e) {
      return errorText(e);
    }
  }

  async rename(name: string): Promise<string | null> {
    if (!this.selected) return null;
    try {
      await api.presets.update(this.selected.id, { name });
      await this.refresh();
      return null;
    } catch (e) {
      return errorText(e);
    }
  }

  hide(hidden: boolean): Promise<void> {
    return this.act('Not changed', async () => {
      if (!this.selected) return;
      await api.presets.update(this.selected.id, { hidden });
      await this.refresh();
      if (hidden && !this.showHidden) this.selectedId = null;
    });
  }

  remove(): Promise<void> {
    return this.act('Not deleted', async () => {
      const p = this.selected;
      if (!p) return;
      await api.presets.remove(p.id);
      this.selectedId = null;
      await this.refresh();
      this.notice = { level: 'ok', title: `Deleted "${p.name}"`, text: 'The settings file is unchanged.' };
    });
  }

  benchmarkHere(): Promise<void> {
    return this.act('Benchmark not started', async () => {
      const p = this.selected;
      if (!p || !this.modelId) return;
      const { run_id } = await api.bench.start({
        model_id: this.modelId,
        preset_id: p.id,
        bench_preset_id: 'builtin:quick',
      });
      this.notice = {
        level: 'ok',
        title: `Run ${run_id} started`,
        text: `A quick run with "${p.name}" on this machine, about 6 minutes. Follow it on Benchmarks.`,
      };
    });
  }

  async importFile(file: File): Promise<void> {
    await this.act('Not imported', async () => {
      const text = await file.text();
      const parsed = parsePresetFile(text, file.name);
      if (!parsed.ok) {
        this.notice = { level: 'error', title: parsed.title, text: parsed.text };
        return;
      }
      const here = this.modelId ?? '';
      const { preset, filed_under } = await api.presets.importFile(file.name, JSON.parse(text), here);
      if (filed_under !== here) {
        await this.open(filed_under);
        this.app.router.go('presets', filed_under);
      } else await this.refresh();
      this.selectedId = preset.id;
      this.notice = preset.foreign_model
        ? {
            level: 'warning',
            title: `${file.name} is for ${preset.foreign_model}`,
            text: 'That model is not on this machine, so the file waits under Imported.',
          }
        : filed_under !== here
          ? {
              level: 'ok',
              title: `Filed under ${filed_under}`,
              text: `${file.name} was made for that model, so the view switched to it.`,
            }
          : { level: 'ok', title: `Imported ${file.name}`, text: 'Nothing changes until you apply it.' };
    });
  }
}
