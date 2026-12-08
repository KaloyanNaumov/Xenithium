/** Benchmarks' own data: the runs, which ones are compared, and the run in progress. */
import * as api from '../lib/api/console.ts';
import { errorText } from '../lib/api/http.ts';
import type {
  BenchOptions,
  BenchPreset,
  BenchRun,
  BenchSpec,
  Preset,
  SettingValues,
} from '../lib/api/types.ts';
import { compare, type Comparison } from '../lib/logic/bench.ts';
import { find } from '../lib/logic/settings.ts';
import type { AppState } from '../lib/state/app.svelte.ts';

/** Four series keep their own colour and label; a fifth would not. */
export const MOST = 4;

export class BenchmarksState {
  readonly app: AppState;
  modelId = $state<string | null>(null);
  runs = $state.raw<BenchRun[]>([]);
  presets = $state.raw<Preset[]>([]);
  options = $state.raw<BenchOptions | null>(null);
  benchPresets = $state.raw<BenchPreset[]>([]);
  private saved = $state.raw<SettingValues>({});
  private slotsDefault = $state<number | null>(null);
  picked = $state.raw<number[]>([]);
  /** Which picked run is compared against A */
  against = $state(1);
  loaded = $state(false);
  error = $state<string | null>(null);
  notice = $state.raw<{ level: 'ok' | 'warning' | 'error'; title: string; text: string } | null>(null);
  busy = $state(false);

  constructor(app: AppState) {
    this.app = app;
  }

  /** The runs being compared, oldest first: A is the baseline. */
  readonly compared = $derived.by(() =>
    this.picked
      .map((id) => this.runs.find((r) => r.id === id))
      .filter((r): r is BenchRun => r !== undefined)
      .sort((a, b) => (a.finished_at_ms ?? Infinity) - (b.finished_at_ms ?? Infinity) || a.id - b.id),
  );
  readonly a = $derived.by(() => this.compared[0] ?? null);
  readonly b = $derived.by(() => this.compared[Math.min(this.against, this.compared.length - 1)] ?? null);
  readonly comparison = $derived.by((): Comparison | null =>
    this.a && this.b && this.a !== this.b ? compare(this.a, this.b) : null,
  );

  async load(modelId: string, wanted: number[]): Promise<void> {
    this.modelId = modelId;
    try {
      const [runs, options, presets, benchPresets, saved, catalogue] = await Promise.all([
        api.bench.runs(modelId),
        api.bench.options(),
        api.presets.list(modelId),
        api.bench.presets(modelId),
        api.settings.get(modelId),
        api.catalogue(modelId),
      ]);
      if (this.modelId !== modelId) return;
      this.runs = runs;
      this.options = options;
      this.presets = presets;
      this.benchPresets = benchPresets;
      this.keepChoice();
      this.saved = saved.values;
      this.slotsDefault = Number(find(catalogue, 'XEN_SLOTS')?.default ?? NaN) || null;
      this.error = null;
      const known = wanted.filter((id) => runs.some((r) => r.id === id));
      if (known.length > 0) this.picked = known;
      else this.picked = this.picked.filter((id) => runs.some((r) => r.id === id));
      if (this.picked.length < 2) this.fill();
      this.loaded = true;
    } catch (e) {
      this.error = errorText(e);
    }
  }

  async loadBenchPresets(): Promise<void> {
    if (this.modelId) this.benchPresets = await api.bench.presets(this.modelId);
    this.keepChoice();
  }

  /** The benchmark preset chosen on Run and shown on Presets: the quick one until the person picks another. */
  chosenPresetId = $state('');
  readonly chosenPreset = $derived.by(
    () => this.benchPresets.find((p) => p.id === this.chosenPresetId) ?? null,
  );

  private keepChoice(): void {
    if (!this.benchPresets.some((p) => p.id === this.chosenPresetId))
      this.chosenPresetId = this.benchPresets[0]?.id ?? '';
  }

  /** Saves a new benchmark preset, or `editing` under its new name and spec; the saved one becomes the choice. */
  async savePreset(editing: BenchPreset | null, name: string, spec: BenchSpec): Promise<void> {
    const saved = editing
      ? await api.bench.updatePreset(editing.id, name, spec)
      : await api.bench.createPreset(name, spec);
    await this.loadBenchPresets();
    this.chosenPresetId = saved.id;
  }

  async removePreset(preset: BenchPreset): Promise<void> {
    await api.bench.removePreset(preset.id);
    await this.loadBenchPresets();
  }

  /** Streams at once with a settings preset on top of the saved settings. Null when unknown. */
  slotsWith(presetId: string | null): number | null {
    const preset = this.presets.find((p) => p.id === presetId);
    const value = preset?.settings.XEN_SLOTS ?? this.saved.XEN_SLOTS;
    return value === undefined ? this.slotsDefault : Number(value) || null;
  }

  readonly quick = $derived.by(() => this.benchPresets.find((p) => p.source === 'builtin') ?? null);

  /** Starts with the newest pair that compares fairly. */
  private fill(): void {
    const first = this.runs.find((r) => r.id === this.picked[0]) ?? this.runs[0];
    if (!first) return;
    const mate = this.runs.find((r) => r.id !== first.id && compare(r, first).fair);
    this.picked = mate ? [first.id, mate.id] : [first.id];
  }

  toggle(id: number): void {
    this.picked = this.picked.includes(id) ? this.picked.filter((x) => x !== id) : [...this.picked, id];
    this.against = 1;
  }

  private async act(title: string, fn: () => Promise<void>): Promise<void> {
    this.busy = true;
    this.notice = null;
    try {
      await fn();
    } catch (e) {
      this.notice = { level: 'error', title, text: errorText(e) };
    } finally {
      this.busy = false;
    }
  }

  start(presetId: string | null, benchPresetId: string): Promise<void> {
    return this.act('Benchmark not started', async () => {
      if (!this.modelId) return;
      const { run_id } = await api.bench.start({
        model_id: this.modelId,
        preset_id: presetId,
        bench_preset_id: benchPresetId,
      });
      this.notice = {
        level: 'ok',
        title: `Run ${run_id} started`,
        text: 'It appears in the list when it finishes, with the settings it ran with.',
      };
    });
  }

  cancel(runId: number): Promise<void> {
    return this.act('Not cancelled', () => api.bench.cancel(runId));
  }

  importFile(file: File): Promise<void> {
    return this.act('Not imported', async () => {
      let content: unknown;
      try {
        content = JSON.parse(await file.text());
      } catch {
        this.notice = {
          level: 'error',
          title: `${file.name} is not valid JSON`,
          text: 'Nothing was imported. Choose a results.json.',
        };
        return;
      }
      const run = await api.bench.importFile(file.name, content);
      if (this.modelId === run.model.id) await this.load(run.model.id, []);
      this.notice = {
        level: 'ok',
        title: `Imported ${file.name}`,
        text:
          run.model.id === this.modelId
            ? `Listed as run ${run.id}.`
            : `It is for ${run.model.id}, so it is listed there.`,
      };
    });
  }

  /** The preset that holds a run's settings, made when there is none yet. */
  private async presetOf(run: BenchRun): Promise<Preset> {
    const found = this.presets.find((p) => p.run_id === run.id && p.source === 'bench');
    if (found) return found;
    return api.presets.create(
      run.model.id,
      {
        format: 'xenithium.preset/1',
        name: run.name.startsWith('Run ') ? run.name : `Run ${run.id} · ${run.name}`,
        model: run.model,
        machine: { cards: run.machine.cards, gpu: run.machine.gpu },
        engine: run.engine,
        settings: run.settings,
        results: {
          corpus: run.corpus.name,
          run_id: run.id,
          tokens_per_step: run.results.tokens_per_step,
          streams: run.results.streams.flatMap(({ streams, all_tok_s }) =>
            all_tok_s === null ? [] : [{ streams, all_tok_s }],
          ),
        },
      },
      false,
    );
  }

  /** Opens the preset manager's checks: nothing changes before Apply there. */
  applySettings(run: BenchRun): Promise<void> {
    return this.act('Settings not opened', async () => {
      const p = await this.presetOf(run);
      this.app.router.go('presets', run.model.id, { id: p.id });
    });
  }

  saveAsPreset(run: BenchRun): Promise<void> {
    return this.act('Preset not saved', async () => {
      const had = this.presets.some((p) => p.run_id === run.id && p.source === 'bench');
      const p = await this.presetOf(run);
      this.presets = await api.presets.list(run.model.id);
      this.notice = {
        level: 'ok',
        title: had ? `"${p.name}" is already a preset` : `Saved as preset "${p.name}"`,
        text: "It keeps the run's settings and results. Find it on Presets.",
      };
    });
  }
}
