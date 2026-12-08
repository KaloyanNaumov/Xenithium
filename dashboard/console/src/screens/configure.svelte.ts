/** Configure's own data: which setting is selected, which category cards are open, and the memory plans for the draft. */
import { SvelteSet } from 'svelte/reactivity';
import * as api from '../lib/api/console.ts';
import * as engine from '../lib/api/engine.ts';
import { ApiError, errorText, isAbort } from '../lib/api/http.ts';
import type { EngineConfig, Plan, SettingDef } from '../lib/api/types.ts';
import { equal, find, invalid, matches, problems, valueOf, type Problem } from '../lib/logic/settings.ts';
import type { AppState } from '../lib/state/app.svelte.ts';

/** The plan re-runs after this much rest, off the main thread: the backend runs it. */
const REST_MS = 250;

export class ConfigureState {
  readonly app: AppState;
  selected = $state('XEN_KV_POOL_TOKENS');
  query = $state('');
  /** Category cards that also list the settings this model does not read */
  readonly openGroups = new SvelteSet<string>();
  /** Category cards whose rows are shown: all start folded, a click, a link or a search opens one */
  readonly expandedGroups = new SvelteSet<string>();
  /** The categories this model reads nothing of are shown as cards, not one line */
  unreadGroupsShown = $state(false);

  plan = $state.raw<Plan | null>(null);
  savedPlan = $state.raw<Plan | null>(null);
  /** One plan per value of the selected setting */
  variants = $state.raw<{ key: string; rows: { value: string; plan: Plan }[] } | null>(null);
  planning = $state(false);
  planError = $state<string | null>(null);
  running = $state.raw<EngineConfig | null>(null);

  notice = $state.raw<{ level: 'ok' | 'error'; title: string; text: string } | null>(null);
  busy = $state(false);
  stale = $state(false);

  private timer: ReturnType<typeof setTimeout> | null = null;
  private abort: AbortController | null = null;
  private savedFor = '';

  constructor(app: AppState) {
    this.app = app;
  }

  get draft() {
    return this.app.draft;
  }

  readonly def = $derived.by((): SettingDef | null => {
    const c = this.draft.catalogue;
    return c ? (find(c, this.selected) ?? c.settings[0] ?? null) : null;
  });

  /** Why the engine cannot serve the open model, or null. Such a model is not planned and not launched. */
  readonly unservable = $derived.by((): string | null => {
    const model = this.app.models.find((m) => m.id === this.draft.modelId);
    return model && !model.servable ? (model.reason ?? 'the engine cannot serve its architecture') : null;
  });

  readonly problems = $derived.by((): Problem[] =>
    this.draft.catalogue ? problems(this.draft.catalogue, this.draft.values, this.plan) : [],
  );
  readonly errors = $derived(this.problems.filter((p) => p.level === 'error'));
  readonly invalid = $derived(this.problems.filter((p) => p.source === 'value'));

  problemOf(key: string): Problem | undefined {
    return this.problems.find((p) => p.setting === key);
  }

  /** Selects a setting and makes its row visible: its card lists the settings this model does not read when it is one
   * of them, and a search that hides it is cleared. */
  reveal(key: string): void {
    this.selected = key;
    const c = this.draft.catalogue;
    const d = c ? find(c, key) : undefined;
    if (!c || !d) return;
    this.expandedGroups.add(d.group);
    if (!d.relevant) {
      this.openGroups.add(d.group);
      if (!c.settings.some((s) => s.group === d.group && s.relevant)) this.unreadGroupsShown = true;
    }
    if (!matches(d, this.query)) this.query = '';
  }

  /** What the running server uses for this setting, when it differs from the file. */
  runningValue(def: SettingDef): string | null {
    const c = this.running;
    const saved = this.draft.saved;
    if (!c || !saved || !this.app.live || c.model.id !== this.draft.modelId) return null;
    const value = c.settings.find((s) => s.key === def.key)?.value;
    return value != null && !equal(def, value, valueOf(def, saved.values)) ? value : null;
  }

  async loadRunning(): Promise<void> {
    try {
      this.running = await engine.config();
    } catch {
      this.running = null; // stopped, or an engine without the endpoint
    }
  }

  /** The values to compare in the table: the catalogue's, plus the current and the saved one. */
  tableValues(def: SettingDef): string[] {
    const out: string[] = [];
    const add = (v: string) => {
      if (!out.some((x) => equal(def, x, v))) out.push(v);
    };
    for (const v of def.values) add(v);
    add(this.draft.get(def.key));
    if (this.draft.saved) add(valueOf(def, this.draft.saved.values));
    if (def.type !== 'int' && def.type !== 'float') return out;
    // Words first ("off"), then numbers in order, without what this model cannot take.
    const rank = (v: string) => (Number.isFinite(Number(v)) ? Number(v) : -1);
    return out.filter((v) => invalid(def, v) === null).sort((a, b) => rank(a) - rank(b));
  }

  /** Called whenever the draft or the selection changes. The old plan stays visible meanwhile. */
  schedule(): void {
    this.planning = true;
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = setTimeout(() => void this.run(), REST_MS);
  }

  dispose(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.abort?.abort();
  }

  private async run(): Promise<void> {
    const { modelId, saved, values } = this.draft;
    const def = this.def;
    if (this.unservable) {
      this.plan = null;
      this.savedPlan = null;
      this.variants = null;
      this.planError = null;
    }
    if (!modelId || !saved || this.invalid.length > 0 || this.unservable) {
      this.planning = false;
      return;
    }
    this.abort?.abort();
    const abort = new AbortController();
    this.abort = abort;
    try {
      const wantSaved = `${modelId}:${saved.version}`;
      const variants =
        def?.in_plan && def.relevant ? { key: def.key, values: this.tableValues(def) } : undefined;
      const [now, base] = await Promise.all([
        api.plan({ model_id: modelId, values, ...(variants ? { variants } : {}) }, abort.signal),
        this.savedFor === wantSaved
          ? null
          : api.plan({ model_id: modelId, values: saved.values }, abort.signal),
      ]);
      if (abort.signal.aborted) return;
      this.plan = now.plan;
      this.variants = variants ? { key: variants.key, rows: now.variants } : null;
      if (base) {
        this.savedPlan = base.plan;
        this.savedFor = wantSaved;
      }
      this.planError = null;
      this.planning = false;
    } catch (e) {
      if (isAbort(e) || abort.signal.aborted) return;
      this.planError = errorText(e);
      this.planning = false;
    }
  }

  /* ---------- actions ---------- */

  private async act(fn: () => Promise<void>): Promise<boolean> {
    this.busy = true;
    this.notice = null;
    try {
      await fn();
      return true;
    } catch (e) {
      if (e instanceof ApiError && e.code === 'stale_version') this.stale = true;
      this.notice = { level: 'error', title: 'Not saved', text: errorText(e) };
      return false;
    } finally {
      this.busy = false;
    }
  }

  save(): Promise<boolean> {
    return this.act(async () => {
      const { modelId, saved, values } = this.draft;
      if (!modelId || !saved) return;
      const n = this.draft.count;
      const next = await api.settings.save(modelId, saved.version, values);
      this.draft.take(next);
      this.stale = false;
      this.notice = {
        level: 'ok',
        title: `Saved ${n} change${n === 1 ? '' : 's'} to ${next.file}`,
        text: this.app.live
          ? 'The server keeps running with the old settings until it restarts.'
          : 'They take effect at the next launch.',
      };
    });
  }

  async saveAndStart(): Promise<void> {
    if (this.draft.dirty && !(await this.save())) return;
    const id = this.draft.modelId;
    if (!id) return;
    const restart = this.app.live && this.app.server?.model_id === id;
    const ok = await this.act(() => (restart ? api.server.restart() : api.server.launch(id)));
    if (ok) this.app.router.go('serve');
  }

  /** The file changed on disk: take it, and put the edits back on top. */
  async reloadKeepingEdits(): Promise<void> {
    await this.act(async () => {
      const id = this.draft.modelId;
      if (!id) return;
      this.draft.rebase(await api.settings.get(id));
      this.stale = false;
    });
  }

  async saveAsPreset(name: string): Promise<string | null> {
    const { modelId, values } = this.draft;
    const machine = this.app.machine;
    const model = this.app.models.find((m) => m.id === modelId);
    if (!modelId) return 'Choose a model first.';
    try {
      const gpu = machine?.cards[0];
      await api.presets.create(
        modelId,
        {
          format: 'xenithium.preset/1',
          name,
          model: { id: modelId, arch: model?.arch ?? null, weights_id: model?.weights_id ?? null },
          machine: gpu
            ? {
                cards: model?.cards ?? machine.cards.length,
                gpu: gpu.name.replace(/^Intel /, ''),
                vram_gib: gpu.vram_gib,
              }
            : null,
          engine: machine?.engine ?? null,
          settings: values,
        },
        // Saved settings that equal the preset make it the active one.
        !this.draft.dirty,
      );
      this.notice = {
        level: 'ok',
        title: `Saved as preset "${name}"`,
        text: this.draft.dirty
          ? 'Your changes are still unsaved in the settings file.'
          : 'It is now the active preset.',
      };
      return null;
    } catch (e) {
      return errorText(e);
    }
  }
}
