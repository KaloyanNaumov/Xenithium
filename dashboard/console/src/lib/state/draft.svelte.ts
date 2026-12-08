/** The settings being edited in Configure. Kept here so moving between screens never loses an edit. */
import * as api from '../api/console.ts';
import { errorText } from '../api/http.ts';
import type { Catalogue, SavedSettings, SettingValues } from '../api/types.ts';
import { changes, equal, find, inexact, valueOf, type Change } from '../logic/settings.ts';

export class ConfigureDraft {
  modelId = $state<string | null>(null);
  catalogue = $state.raw<Catalogue | null>(null);
  saved = $state.raw<SavedSettings | null>(null);
  values = $state.raw<SettingValues>({});
  error = $state<string | null>(null);

  readonly changes = $derived.by((): Change[] =>
    this.catalogue && this.saved ? changes(this.catalogue, this.saved.values, this.values) : [],
  );
  readonly count = $derived(this.changes.length);
  readonly dirty = $derived(this.count > 0);
  readonly exact = $derived(this.catalogue ? inexact(this.catalogue, this.values).length === 0 : false);

  private loading: Promise<void> | null = null;

  /** Loads a model's settings, unless they are already here. Never carries values over from another model. */
  open(modelId: string): Promise<void> {
    if (this.modelId === modelId && (this.saved !== null || this.loading))
      return this.loading ?? Promise.resolve();
    this.modelId = modelId;
    this.saved = null;
    this.values = {};
    this.catalogue = null;
    return this.reload();
  }

  reload(): Promise<void> {
    const id = this.modelId;
    if (!id) return Promise.resolve();
    this.error = null;
    const p = Promise.all([api.catalogue(id), api.settings.get(id)])
      .then(([catalogue, saved]) => {
        if (this.modelId !== id) return;
        this.catalogue = catalogue;
        this.take(saved);
      })
      .catch((e: unknown) => {
        if (this.modelId === id) this.error = errorText(e);
      })
      .finally(() => {
        if (this.loading === p) this.loading = null;
      });
    this.loading = p;
    return p;
  }

  /** The file as it now is becomes the base, and the draft equals it. */
  take(saved: SavedSettings): void {
    this.saved = saved;
    this.values = { ...saved.values };
  }

  /** The file changed elsewhere: the base moves, the edits stay. */
  rebase(saved: SavedSettings): void {
    const edits = this.changes;
    this.saved = saved;
    const next = { ...saved.values };
    for (const c of edits) next[c.key] = c.to;
    this.values = next;
  }

  set(key: string, value: string): void {
    const def = this.catalogue ? find(this.catalogue, key) : undefined;
    const next = { ...this.values };
    const inFile = this.saved?.values[key] !== undefined;
    // A value back at its default needs no line in the file, unless the file already has one.
    if (def && !inFile && equal(def, value, def.default)) delete next[key];
    else next[key] = value;
    this.values = next;
  }

  get(key: string): string {
    const def = this.catalogue ? find(this.catalogue, key) : undefined;
    return def ? valueOf(def, this.values) : '';
  }

  discard(): void {
    if (this.saved) this.values = { ...this.saved.values };
  }
}
