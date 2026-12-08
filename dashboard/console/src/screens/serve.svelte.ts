/** Serve's own data: the usual band, drafter and prefix cache facts, the settings the server runs with. */
import * as api from '../lib/api/console.ts';
import * as engine from '../lib/api/engine.ts';
import { errorText } from '../lib/api/http.ts';
import type { Bands, EngineConfig, EngineStats } from '../lib/api/types.ts';
import * as f from '../lib/format/format.ts';
import { cachedShare, percentile } from '../lib/logic/cost.ts';
import type { AppState } from '../lib/state/app.svelte.ts';
import { loopShares, WINDOW_MS } from '../lib/state/history.ts';

export class ServeState {
  readonly app: AppState;
  bands = $state.raw<Bands | null>(null);
  stats = $state.raw<EngineStats | null>(null);
  config = $state.raw<EngineConfig | null>(null);
  error = $state<string | null>(null);
  busy = $state(false);

  constructor(app: AppState) {
    this.app = app;
  }

  /** Loads what changes only with a launch. */
  async load(modelId: string): Promise<void> {
    const [bands, stats, config] = await Promise.allSettled([
      api.bands(modelId),
      engine.stats(),
      engine.config(),
    ]);
    this.bands = bands.status === 'fulfilled' ? bands.value : null;
    this.stats = stats.status === 'fulfilled' ? stats.value : null;
    this.config = config.status === 'fulfilled' ? config.value : null;
  }

  async act(fn: () => Promise<void>): Promise<void> {
    this.busy = true;
    this.error = null;
    try {
      await fn();
    } catch (e) {
      this.error = errorText(e);
    } finally {
      this.busy = false;
    }
  }

  readonly running = $derived.by(() => {
    const slots = this.app.tick?.slots ?? [];
    return slots.filter((s) => s.state !== 'free');
  });
  readonly waiting = $derived.by(() => this.app.tick?.queue.waiting ?? 0);
  readonly slotCount = $derived.by(() => this.app.status?.slots ?? 0);

  readonly ratio = $derived.by(() => {
    const t = this.app.tick;
    return t?.step_ms && t.decode_floor_ms ? t.step_ms.p50 / t.decode_floor_ms : null;
  });

  /** The band for this many streams, or the nearest stream count that was benchmarked. */
  readonly band = $derived.by(() => {
    const n = this.running.length;
    const bands = this.bands?.bands ?? [];
    return bands.reduce<(typeof bands)[number] | null>(
      (best, b) => (best === null || Math.abs(b.streams - n) < Math.abs(best.streams - n) ? b : best),
      null,
    );
  });

  readonly bandState = $derived.by((): 'usual' | 'above' | 'below' | null => {
    if (this.ratio === null || !this.band) return null;
    if (this.ratio > this.band.high_ratio) return 'above';
    return this.ratio < this.band.low_ratio ? 'below' : 'usual';
  });

  private readonly recent = $derived.by(() => {
    const last = this.app.tick?.t_ms ?? this.app.requests.at(-1)?.finished_at_ms ?? 0;
    return this.app.requests.filter((r) => r.finished_at_ms >= last - WINDOW_MS);
  });
  readonly ttftP95 = $derived(
    percentile(
      this.recent.map((r) => r.ttft_ms),
      0.95,
    ),
  );
  readonly ttftP50 = $derived(
    percentile(
      this.recent.map((r) => r.ttft_ms),
      0.5,
    ),
  );
  readonly queueP95 = $derived(
    percentile(
      this.recent.map((r) => r.queue_ms),
      0.95,
    ),
  );
  readonly readP95 = $derived(
    percentile(
      this.recent.map((r) => r.ttft_ms - r.queue_ms),
      0.95,
    ),
  );
  readonly cacheShare = $derived(
    cachedShare(
      this.recent.reduce((s, r) => s + r.prompt_tokens, 0),
      this.recent.reduce((s, r) => s + r.cached_tokens, 0),
    ),
  );
  readonly loop = $derived.by(() => loopShares(this.app.history));

  setting(key: string): string | null {
    return this.config?.settings.find((s) => s.key === key)?.resolved ?? null;
  }

  readonly drafterText = $derived.by(() => {
    const tps = this.app.tick?.tokens_per_step ?? null;
    const spec = this.stats?.spec;
    const accepted = tps === null ? null : `accepted ${f.fixed(Math.max(0, tps - 1), 2)} drafts`;
    const name = spec?.drafter ? `${spec.drafter}${spec.depth ? ` depth ${spec.depth}` : ''}` : null;
    return [name, accepted].filter(Boolean).join(', ') || null;
  });
}
