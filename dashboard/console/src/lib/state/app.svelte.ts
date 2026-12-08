/** State every screen shares: the server, the machine, alerts, power and the live ticks. */
import { createContext } from 'svelte';
import * as api from '../api/console.ts';
import * as engine from '../api/engine.ts';
import { ApiError, onUnauthorized } from '../api/http.ts';
import { connect, type SseHandle } from '../api/sse.ts';
import type {
  Activity,
  BenchProgress,
  ConsoleAlert,
  EngineAlert,
  EngineStateEvent,
  EngineStatus,
  EngineTick,
  HistoryPoint,
  LabProgress,
  LogLine,
  Machine,
  Model,
  PowerNow,
  RequestRecord,
  ServerInfo,
} from '../api/types.ts';
import { fromConsole, fromEngine, order, type AlertView } from './alerts.ts';
import { CoalescedTask } from './coalesce.ts';
import { ConfigureDraft } from './draft.svelte.ts';
import { backfill, mergeTicks, push, rateOver, WINDOW_MS } from './history.ts';
import { Router } from './router.svelte.ts';

export const [getApp, setApp] = createContext<AppState>();

export type StatusLevel = 'ok' | 'warning' | 'error' | 'neutral';

/** Charts and tiles redraw at most this often: every engine tick (the relay asks for one per 500 ms). */
const REDRAW_MS = 500;
/** After the engine's stream (re)connects, its snapshot is fetched at most this often: an engine that keeps ending
 * its stream costs three requests per this interval, not a storm. */
const ENGINE_RELOAD_MS = 5000;
/** Ticks kept for the headline rates: RATE_WINDOW_MS at the shortest tick the engine sends (250 ms), and some. */
const RECENT_TICKS = 32;

export class AppState {
  readonly router = new Router();
  readonly draft = new ConfigureDraft();

  machine = $state.raw<Machine | null>(null);
  models = $state.raw<Model[]>([]);
  server = $state.raw<ServerInfo | null>(null);
  status = $state.raw<EngineStatus | null>(null);
  power = $state.raw<PowerNow | null>(null);
  tick = $state.raw<EngineTick | null>(null);
  /** The newest ticks, enough to cover RATE_WINDOW_MS: what the headline rates average over */
  private recentTicks = $state.raw<EngineTick[]>([]);
  /** Tokens per second of all streams over the last RATE_WINDOW_MS, weighted by the time each tick covers */
  readonly genTokS = $derived(rateOver(this.recentTicks));
  history = $state.raw<HistoryPoint[]>([]);
  requests = $state.raw<RequestRecord[]>([]);
  activity = $state.raw<Activity[]>([]);
  bench = $state.raw<BenchProgress | null>(null);
  lab = $state.raw<LabProgress | null>(null);
  /** The last lines of the log, newest last */
  log = $state.raw<LogLine[]>([]);
  settingsVersion = $state.raw<{ model_id: string; version: number } | null>(null);

  /** The console backend answers */
  connected = $state(true);
  needsToken = $state(false);
  searchOpen = $state(false);

  private engineAlerts = $state.raw<AlertView[]>([]);
  private consoleAlerts = $state.raw<AlertView[]>([]);
  readonly alerts = $derived(order([...this.engineAlerts, ...this.consoleAlerts]));

  /** Server time minus this computer's, so "now" and durations do not depend on the browser's clock */
  private offsetMs = $state(0);

  private pending: EngineTick[] = [];
  private lastRedraw = 0;
  private scheduled = false;
  private stream: SseHandle | null = null;
  private readonly engineLoad = new CoalescedTask(() => this.loadEngine(), ENGINE_RELOAD_MS);

  readonly modelId = $derived(
    this.server?.model_id ?? this.models.find((m) => m.servable)?.id ?? this.models[0]?.id ?? null,
  );
  readonly model = $derived(this.models.find((m) => m.id === this.modelId) ?? null);
  readonly live = $derived(this.server?.state === 'serving' || this.server?.state === 'draining');
  /** The name the running server answers to (its settings may serve the model under another name than its folder's) */
  readonly servedName = $derived((this.live ? this.status?.model?.id : null) ?? this.modelId);
  readonly cards = $derived(
    this.status && this.live
      ? this.status.cards
      : (this.machine?.cards.slice(0, this.model?.cards ?? 4) ?? []),
  );

  /** The saved preset's label, plus the edits not saved yet: "Balanced + 1 change" */
  readonly preset = $derived.by(() => {
    const p = this.server?.preset;
    if (!p) return null;
    const edits = this.draft.modelId === this.modelId ? this.draft.count : 0;
    if (edits === 0) return p;
    const m = /^(.*) \+ (\d+) changes?$/.exec(p.label);
    const n = edits + Number(m?.[2] ?? 0);
    return {
      ...p,
      label: `${m?.[1] ?? p.label} + ${n} change${n === 1 ? '' : 's'}`,
      exact: this.draft.exact,
    };
  });

  readonly badge = $derived.by((): { level: StatusLevel; icon: string; text: string } => {
    if (!this.connected) return { level: 'error', icon: '×', text: 'No connection' };
    switch (this.server?.state) {
      case undefined:
        return { level: 'neutral', icon: '…', text: 'Connecting' };
      case 'serving':
        return this.server.restart_pending
          ? { level: 'warning', icon: '!', text: 'Restart pending' }
          : { level: 'ok', icon: '✓', text: 'Serving' };
      case 'stopped':
        return { level: 'error', icon: '×', text: 'Stopped' };
      case 'loading':
        return { level: 'neutral', icon: '↻', text: 'Loading…' };
      case 'warming':
        return { level: 'neutral', icon: '↻', text: 'Warming up…' };
      case 'stopping':
        return { level: 'neutral', icon: '↻', text: 'Stopping…' };
      case 'draining':
      case 'restarting':
        return { level: 'neutral', icon: '↻', text: 'Restarting…' };
    }
  });

  /** Server time, in ms. */
  now(): number {
    return Date.now() + this.offsetMs;
  }

  /* ---------- lifecycle ---------- */

  start(): () => void {
    onUnauthorized(() => (this.needsToken = true));
    void this.load();
    this.stream = connect({
      url: '/api/events',
      onStatus: (s) => {
        if (s === 'open') {
          if (!this.connected) void this.load();
          this.connected = true;
        } else if (s === 'closed') void this.checkConnection();
      },
      on: {
        server: (d) => this.onServer(d as ServerInfo),
        power: (d) => this.onPower(d as PowerNow),
        alert: (d) => this.onConsoleAlert(d as ConsoleAlert),
        activity: (d) => (this.activity = [d as Activity, ...this.activity].slice(0, 50)),
        log: (d) => (this.log = [...this.log, d as LogLine].slice(-1000)),
        bench: (d) => (this.bench = d as BenchProgress),
        lab: (d) => (this.lab = d as LabProgress),
        settings: (d) => (this.settingsVersion = d as { model_id: string; version: number }),
        // The engine's own stream, relayed by the backend: one connection per tab, one client for the engine.
        'engine.reset': (d) => this.onEngineReset(d as { connected: boolean }),
        'engine.tick': (d) => this.onTick(d as EngineTick),
        'engine.state': (d) => this.onState(d as EngineStateEvent),
        'engine.alert': (d) => this.onEngineAlert(d as EngineAlert),
        'engine.request': (d) => this.onRequest(d as RequestRecord),
      },
    });
    return () => {
      this.stream?.close();
      this.engineLoad.cancel();
    };
  }

  async signIn(token: string): Promise<void> {
    await api.signIn(token);
    this.needsToken = false;
    await this.load();
    this.stream?.retry();
  }

  /** What the streams do not carry. */
  private async load(): Promise<void> {
    try {
      const [machine, models, server, activity] = await Promise.all([
        api.machine(),
        api.models(),
        api.server.get(),
        api.activity(),
      ]);
      this.machine = machine;
      this.models = models;
      this.activity = activity;
      this.server = server;
      this.connected = true;
      this.log = await api.logs();
    } catch (e) {
      if (e instanceof ApiError && e.status === 0) this.connected = false;
    }
  }

  private async loadEngine(): Promise<void> {
    const since = this.now() - WINDOW_MS;
    const [status, points, requests] = await Promise.allSettled([
      engine.status(),
      api.history(since),
      engine.requests(since),
    ]);
    if (status.status === 'fulfilled') this.status = status.value;
    if (points.status === 'fulfilled') this.history = backfill(points.value, this.history);
    if (requests.status === 'fulfilled') this.requests = requests.value;
  }

  private async checkConnection(): Promise<void> {
    if (document.visibilityState === 'hidden') return;
    try {
      await api.server.get();
      this.connected = true;
    } catch (e) {
      this.connected = !(e instanceof ApiError && e.status === 0);
    }
  }

  /* ---------- events ---------- */

  private sync(t_ms: number): void {
    const off = t_ms - Date.now();
    // Below a second it is the network, not the clock.
    if (Math.abs(off - this.offsetMs) > 1000) this.offsetMs = off;
  }

  private onServer(s: ServerInfo): void {
    const before = this.server?.state;
    this.server = s;
    if (s.state !== before && (s.state === 'stopped' || s.state === 'loading' || s.state === 'restarting')) {
      this.tick = null;
      this.recentTicks = [];
      this.pending = [];
      this.engineAlerts = [];
      this.history = [];
      this.requests = [];
    }
  }

  /** The backend's connection to the engine started or ended: what it told before no longer holds. */
  private onEngineReset(e: { connected: boolean }): void {
    this.tick = null;
    this.recentTicks = [];
    this.pending = [];
    this.engineAlerts = [];
    if (e.connected) this.engineLoad.request();
  }

  private onPower(p: PowerNow): void {
    this.sync(p.t_ms);
    this.power = p;
  }

  private onState(e: EngineStateEvent): void {
    if (this.status) this.status = { ...this.status, state: e.state };
  }

  private onConsoleAlert(a: ConsoleAlert): void {
    const v = fromConsole(a);
    const rest = this.consoleAlerts.filter((x) => x.id !== v.id);
    this.consoleAlerts = a.active ? [...rest, v] : rest;
  }

  private onEngineAlert(a: EngineAlert): void {
    const v = fromEngine(a);
    const rest = this.engineAlerts.filter((x) => x.id !== v.id);
    this.engineAlerts = a.active ? [...rest, v] : rest;
  }

  private onRequest(r: RequestRecord): void {
    const start = r.finished_at_ms - WINDOW_MS;
    this.requests = [...this.requests.filter((x) => x.finished_at_ms >= start), r].slice(-1000);
  }

  /** Buffers ticks and redraws at most once per REDRAW_MS, on an animation frame. */
  private onTick(t: EngineTick): void {
    this.sync(t.t_ms);
    this.pending.push(t);
    if (this.scheduled) return;
    this.scheduled = true;
    const wait = Math.max(0, this.lastRedraw + REDRAW_MS - performance.now());
    setTimeout(() => requestAnimationFrame(() => this.redraw()), wait);
  }

  private redraw(): void {
    this.scheduled = false;
    this.lastRedraw = performance.now();
    const ticks = this.pending;
    this.pending = [];
    const p = mergeTicks(ticks);
    if (!p) return;
    this.tick = ticks.at(-1) ?? this.tick;
    this.recentTicks = [...this.recentTicks, ...ticks].slice(-RECENT_TICKS);
    this.history = push(this.history, p);
  }
}
