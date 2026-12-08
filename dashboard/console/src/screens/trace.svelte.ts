/**
 * The request trace's state: one traced request from the request trace, the step being looked at, and how it is played.
 * Both views read it, so switching between them never loses the place.
 */
import * as engine from '../lib/api/engine.ts';
import { ApiError, errorText, isAbort } from '../lib/api/http.ts';
import type {
  Device,
  ModelShape,
  TraceDone,
  TraceLevel,
  TraceRequest,
  TraceStep,
  TraceStepDetail,
  TraceTokens,
} from '../lib/api/types.ts';
import {
  contextAt,
  layerAt,
  moveAt,
  nearestLayer,
  PLAY_S,
  STOPS,
  type Move,
  type StopId,
} from '../lib/logic/trace.ts';
import type { AppState } from '../lib/state/app.svelte.ts';

export const EXAMPLES = [
  "Why doesn't a bigger KV pool slow down decode?",
  'Write a one-line slogan for a fast server',
  'Write a haiku about GPU cores',
];

/** calm, quick, or no motion */
export type Speed = 1 | 0.45 | 0;
export type View = 'guided' | 'full';
export type Maths = 'emb' | 'mm' | 'att' | 'exp' | 'prob';

/** The full picture's parts, in the order a step runs them */
export type Stage =
  | 'tok'
  | 'emb'
  | 'pre'
  | 'n1'
  | 'qkv'
  | 'kvw'
  | 'att'
  | 'o'
  | 'x1'
  | 'n2'
  | 'rt'
  | 'ff'
  | 'x2'
  | 'post'
  | 'lm'
  | 'pr'
  | 'ver';

export const STAGE_WEIGHT: Record<Stage, number> = {
  tok: 0.5,
  emb: 0.6,
  pre: 0.8,
  n1: 0.35,
  qkv: 1,
  kvw: 0.6,
  att: 1.2,
  o: 0.7,
  x1: 0.5,
  n2: 0.35,
  rt: 0.7,
  ff: 1.2,
  x2: 0.5,
  post: 0.8,
  lm: 0.8,
  pr: 1,
  ver: 0.8,
};
const STAGES = Object.keys(STAGE_WEIGHT) as Stage[];
const TOTAL_WEIGHT = STAGES.reduce((a, s) => a + STAGE_WEIGHT[s], 0);
/** Where each stage starts and ends on the full picture's 0..1 timeline */
export const STAGE_SPAN = (() => {
  let acc = 0;
  const out = {} as Record<Stage, [number, number]>;
  for (const s of STAGES) {
    const a = acc / TOTAL_WEIGHT;
    acc += STAGE_WEIGHT[s];
    out[s] = [a, acc / TOTAL_WEIGHT];
  }
  return out;
})();
export const stageAt = (t: number): Stage =>
  STAGES.find((s) => t >= STAGE_SPAN[s][0] && t < STAGE_SPAN[s][1]) ?? 'ver';
/** Seconds the full picture takes to replay one step at calm speed */
const FULL_S = 14;

export type Problem =
  | { kind: 'off' }
  | { kind: 'stopped' }
  | { kind: 'forbidden'; text: string }
  | { kind: 'missing'; text: string }
  | { kind: 'failed'; text: string };

export class TraceState {
  readonly app: AppState;

  // what to trace
  prompt = $state(EXAMPLES[0]!);
  level = $state<TraceLevel>('full');

  // how to show it
  view = $state<View>('guided');
  detailed = $state(false);
  speed = $state<Speed>(1);
  temperature = $state(0.7);
  cut = $state<'p' | 'k'>('p');
  cutValue = $state(0.95);
  focus = $state(false);

  // the trace, as the request trace sends it
  devices = $state.raw<Device[] | null>(null);
  shape = $state.raw<ModelShape | null>(null);
  request = $state.raw<TraceRequest | null>(null);
  tokens = $state.raw<TraceTokens | null>(null);
  steps = $state.raw<TraceStep[]>([]);
  done = $state.raw<TraceDone | null>(null);
  problem = $state.raw<Problem | null>(null);
  starting = $state(false);
  /** The prompt the current trace was made from */
  traced = $state<string | null>(null);
  /** The level the server ran at was lower than the one asked for */
  capped = $state(false);
  cappedSeen = $state(false);

  /** How many steps have been generated on screen, and which one is looked at (0-based) */
  shown = $state(0);
  cur = $state(0);
  details = $state.raw<Record<number, TraceStepDetail>>({});
  detailError = $state<string | null>(null);

  // guided playback
  si = $state(0);
  p = $state(1);
  playing = $state(false);
  move = $state<Move | null>(null);
  pinLayer = $state<number | null>(null);

  // full picture
  t = $state(1);
  fPlaying = $state(false);
  frozen = $state(false);
  layer = $state(24);
  head = $state(3);
  row = $state(-1);
  maths = $state<Maths | null>(null);
  mmStage = $state<'qkv' | 'o' | 'lm'>('qkv');

  /** Keep writing until the reply ends */
  auto = $state(false);

  private abort: AbortController | null = null;
  private waitingForStep = false;
  private frame = 0;
  private t0 = 0;
  private pause: ReturnType<typeof setTimeout> | null = null;
  private readonly reduce =
    typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

  constructor(app: AppState) {
    this.app = app;
  }

  /* ---------- derived ---------- */

  readonly step = $derived(this.steps[this.cur] ?? null);
  readonly detail = $derived(this.step ? (this.details[this.step.step] ?? null) : null);
  readonly stop = $derived(STOPS[this.si]!);
  readonly still = $derived(this.speed === 0 || this.reduce);
  /** Steps that have run on the server, generated on screen or not */
  readonly finished = $derived(this.done !== null && this.shown >= this.steps.length);
  readonly canGenerate = $derived(!this.starting && !this.finished && this.problem === null);
  /** The move of a layer the "think" stop shows now */
  readonly moveNow = $derived<Move>(this.move ?? moveAt(this.p));
  readonly layerNow = $derived.by(() => {
    if (!this.shape) return 1;
    return this.pinLayer ?? layerAt(this.p, this.shape.layers.length);
  });
  /** The rows the engine scored this step */
  readonly scored = $derived(this.detail?.scores.map((s) => s.row) ?? []);
  /** The row the guided view follows: the newest word, or the prompt's last token */
  readonly focusRow = $derived(this.step && this.step.phase !== 'decode' ? this.step.rows.length - 1 : 0);
  /** Text at every position the step can see, cached ones null */
  readonly context = $derived(this.tokens ? contextAt(this.tokens, this.steps, this.cur) : []);
  /** Reply tokens after the step looked at */
  readonly replyCount = $derived(this.steps.slice(0, this.cur + 1).reduce((a, s) => a + s.out.length, 0));
  readonly stage = $derived(stageAt(this.t));
  /** How much slower than the cards the screen plays */
  readonly slower = $derived.by(() => {
    const s = this.step;
    if (!s || s.step_ms <= 0) return null;
    const seconds = this.view === 'guided' ? PLAY_S : FULL_S;
    return (seconds * 1000) / s.step_ms / Math.max(0.45, this.speed || 1);
  });

  /* ---------- the request ---------- */

  /** Generates the next words: a new trace when the prompt changed, else the next recorded step. */
  async generate(keepAuto = false): Promise<void> {
    if (!keepAuto) this.auto = false;
    if (this.starting) return;
    if (this.traced !== this.prompt.trim() || this.request === null) {
      await this.start();
      return;
    }
    this.reveal();
  }

  /** Writes the whole reply: every step played in turn, or all at once without motion. */
  async writeAll(): Promise<void> {
    if (this.traced !== this.prompt.trim() || this.request === null) await this.start();
    if (this.problem) return;
    if (this.still) {
      this.halt();
      await this.untilDone();
      this.shown = this.steps.length;
      this.cur = this.shown - 1;
      this.si = STOPS.length - 1;
      this.p = 1;
      this.t = 1;
      void this.fetchDetail();
      return;
    }
    this.auto = true;
    if (!this.playing && !this.fPlaying) this.reveal();
  }

  /** Opens a trace that already exists, such as a reply from Chat. */
  async open(id: string): Promise<void> {
    this.reset();
    this.starting = true;
    const abort = new AbortController();
    this.abort = abort;
    await this.loadMachine();
    this.opened = true;
    this.follow(id, abort.signal);
    this.reveal();
  }

  /** The trace was opened by its id: its prompt comes with it */
  private opened = false;

  async start(): Promise<void> {
    this.reset();
    const prompt = this.prompt.trim();
    if (prompt === '') return;
    if (!this.app.live) {
      this.problem = { kind: 'stopped' };
      return;
    }
    this.starting = true;
    const abort = new AbortController();
    this.abort = abort;
    try {
      await this.loadMachine();
      const { id, chunks } = await engine.tracedChat(
        {
          model: this.app.server?.model_id ?? '',
          messages: [{ role: 'user', content: prompt }],
          temperature: 0.7,
          top_p: 0.95,
          seed: 41,
          max_tokens: 512,
          stream: true,
          stream_options: { include_usage: true },
          chat_template_kwargs: { enable_thinking: false },
          xenithium: { trace: this.level },
        },
        abort.signal,
      );
      this.traced = prompt;
      if (id === null) {
        // No trace: the first chunk says why.
        const first = await chunks.next();
        const x = first.done ? undefined : first.value.xenithium;
        this.problem =
          x && 'trace_level' in x && x.trace_level === 'off'
            ? { kind: 'off' }
            : { kind: 'failed', text: 'The server answered without a trace. It may be older than tracing.' };
        void drain(chunks);
        this.starting = false;
        return;
      }
      void drain(chunks);
      this.follow(id, abort.signal);
      this.reveal();
    } catch (e) {
      if (isAbort(e)) return;
      this.problem = { kind: 'failed', text: errorText(e) };
      this.starting = false;
    }
  }

  private async loadMachine(): Promise<void> {
    const model = this.app.server?.model_id;
    if (!this.devices) this.devices = await engine.devices().catch(() => null);
    if (model && this.shape?.id !== model) this.shape = await engine.modelShape(model).catch(() => null);
  }

  private follow(id: string, signal: AbortSignal): void {
    void (async () => {
      try {
        for await (const e of engine.traceEvents(id, signal)) {
          if (e.event === 'request') {
            this.request = e.data as TraceRequest;
            this.capped = this.request.capped;
          } else if (e.event === 'tokens') {
            this.tokens = e.data as TraceTokens;
            if (this.opened) {
              this.prompt = this.tokens.prompt.map((t) => t.text).join('');
              this.traced = this.prompt.trim();
              this.opened = false;
            }
          } else if (e.event === 'step') {
            const s = e.data as TraceStep;
            if (!this.steps.some((x) => x.step === s.step)) this.steps = [...this.steps, s];
            if (this.waitingForStep) this.reveal();
          } else if (e.event === 'done') this.done = e.data as TraceDone;
        }
        this.starting = false;
      } catch (err) {
        if (isAbort(err)) return;
        this.starting = false;
        if (err instanceof ApiError && err.status === 403)
          this.problem = { kind: 'forbidden', text: err.message };
        else if (err instanceof ApiError && err.status === 404)
          this.problem = { kind: 'missing', text: err.message };
        else if (!this.done) this.problem = { kind: 'failed', text: errorText(err) };
      }
    })();
  }

  private async untilDone(): Promise<void> {
    while (!this.done && !this.problem && this.abort && !this.abort.signal.aborted)
      await new Promise((r) => setTimeout(r, 50));
  }

  /** Shows the next recorded step, or waits for it. */
  private reveal(): void {
    if (this.shown >= this.steps.length) {
      this.waitingForStep = !this.done;
      if (this.done) this.auto = false;
      return;
    }
    this.waitingForStep = false;
    this.starting = false;
    this.shown += 1;
    this.cur = this.shown - 1;
    void this.fetchDetail();
    this.playStep();
  }

  /** Loads the detail of the step looked at, once. */
  async fetchDetail(): Promise<void> {
    const s = this.step;
    const id = this.request?.id;
    if (!s || !id || this.details[s.step]) return;
    try {
      const d = await engine.traceStep(id, s.step);
      this.details = { ...this.details, [s.step]: d };
      this.detailError = null;
    } catch (e) {
      this.detailError = errorText(e);
    }
  }

  /** Looks at another generated step, without playing it. */
  goStep(i: number): void {
    if (i < 0 || i >= this.shown) return;
    this.halt();
    this.cur = i;
    this.p = 1;
    this.t = 1;
    this.frozen = false;
    this.maths = null;
    void this.fetchDetail();
  }

  /* ---------- playback ---------- */

  private playStep(): void {
    this.halt(true);
    this.maths = null;
    if (this.view === 'guided') {
      this.si = 0;
      this.move = null;
      this.pinLayer = null;
      this.play();
    } else this.replay();
  }

  play(): void {
    if (this.still) {
      this.p = 1;
      this.afterStop();
      return;
    }
    if (this.p >= 1) {
      this.p = 0;
      this.move = null;
      this.pinLayer = null;
    }
    this.playing = true;
    this.t0 = performance.now() - this.p * this.stop.dur * 1000 * this.speed;
    this.loop();
  }

  replay(): void {
    this.maths = null;
    this.frozen = false;
    if (this.still) {
      this.t = 1;
      this.afterStep();
      return;
    }
    this.t = 0;
    this.fPlaying = true;
    this.t0 = performance.now();
    this.loop();
  }

  togglePlay(): void {
    if (this.playing) {
      this.halt(true);
      return;
    }
    if (this.p >= 1 && this.si < STOPS.length - 1) this.goStop(this.si + 1, true);
    this.play();
  }

  /** Stops any motion; keepAuto when the next step should still follow. */
  halt(keepAuto = false): void {
    this.playing = false;
    this.fPlaying = false;
    if (!keepAuto) this.auto = false;
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = 0;
    if (this.pause) clearTimeout(this.pause);
    this.pause = null;
  }

  goStop(i: number, keepPlaying = false): void {
    if (!keepPlaying) this.halt();
    this.si = Math.max(0, Math.min(STOPS.length - 1, i));
    this.p = keepPlaying ? 0 : 1;
    this.move = !keepPlaying && this.stop.id === 'think' ? 'look' : null;
    this.pinLayer = null;
  }

  pickMove(m: Move): void {
    this.halt();
    this.p = 1;
    this.move = m;
  }

  pickLayer(l: number): void {
    if (!this.shape) return;
    this.halt();
    this.p = 1;
    this.pinLayer = l;
    this.move = this.shape.layers[l - 1]?.kind === 'attention' ? 'look' : 'notes';
  }

  private loop(): void {
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      const now = performance.now();
      if (this.playing) {
        this.p = Math.min(1, (now - this.t0) / (this.stop.dur * 1000 * this.speed));
        if (this.p >= 1) {
          this.playing = false;
          this.afterStop();
          return;
        }
      }
      if (this.fPlaying) {
        this.t = Math.min(1, (now - this.t0) / (FULL_S * 1000 * this.speed));
        if (this.t >= 1) {
          this.fPlaying = false;
          this.afterStep();
          return;
        }
      }
      if (this.playing || this.fPlaying) this.loop();
    });
  }

  /** A stop has played: on to the next, or to the next step when writing the whole reply. */
  private afterStop(): void {
    if (this.still) {
      if (this.auto) this.reveal();
      return;
    }
    if (this.si < STOPS.length - 1) {
      this.pause = setTimeout(() => {
        this.pause = null;
        this.si += 1;
        this.p = 0;
        this.move = null;
        this.pinLayer = null;
        this.playing = true;
        this.t0 = performance.now();
        this.loop();
      }, 500 * this.speed);
      return;
    }
    this.afterStep();
  }

  private afterStep(): void {
    if (this.auto && !this.finished)
      this.pause = setTimeout(
        () => {
          this.pause = null;
          if (this.auto) this.reveal();
        },
        700 * Math.max(0.3, this.speed),
      );
    else this.auto = false;
  }

  /** Capture at another level: the same request is traced again, and its reply is the same. */
  setLevel(l: TraceLevel): void {
    if (l === this.level && this.request?.level === l) return;
    this.level = l;
    if (!this.request) return;
    const at = this.cur;
    const si = this.si;
    const layer = this.layer;
    void this.start().then(async () => {
      // Come back to the step that was in view, once the new trace has it.
      this.halt();
      while (
        this.steps.length <= at &&
        !this.done &&
        !this.problem &&
        this.abort &&
        !this.abort.signal.aborted
      )
        await new Promise((r) => setTimeout(r, 50));
      if (this.problem || this.steps.length === 0) return;
      this.halt();
      this.shown = Math.min(this.steps.length, at + 1);
      this.cur = this.shown - 1;
      this.si = si;
      this.layer = layer;
      this.p = 1;
      this.t = 1;
      void this.fetchDetail();
    });
  }

  setSpeed(s: Speed): void {
    this.speed = s;
    if (s === 0) {
      this.halt();
      this.p = 1;
      this.t = 1;
      this.frozen = false;
    }
  }

  /* ---------- the two views, at the same moment ---------- */

  setView(v: View): void {
    if (v === this.view) return;
    this.halt();
    this.maths = null;
    this.view = v;
    this.p = 1;
    this.t = 1;
    this.frozen = false;
  }

  /** The full picture, frozen on the part the guided stop is about. */
  toFull(): void {
    const id: StopId = this.stop.id;
    let stage: Stage = (
      { read: 'tok', num: 'emb', think: 'ff', score: 'lm', pick: 'pr', check: 'ver', add: 'ver' } as const
    )[id];
    if (id === 'think' && this.shape) {
      const m = this.moveNow;
      stage = ({ look: 'att', notes: 'att', ask: 'ff', share: 'x2' } as const)[m];
      const kind = m === 'look' ? 'attention' : m === 'notes' ? 'gdn' : null;
      const l = kind ? nearestLayer(this.shape, this.layerNow, kind) : this.layerNow;
      if (l) this.layer = l;
    }
    this.setView('full');
    this.frozen = true;
    this.t = STAGE_SPAN[stage][1] - 0.0001;
  }

  /** The guided stop that explains the part of the full picture in view. */
  toGuided(stop?: number, move?: Move): void {
    const id = this.fPlaying || this.frozen ? this.stage : 'ff';
    let i = stop;
    let m = move;
    if (i === undefined) {
      const at: Partial<Record<Stage, number>> = { tok: 0, emb: 1, lm: 3, pr: 4, ver: 5 };
      i = at[id];
      if (i === undefined) {
        i = 2;
        const attention = this.shape?.layers[this.layer - 1]?.kind === 'attention';
        m = ['rt', 'ff'].includes(id)
          ? 'ask'
          : ['x1', 'x2'].includes(id)
            ? 'share'
            : attention
              ? 'look'
              : 'notes';
      }
    }
    this.setView('guided');
    this.si = i;
    this.p = 1;
    this.move = m ?? (STOPS[i]?.id === 'think' ? 'look' : null);
    this.pinLayer = STOPS[i]?.id === 'think' ? this.layer : null;
  }

  goLayer(l: number): void {
    if (!this.shape) return;
    const n = this.shape.layers.length;
    this.layer = Math.max(1, Math.min(n, l));
    const heads = this.headsIn(this.layer);
    if (this.head >= heads) this.head = heads - 1;
  }

  headsIn(layer: number): number {
    const s = this.shape;
    if (!s) return 1;
    return s.layers[layer - 1]?.kind === 'attention' ? s.attention_heads : (s.gdn_heads ?? 1);
  }

  nextHead(dir: 1 | -1): void {
    const n = this.headsIn(this.layer);
    this.head = (this.head + dir + n) % n;
  }

  /* ---------- lifetime ---------- */

  private reset(): void {
    this.halt();
    this.abort?.abort();
    this.abort = null;
    this.request = null;
    this.tokens = null;
    this.steps = [];
    this.done = null;
    this.problem = null;
    this.shown = 0;
    this.cur = 0;
    this.details = {};
    this.detailError = null;
    this.capped = false;
    this.cappedSeen = false;
    this.waitingForStep = false;
    this.traced = null;
    this.opened = false;
    this.si = 0;
    this.p = 1;
    this.t = 1;
    this.maths = null;
    this.row = -1;
  }

  dispose(): void {
    this.reset();
  }
}

/** Reads a reply to its end, so the server can finish writing it. */
async function drain(chunks: AsyncGenerator<unknown>): Promise<void> {
  try {
    // The reply is shown from the trace; the chunks only need reading.
    while (!(await chunks.next()).done);
  } catch {
    // the trace says how it ended
  }
}
