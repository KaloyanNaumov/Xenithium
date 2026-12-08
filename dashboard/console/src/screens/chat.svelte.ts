/** Chat's own data: conversations in this browser, and the answer being written. */
import * as api from '../lib/api/console.ts';
import * as engine from '../lib/api/engine.ts';
import { errorText, isAbort } from '../lib/api/http.ts';
import type {
  ChatChunk,
  ChatMessage,
  ChatRequest,
  CostMethod,
  RequestRecord,
  TokenPrices,
} from '../lib/api/types.ts';
import {
  DEFAULTS,
  loadConversations,
  saveConversations,
  stepsOf,
  titleOf,
  type ChatSettings,
  type Conversation,
  type Message,
  type Piece,
} from '../lib/logic/chat.ts';
import { pricesInUse, requestCost } from '../lib/logic/cost.ts';
import type { AppState } from '../lib/state/app.svelte.ts';

const OVERLAY = 'xenithium.chat.overlay';

function newId(): string {
  // randomUUID needs a secure context, which a console on the LAN is not.
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
}

export class ChatState {
  readonly app: AppState;
  list = $state.raw<Conversation[]>(loadConversations(localStorage));
  currentId = $state<string | null>(null);
  /** The answer being written, kept apart so each chunk redraws one message */
  writing = $state.raw<{ conversation: string; message: Message } | null>(null);
  overlay = $state(localStorage.getItem(OVERLAY) === '1');
  settings = $state<ChatSettings>({ ...DEFAULTS });
  storeFull = $state(false);

  private abort: AbortController | null = null;
  private prices: TokenPrices | null = null;
  private basis: CostMethod = 'energy';

  constructor(app: AppState) {
    this.app = app;
    const first = this.list[0];
    if (first) this.open(first.id);
    void this.loadPrices();
  }

  readonly current = $derived.by(() => this.list.find((c) => c.id === this.currentId) ?? null);
  readonly busy = $derived(this.writing !== null);
  readonly messages = $derived.by((): Message[] => {
    const base = this.current?.messages ?? [];
    const w = this.writing;
    return w && w.conversation === this.currentId ? [...base, w.message] : base;
  });

  private async loadPrices(): Promise<void> {
    try {
      const [today, tariff] = await Promise.all([api.power.today(), api.power.tariff()]);
      this.prices = pricesInUse(tariff, today);
      this.basis = today.method;
    } catch {
      this.prices = null; // the footer leaves the cost out
    }
  }

  private store(list: Conversation[]): void {
    this.list = list;
    this.storeFull = !saveConversations(localStorage, list);
  }

  private change(id: string, fn: (c: Conversation) => Conversation): void {
    this.store(this.list.map((c) => (c.id === id ? fn(c) : c)));
  }

  setOverlay(on: boolean): void {
    this.overlay = on;
    try {
      localStorage.setItem(OVERLAY, on ? '1' : '0');
    } catch {
      // not remembered, but it still works now
    }
  }

  open(id: string): void {
    const c = this.list.find((x) => x.id === id);
    if (!c) return;
    this.currentId = id;
    this.settings = { ...DEFAULTS, ...c.settings };
  }

  start(): void {
    this.currentId = null;
  }

  remove(id: string): void {
    if (this.writing?.conversation === id) this.stop();
    this.store(this.list.filter((c) => c.id !== id));
    if (this.currentId === id) this.currentId = null;
  }

  saveSettings(): void {
    if (this.currentId) this.change(this.currentId, (c) => ({ ...c, settings: { ...this.settings } }));
  }

  stop(): void {
    this.abort?.abort();
  }

  async send(text: string): Promise<void> {
    const question = text.trim();
    const model = this.app.servedName;
    if (question === '' || this.busy || !model) return;
    const now = this.app.now();
    let id = this.currentId;
    const user: Message = {
      id: newId(),
      role: 'user',
      text: question,
      thinking: '',
      pieces: [],
      stats: null,
      error: null,
      stopped: false,
    };
    if (id === null) {
      id = newId();
      this.store([
        {
          id,
          title: titleOf(question),
          updated_ms: now,
          settings: { ...this.settings },
          messages: [user],
        },
        ...this.list,
      ]);
      this.currentId = id;
    } else {
      const c = this.list.find((x) => x.id === id);
      if (!c) return;
      const next = { ...c, updated_ms: now, messages: [...c.messages, user] };
      this.store([next, ...this.list.filter((x) => x.id !== id)]);
    }
    await this.answer(id, model);
  }

  /** Answers the last question again. */
  async retry(): Promise<void> {
    const c = this.current;
    const model = this.app.servedName;
    if (!c || this.busy || !model) return;
    const last = c.messages.at(-1);
    if (last?.role === 'assistant') this.change(c.id, (x) => ({ ...x, messages: x.messages.slice(0, -1) }));
    await this.answer(c.id, model);
  }

  private async answer(id: string, model: string): Promise<void> {
    const c = this.list.find((x) => x.id === id);
    if (!c) return;
    const { settings } = c;
    const trace = this.overlay;
    const messages: ChatMessage[] = [
      ...(settings.system.trim() === '' ? [] : [{ role: 'system' as const, content: settings.system }]),
      ...c.messages
        .filter((m) => m.error === null && m.text !== '')
        .map((m) => ({ role: m.role, content: m.text })),
    ];
    const abort = new AbortController();
    this.abort = abort;
    let m: Message = {
      id: newId(),
      role: 'assistant',
      text: '',
      thinking: '',
      pieces: [],
      stats: null,
      error: null,
      stopped: false,
    };
    const show = () => (this.writing = { conversation: id, message: m });
    show();

    const started = performance.now();
    let first: number | null = null;
    let last = started;
    let requestId: string | null = null;
    let frame = 0;
    const pieces: Piece[] = [];
    try {
      const body: ChatRequest = {
        model,
        messages,
        temperature: settings.temperature,
        max_tokens: settings.max_tokens,
        stream: true,
        stream_options: { include_usage: true },
        chat_template_kwargs: { enable_thinking: settings.think },
        ...(trace ? { xenithium: { trace: true as const } } : {}),
      };
      // A traced answer keeps the id its trace is kept under, so Lab can open it.
      let stream: AsyncGenerator<ChatChunk>;
      if (trace) {
        const traced = await engine.tracedChat(body, abort.signal);
        m = { ...m, traceId: traced.id };
        stream = traced.chunks;
      } else stream = engine.chat(body, abort.signal);
      for await (const chunk of stream) {
        requestId = chunk.id;
        const delta = chunk.choices[0]?.delta;
        if (chunk.choices[0]?.finish_reason === 'length') m = { ...m, cut: true };
        const text = delta?.content ?? '';
        const thought = delta?.reasoning ?? delta?.reasoning_content ?? '';
        if (text !== '' || thought !== '') {
          last = performance.now();
          first ??= last;
          const x = chunk.xenithium;
          if (x && 'source' in x && text !== '')
            pieces.push({
              text,
              source: x.source,
              step: x.step,
              drafted: x.drafted,
              accepted: x.accepted,
              logprob: x.logprob ?? null,
              t_ms: x.t_ms ?? null,
            });
          m = { ...m, text: m.text + text, thinking: m.thinking + thought };
        }
        if (chunk.usage)
          m = {
            ...m,
            stats: {
              ttft_ms: first === null ? null : first - started,
              gen_ms: first === null ? null : last - first,
              usage: chunk.usage,
              tokens_per_step: null,
              cost: this.prices ? requestCost(chunk.usage, this.prices) : null,
              basis: this.basis,
            },
          };
        // One redraw per frame, however fast the chunks come.
        if (frame === 0)
          frame = requestAnimationFrame(() => {
            frame = 0;
            m = { ...m, pieces: pieces.slice() };
            if (this.writing) show();
          });
      }
    } catch (e) {
      m = isAbort(e) || abort.signal.aborted ? { ...m, stopped: true } : { ...m, error: errorText(e) };
    }
    if (frame !== 0) cancelAnimationFrame(frame);
    m = { ...m, pieces };
    if (m.stats)
      m = { ...m, stats: { ...m.stats, tokens_per_step: this.record(requestId)?.tokens_per_step ?? null } };
    this.writing = null;
    this.abort = null;
    this.change(id, (x) => ({ ...x, updated_ms: this.app.now(), messages: [...x.messages, m] }));
    // The engine's record of the request may arrive just after the stream ends.
    if (m.stats && m.stats.tokens_per_step === null && requestId !== null) {
      const rid = requestId;
      setTimeout(() => this.fillSteps(id, m.id, rid), 1500);
    }
    void this.loadPrices();
  }

  /** The engine's own record of a request, when this peer may see it */
  private record(requestId: string | null): RequestRecord | undefined {
    return this.app.requests.find((r) => r.id === requestId);
  }

  /** From the engine's record, or else counted from the trace. */
  private fillSteps(conversation: string, messageId: string, requestId: string): void {
    const m = this.list.find((c) => c.id === conversation)?.messages.find((x) => x.id === messageId);
    const steps = m && m.thinking === '' ? stepsOf(m.pieces) : 0;
    const counted = steps > 0 ? (m?.stats?.usage?.completion_tokens ?? 0) / steps : null;
    const value = this.record(requestId)?.tokens_per_step ?? counted;
    if (value === null) return;
    this.change(conversation, (c) => ({
      ...c,
      messages: c.messages.map((x) =>
        x.id === messageId && x.stats ? { ...x, stats: { ...x.stats, tokens_per_step: value } } : x,
      ),
    }));
  }
}
