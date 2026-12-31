/** Chat: conversations, the trace overlay, and the numbers under an answer. */
import type { CostMethod, TokenSource, TraceInfo, TraceStart, Usage } from '../api/types.ts';

export interface Piece {
  text: string;
  source: TokenSource;
  step: number;
  drafted: number;
  accepted: number;
  logprob: number | null;
  t_ms: number | null;
}

export interface AnswerStats {
  ttft_ms: number | null;
  /** From the first token to the last */
  gen_ms: number | null;
  usage: Usage | null;
  tokens_per_step: number | null;
  cost: number | null;
  /** Which prices the cost was worked out at */
  basis?: CostMethod;
}

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  thinking: string;
  /** The trace, when the answer was made with it */
  pieces: Piece[];
  /** + where the engine keeps the answer's request trace, when it was traced */
  traceId?: string | null;
  stats: AnswerStats | null;
  error: string | null;
  stopped: boolean;
  /** The engine ended the answer at the reply's token limit (finish_reason "length") */
  cut?: boolean;
}

export interface ChatSettings {
  temperature: number;
  max_tokens: number;
  system: string;
  think: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  updated_ms: number;
  settings: ChatSettings;
  messages: Message[];
}

export const DEFAULTS: ChatSettings = { temperature: 0.7, max_tokens: 4096, system: '', think: true };

/** A title from the first question: its start, cut at a word. */
export function titleOf(text: string): string {
  const line = text.trim().split('\n')[0] ?? '';
  if (line.length <= 40) return line || 'New chat';
  const cut = line.slice(0, 40);
  return `${cut.slice(0, Math.max(20, cut.lastIndexOf(' ')))}…`;
}

export function tokPerSecond(s: AnswerStats): number | null {
  const n = s.usage?.completion_tokens ?? 0;
  return s.gen_ms !== null && s.gen_ms > 0 && n > 1 ? ((n - 1) / s.gen_ms) * 1000 : null;
}

/** Tokens per step from the trace: how many steps made how many tokens. */
export function stepsOf(pieces: Piece[]): number {
  return new Set(pieces.map((p) => p.step)).size;
}

/**
 * One piece of an answer's text. Every text chunk makes one, so the pieces add up to the text. Text that came
 * without its trace is the model's own token with no probability: a traced request's chunks all carry one.
 */
export function pieceOf(text: string, trace: TraceInfo | TraceStart | undefined, lastStep: number): Piece {
  if (trace && 'source' in trace) {
    return {
      text,
      source: trace.source,
      step: trace.step,
      drafted: trace.drafted,
      accepted: trace.accepted,
      logprob: trace.logprob ?? null,
      t_ms: trace.t_ms ?? null,
    };
  }
  return { text, source: 'model', step: lastStep, drafted: 0, accepted: 0, logprob: null, t_ms: null };
}

/**
 * "41 of 78 words came from accepted drafts", counted over the joined text. A word that a draft and the model
 * split between them is one word, and it came from drafts only when every one of its characters did.
 */
export function draftedWords(pieces: Piece[]): { drafted: number; total: number } {
  let drafted = 0;
  let total = 0;
  let inWord = false;
  let fromDrafts = true;
  const endWord = () => {
    if (!inWord) return;
    total += 1;
    if (fromDrafts) drafted += 1;
    inWord = false;
    fromDrafts = true;
  };
  for (const p of pieces) {
    for (const ch of p.text) {
      if (/\s/.test(ch)) {
        endWord();
        continue;
      }
      inWord = true;
      if (p.source !== 'draft') fromDrafts = false;
    }
  }
  endWord();
  return { drafted, total };
}

/** A paragraph or a fenced code block, and the offset in the answer where its text starts. */
export type Block =
  | { kind: 'text'; text: string; start: number }
  | { kind: 'code'; text: string; language: string; start: number };

/** Splits an answer into paragraphs and fenced code. Everything is shown as text, never as markup. */
export function blocks(text: string): Block[] {
  const out: Block[] = [];
  const lines = text.split('\n');
  // A block's text is a slice of the answer, so its runs can be cut where the pieces change.
  const lineStart: number[] = [];
  let offset = 0;
  for (const line of lines) {
    lineStart.push(offset);
    offset += line.length + 1;
  }
  let buffer: string[] = [];
  let bufferStart = 0;
  const flush = () => {
    const joined = buffer.join('\n');
    buffer = [];
    const lead = joined.length - joined.replace(/^\n+/, '').length;
    const body = joined.slice(lead).replace(/\s+$/, '');
    if (body === '') return;
    const bodyStart = bufferStart + lead;
    const separator = /\n{2,}/g;
    let from = 0;
    for (let m = separator.exec(body); m; m = separator.exec(body)) {
      out.push({ kind: 'text', text: body.slice(from, m.index), start: bodyStart + from });
      from = m.index + m[0].length;
    }
    out.push({ kind: 'text', text: body.slice(from), start: bodyStart + from });
  };
  for (let i = 0; i < lines.length; i++) {
    const open = /^\s*```(\S*)\s*$/.exec(lines[i] ?? '');
    if (!open) {
      if (buffer.length === 0) bufferStart = lineStart[i] ?? 0;
      buffer.push(lines[i] ?? '');
      continue;
    }
    flush();
    const codeStart = lineStart[i + 1] ?? text.length;
    const code: string[] = [];
    // An answer still being written may not have closed its fence yet.
    for (i++; i < lines.length && !/^\s*```\s*$/.test(lines[i] ?? ''); i++) code.push(lines[i] ?? '');
    out.push({ kind: 'code', text: code.join('\n'), language: open[1] ?? '', start: codeStart });
  }
  flush();
  return out;
}

/** One run's style; `math` carries LaTeX for KaTeX (lib/logic/math.ts). */
export type InlineStyle = 'plain' | 'code' | 'bold' | 'math';

/**
 * Inline code, bold and LaTeX, as runs of plain text. `start` is where the run's text begins in the given text.
 * A single `$` pair only counts as math when it does not read as money: a `$`-body that starts with a digit, a
 * decimal point or whitespace is left as text and the scan continues after it. Leftmost match wins, so a code span
 * keeps any `$` inside it, and `$$` is tried before `$` at the same spot. Markup is never executed, only styled.
 */
export function inline(text: string): { text: string; style: InlineStyle; start: number }[] {
  const out: { text: string; style: InlineStyle; start: number }[] = [];
  const re =
    /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\$\$([^$]+)\$\$|\\\[([\s\S]+?)\\\]|\\\(([^\n]+?)\\\)|\$([^$\n]+)\$/g;
  let at = 0;
  // Neighbouring plain pieces of text join up: a rejected $ pair leaves no seams in the run list.
  const pushPlain = (text: string, start: number) => {
    const last = out[out.length - 1];
    if (last && last.style === 'plain' && last.start + last.text.length === start) last.text += text;
    else out.push({ text, style: 'plain', start });
  };
  for (let m = re.exec(text); m; m = re.exec(text)) {
    if (m.index > at) pushPlain(text.slice(at, m.index), at);
    const code = m[1];
    const bold = m[2];
    // The `$` form keeps its delimiters when the body reads as money, so the text of the answer is unchanged.
    const dollar = m[6] !== undefined;
    const body = m[3] ?? m[4] ?? m[5] ?? m[6];
    const math =
      body !== undefined && body.trim() !== '' && (!dollar || !/^[\d.\s]/.test(body)) ? body : undefined;
    if (code !== undefined) out.push({ text: code, style: 'code', start: m.index + 1 });
    else if (bold !== undefined) out.push({ text: bold, style: 'bold', start: m.index + 2 });
    else if (math !== undefined) out.push({ text: math, style: 'math', start: m.index + (dollar ? 1 : 2) });
    else pushPlain(m[0], m.index);
    at = m.index + m[0].length;
  }
  if (at < text.length) pushPlain(text.slice(at), at);
  return out;
}

/** The LaTeX when a whole block is one display formula ($$...$$ or \[...\]), trimmed; null otherwise. The inner
 *  text may not repeat the opener: two display formulas in one paragraph stay plain. */
export function displayMath(text: string): string | null {
  const t = text.trim();
  for (const [open, close] of [
    ['$$', '$$'],
    ['\\[', '\\]'],
  ] as const) {
    if (t.length > open.length + close.length && t.startsWith(open) && t.endsWith(close)) {
      const inner = t.slice(open.length, t.length - close.length).trim();
      if (inner !== '' && !inner.includes(open)) return inner;
    }
  }
  return null;
}

/** A run of an answer's text, in one style, and the index of the piece it came from (null when no piece does). */
export interface Run {
  text: string;
  style: InlineStyle;
  piece: number | null;
}

/** An answer's block with its runs. A code block is shown whole, in code style; a math block is one display formula. */
export type Laid =
  | { kind: 'text'; runs: Run[] }
  | { kind: 'code'; language: string; text: string; runs: Run[] }
  | { kind: 'math'; latex: string; runs: Run[] };

interface Span {
  from: number;
  to: number;
  piece: number;
}

/**
 * The answer as blocks of runs, cut wherever a piece begins or ends. The plain and the traced view both come from
 * here, so the markup reads the same with the trace on: the pieces only say where each run came from. A formula is
 * one unit - it is never cut at a piece edge (KaTeX cannot typeset a piece of one); the piece holding its first
 * token owns it, and a whole-block formula shows uncoloured.
 */
export function layout(text: string, pieces: Piece[]): Laid[] {
  const spans = pieceSpans(pieces);
  const pieceAt = (at: number): number | null => {
    for (const s of spans) if (at >= s.from && at < s.to) return s.piece;
    return null;
  };
  return blocks(text).map((b): Laid => {
    if (b.kind === 'code') {
      const runs = cut(text, b.start, b.start + b.text.length, 'plain', spans);
      return { kind: 'code', language: b.language, text: b.text, runs };
    }
    const latex = displayMath(b.text);
    if (latex !== null)
      return {
        kind: 'math',
        latex,
        runs: [{ text: b.text, style: 'math', piece: null }],
      };
    const runs = inline(b.text).flatMap((r) =>
      r.style === 'math'
        ? [{ text: r.text, style: r.style, piece: pieceAt(b.start + r.start) }]
        : cut(text, b.start + r.start, b.start + r.start + r.text.length, r.style, spans),
    );
    return { kind: 'text', runs };
  });
}

function pieceSpans(pieces: Piece[]): Span[] {
  let at = 0;
  return pieces.map((p, piece) => {
    const span = { from: at, to: at + p.text.length, piece };
    at = span.to;
    return span;
  });
}

/** The runs of text[from, to) in one style, cut at every span edge. Text no span covers has piece null. */
function cut(text: string, from: number, to: number, style: Run['style'], spans: Span[]): Run[] {
  const runs: Run[] = [];
  const add = (a: number, b: number, piece: number | null) =>
    runs.push({ text: text.slice(a, b), style, piece });
  let at = from;
  for (const s of spans) {
    if (at >= to) break;
    if (s.to <= at || s.from >= to) continue;
    if (s.from > at) add(at, s.from, null);
    const end = Math.min(to, s.to);
    add(Math.max(at, s.from), end, s.piece);
    at = end;
  }
  if (at < to) add(at, to, null);
  return runs;
}

const KEY = 'xenithium.chat/1';
const KEEP = 50;

/** Conversations stay in this browser. A full or blocked store never breaks the chat. */
export function loadConversations(store: Pick<Storage, 'getItem'>): Conversation[] {
  try {
    const raw: unknown = JSON.parse(store.getItem(KEY) ?? '[]');
    if (!Array.isArray(raw)) return [];
    return raw.filter(
      (c): c is Conversation =>
        typeof c === 'object' &&
        c !== null &&
        typeof (c as Conversation).id === 'string' &&
        Array.isArray((c as Conversation).messages),
    );
  } catch {
    return [];
  }
}

export function saveConversations(store: Pick<Storage, 'setItem'>, list: Conversation[]): boolean {
  for (let n = Math.min(KEEP, list.length); n >= 0; n = n > 1 ? Math.floor(n / 2) : n - 1) {
    try {
      store.setItem(KEY, JSON.stringify(list.slice(0, n)));
      return n === list.length || n === KEEP;
    } catch {
      // full: try again with fewer, the oldest go first
    }
  }
  return false;
}
