/** Chat: conversations, the trace overlay, and the numbers under an answer. */
import type { CostMethod, TokenSource, Usage } from '../api/types.ts';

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

const words = (t: string): number => t.split(/\s+/).filter(Boolean).length;

/** "41 of 78 words came from accepted drafts" */
export function draftedWords(pieces: Piece[]): { drafted: number; total: number } {
  let drafted = 0;
  let total = 0;
  for (const p of pieces) {
    const n = words(p.text);
    total += n;
    if (p.source !== 'model') drafted += n;
  }
  return { drafted, total };
}

export type Block = { kind: 'text'; text: string } | { kind: 'code'; text: string; language: string };

/** Splits an answer into paragraphs and fenced code. Everything is shown as text, never as markup. */
export function blocks(text: string): Block[] {
  const out: Block[] = [];
  const lines = text.split('\n');
  let buffer: string[] = [];
  const flush = () => {
    const t = buffer.join('\n').replace(/^\n+|\s+$/g, '');
    if (t !== '') for (const p of t.split(/\n{2,}/)) out.push({ kind: 'text', text: p });
    buffer = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const open = /^\s*```(\S*)\s*$/.exec(lines[i] ?? '');
    if (!open) {
      buffer.push(lines[i] ?? '');
      continue;
    }
    flush();
    const code: string[] = [];
    // An answer still being written may not have closed its fence yet.
    for (i++; i < lines.length && !/^\s*```\s*$/.test(lines[i] ?? ''); i++) code.push(lines[i] ?? '');
    out.push({ kind: 'code', text: code.join('\n'), language: open[1] ?? '' });
  }
  flush();
  return out;
}

/** Inline code and bold, as runs of plain text. */
export function inline(text: string): { text: string; style: 'plain' | 'code' | 'bold' }[] {
  const out: { text: string; style: 'plain' | 'code' | 'bold' }[] = [];
  const re = /`([^`\n]+)`|\*\*([^*\n]+)\*\*/g;
  let at = 0;
  for (let m = re.exec(text); m; m = re.exec(text)) {
    if (m.index > at) out.push({ text: text.slice(at, m.index), style: 'plain' });
    out.push(m[1] !== undefined ? { text: m[1], style: 'code' } : { text: m[2] ?? '', style: 'bold' });
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push({ text: text.slice(at), style: 'plain' });
  return out;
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
