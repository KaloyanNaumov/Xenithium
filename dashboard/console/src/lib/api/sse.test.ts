import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { sseData } from './engine.ts';
import { connect, type SseStatus } from './sse.ts';

class FakeSource {
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  closed = false;
  readonly listeners = new Map<string, (e: { data: string }) => void>();
  addEventListener(name: string, fn: (e: { data: string }) => void) {
    this.listeners.set(name, fn);
  }
  close() {
    this.closed = true;
  }
  emit(name: string, data: string) {
    this.listeners.get(name)?.({ data });
  }
}

function setup() {
  const sources: FakeSource[] = [];
  const statuses: SseStatus[] = [];
  const ticks: unknown[] = [];
  let listener: () => void = () => {};
  const page = {
    visibilityState: 'visible' as DocumentVisibilityState,
    addEventListener: (_: string, fn: unknown) => void (listener = fn as () => void),
    removeEventListener: () => void (listener = () => {}),
  };
  const handle = connect({
    url: '/x',
    on: { tick: (d) => ticks.push(d) },
    onStatus: (s) => statuses.push(s),
    create: () => {
      const s = new FakeSource();
      sources.push(s);
      return s as unknown as EventSource;
    },
    visibility: page as unknown as Document,
    minDelayMs: 100,
    maxDelayMs: 400,
  });
  const show = (state: DocumentVisibilityState) => {
    page.visibilityState = state;
    listener();
  };
  return { sources, statuses, ticks, handle, show };
}

describe('reconnecting EventSource', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  it('parses events and ignores broken ones', () => {
    const t = setup();
    t.sources[0]!.emit('tick', '{"a":1}');
    t.sources[0]!.emit('tick', '{"a":');
    expect(t.ticks).toEqual([{ a: 1 }]);
  });

  it('reconnects after an error, waiting longer each time up to a limit', () => {
    const t = setup();
    const waits = [100, 200, 400, 400];
    for (const [i, w] of waits.entries()) {
      t.sources[i]!.onerror?.();
      vi.advanceTimersByTime(w - 1);
      expect(t.sources).toHaveLength(i + 1);
      vi.advanceTimersByTime(1);
      expect(t.sources).toHaveLength(i + 2);
    }
    t.sources.at(-1)!.onopen?.();
    t.sources.at(-1)!.onerror?.();
    vi.advanceTimersByTime(100);
    expect(t.sources).toHaveLength(6);
    expect(t.statuses).toContain('open');
  });

  it('closes while the tab is hidden and resumes when it is shown', () => {
    const t = setup();
    t.sources[0]!.onopen?.();
    t.show('hidden');
    expect(t.sources[0]!.closed).toBe(true);
    vi.advanceTimersByTime(60_000);
    expect(t.sources).toHaveLength(1);
    t.show('visible');
    expect(t.sources).toHaveLength(2);
  });

  it('does not reconnect while hidden after an error', () => {
    const t = setup();
    t.sources[0]!.onerror?.();
    t.show('hidden');
    vi.advanceTimersByTime(60_000);
    expect(t.sources).toHaveLength(1);
  });

  it('ignores events and errors of a source it already left', () => {
    const t = setup();
    t.show('hidden');
    t.show('visible');
    t.sources[0]!.emit('tick', '{"old":1}');
    t.sources[0]!.onerror?.();
    vi.advanceTimersByTime(60_000);
    expect(t.ticks).toEqual([]);
    expect(t.sources).toHaveLength(2);
  });

  it('stays closed once closed', () => {
    const t = setup();
    t.handle.close();
    t.show('visible');
    t.handle.retry();
    vi.advanceTimersByTime(60_000);
    expect(t.sources).toHaveLength(1);
    expect(t.sources[0]!.closed).toBe(true);
  });
});

describe('streamed replies', () => {
  const stream = (chunks: string[]) =>
    new ReadableStream<Uint8Array>({
      start(c) {
        const e = new TextEncoder();
        for (const x of chunks) c.enqueue(e.encode(x));
        c.close();
      },
    });
  const all = async (chunks: string[]) => {
    const out: string[] = [];
    for await (const d of sseData(stream(chunks))) out.push(d);
    return out;
  };

  it('joins events cut anywhere, skips comments and keeps the last one without a blank line', async () => {
    expect(await all(['data: {"a"', ':1}\n', '\n: hb\n\ndata: 2\r\n\r\nda', 'ta: 3'])).toEqual([
      '{"a":1}',
      '2',
      '3',
    ]);
  });
  it('joins characters cut between chunks', async () => {
    const bytes = new TextEncoder().encode('data: é\n\n');
    const s = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(bytes.slice(0, 7));
        c.enqueue(bytes.slice(7));
        c.close();
      },
    });
    const out: string[] = [];
    for await (const d of sseData(s)) out.push(d);
    expect(out).toEqual(['é']);
  });
});
