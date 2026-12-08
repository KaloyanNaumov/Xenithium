/**
 * A reconnecting EventSource.
 *
 * EventSource retries by itself after a dropped connection, but gives up for good on an HTTP error,
 * which is what the proxy answers while the server is stopped. This one keeps trying, with a growing
 * delay. It also closes while the tab is hidden: browsers open at most six HTTP/1.1 connections per
 * origin, and a stream nobody looks at costs work.
 */
export type SseStatus = 'connecting' | 'open' | 'closed';

export interface SseOptions {
  url: string;
  /** Event name → handler of its parsed JSON */
  on: Record<string, (data: unknown) => void>;
  onStatus?: (status: SseStatus) => void;
  /** Tests replace these */
  create?: (url: string) => EventSource;
  visibility?: Pick<Document, 'visibilityState' | 'addEventListener' | 'removeEventListener'>;
  minDelayMs?: number;
  maxDelayMs?: number;
}

export interface SseHandle {
  close(): void;
  /** Try again now instead of waiting out the delay */
  retry(): void;
}

export function connect(opts: SseOptions): SseHandle {
  const create = opts.create ?? ((url: string) => new EventSource(url));
  const page = opts.visibility ?? document;
  const min = opts.minDelayMs ?? 500;
  const max = opts.maxDelayMs ?? 5000;

  let source: EventSource | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let delay = min;
  let done = false;

  function drop(): void {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    source?.close();
    source = null;
  }

  function open(): void {
    drop();
    if (done || page.visibilityState === 'hidden') return;
    opts.onStatus?.('connecting');
    const es = create(opts.url);
    source = es;
    es.onopen = () => {
      delay = min;
      opts.onStatus?.('open');
    };
    es.onerror = () => {
      if (source !== es) return;
      drop();
      opts.onStatus?.('closed');
      timer = setTimeout(open, delay);
      delay = Math.min(max, delay * 2);
    };
    for (const [name, handler] of Object.entries(opts.on))
      es.addEventListener(name, (e) => {
        if (source !== es) return;
        let data: unknown;
        try {
          data = JSON.parse((e as MessageEvent<string>).data);
        } catch {
          return; // a truncated event: the next one replaces it
        }
        handler(data);
      });
  }

  function onVisibility(): void {
    if (page.visibilityState === 'hidden') {
      drop();
      return;
    }
    delay = min;
    if (source === null) open();
  }

  page.addEventListener('visibilitychange', onVisibility);
  open();

  return {
    close() {
      done = true;
      drop();
      page.removeEventListener('visibilitychange', onVisibility);
    },
    retry() {
      delay = min;
      if (source === null) open();
    },
  };
}
