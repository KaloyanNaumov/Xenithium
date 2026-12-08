/** The engine, through the console backend's /engine proxy (docs/engine-endpoints.md). */
import { request, send } from './http.ts';
import type {
  ChatChunk,
  ChatRequest,
  Devices,
  EngineConfig,
  EngineRequests,
  EngineStats,
  EngineStatus,
  ModelShape,
  RequestRecord,
  TraceStepDetail,
} from './types.ts';

const V1 = '/engine/xenithium/v1';

export const status = () => request<EngineStatus>('GET', `${V1}/status`);
export const config = () => request<EngineConfig>('GET', `${V1}/config`);
export const stats = () => request<EngineStats>('GET', `${V1}/stats`);
export const requests = (sinceMs: number, limit = 1000): Promise<RequestRecord[]> =>
  request<EngineRequests>('GET', `${V1}/requests?since_ms=${Math.floor(sinceMs)}&limit=${limit}`).then(
    (r) => r.requests,
  );

/** The devices endpoint */
export const devices = () => request<Devices>('GET', `${V1}/devices`).then((r) => r.devices);
/** The model card, with its shape */
export const modelShape = (id: string) =>
  request<ModelShape>('GET', `/engine/v1/models/${encodeURIComponent(id)}`);
/** The request trace: the stream of one traced request, for an EventSource */
export const traceUrl = (id: string) => `${V1}/requests/${encodeURIComponent(id)}/trace`;
/** The request trace: one step in detail */
export const traceStep = (id: string, step: number, signal?: AbortSignal) =>
  request<TraceStepDetail>(
    'GET',
    `${V1}/requests/${encodeURIComponent(id)}/trace/steps/${step}`,
    undefined,
    signal,
  );

/** Splits a byte stream into its server-sent events, with their names ("message" when unnamed). */
export async function* sseEvents(
  stream: ReadableStream<Uint8Array>,
): AsyncGenerator<{ event: string; data: string }> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      if (done && buffer !== '') buffer += '\n\n';
      let end: RegExpExecArray | null;
      while ((end = /\r?\n\r?\n/.exec(buffer)) !== null) {
        const block = buffer.slice(0, end.index);
        buffer = buffer.slice(end.index + end[0].length);
        const lines = block.split(/\r?\n/);
        const data = lines.filter((l) => l.startsWith('data:')).map((l) => l.slice(5).replace(/^ /, ''));
        const event =
          lines
            .find((l) => l.startsWith('event:'))
            ?.slice(6)
            .trim() || 'message';
        if (data.length > 0) yield { event, data: data.join('\n') };
      }
      if (done) return;
    }
  } finally {
    // Reached early when the consumer stops: let the server know.
    await reader.cancel().catch(() => undefined);
  }
}

/** The data of a byte stream's server-sent events. */
export async function* sseData(stream: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  for await (const e of sseEvents(stream)) yield e.data;
}

/** The request trace's stream for one request: everything recorded so far, then the request as it runs. */
export async function* traceEvents(
  id: string,
  signal: AbortSignal,
): AsyncGenerator<{ event: string; data: unknown }> {
  const res = await send(traceUrl(id), { signal, headers: { Accept: 'text/event-stream' } });
  if (!res.body) return;
  for await (const e of sseEvents(res.body)) yield { event: e.event, data: JSON.parse(e.data) as unknown };
}

/**
 * Starts a traced chat request (the generation trace) and returns the id the request trace takes, from
 * X-Xenithium-Request-Id, with the reply's chunks still to read. The reply must be read to the end, or the server stops writing it.
 */
export async function tracedChat(
  body: ChatRequest,
  signal: AbortSignal,
): Promise<{ id: string | null; chunks: AsyncGenerator<ChatChunk> }> {
  const res = await send('/engine/v1/chat/completions', {
    method: 'POST',
    body: JSON.stringify(body),
    signal,
  });
  async function* chunks(): AsyncGenerator<ChatChunk> {
    if (!res.body) return;
    for await (const data of sseData(res.body)) {
      if (data === '[DONE]') return;
      yield JSON.parse(data) as ChatChunk;
    }
  }
  return { id: res.headers.get('X-Xenithium-Request-Id'), chunks: chunks() };
}

/** Streams a chat reply, chunk by chunk, until [DONE] or the signal aborts. */
export async function* chat(body: ChatRequest, signal: AbortSignal): AsyncGenerator<ChatChunk> {
  const res = await send('/engine/v1/chat/completions', {
    method: 'POST',
    body: JSON.stringify(body),
    signal,
  });
  if (!res.body) return;
  for await (const data of sseData(res.body)) {
    if (data === '[DONE]') return;
    yield JSON.parse(data) as ChatChunk;
  }
}
