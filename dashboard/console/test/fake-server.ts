/**
 * Serves the fake backend, and with --dist the built app, on one origin as the launcher will.
 *   node test/fake-server.ts [--port 8799] [--dist dist] [--scenario reference] [--replay FILE.sse]
 * POST /__fake/scenario {"scenario": "stopped"} starts over in another scenario (tests only).
 */
import { readFileSync, statSync } from 'node:fs';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { FakeConsole, type Scenario } from './fake-console.ts';
import { body, json } from './fake-engine.ts';

export interface FakeOptions {
  scenario: string;
  replay?: string | undefined;
}

export function createFake(opts: FakeOptions) {
  let backend = new FakeConsole(opts.scenario as Scenario, opts.replay);
  return {
    /** True when the request was for the fake. */
    handle(req: IncomingMessage, res: ServerResponse): boolean {
      if (req.url === '/__fake/scenario' && req.method === 'POST') {
        void body(req).then((b) => {
          backend.dispose();
          backend = new FakeConsole((b as { scenario: Scenario }).scenario, opts.replay);
          json(res, 200, {});
        });
        return true;
      }
      return backend.handle(req, res);
    },
  };
}

const TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain; charset=utf-8',
};

/** The policy the launcher should send too: nothing from another origin. */
const CSP =
  "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";

function serveStatic(dist: string, req: IncomingMessage, res: ServerResponse): void {
  const path = new URL(req.url ?? '/', 'http://x').pathname;
  const root = resolve(dist);
  const file = resolve(join(root, normalize(decodeURIComponent(path === '/' ? '/index.html' : path))));
  if (file !== root && !file.startsWith(root + sep)) {
    res.writeHead(403).end();
    return;
  }
  try {
    if (!statSync(file).isFile()) throw new Error('not a file');
    res.writeHead(200, {
      'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream',
      'Content-Security-Policy': CSP,
    });
    res.end(readFileSync(file));
  } catch {
    res.writeHead(404).end('Not found');
  }
}

function main(): void {
  const arg = (name: string): string | undefined => {
    const i = process.argv.indexOf(`--${name}`);
    return i >= 0 ? process.argv[i + 1] : undefined;
  };
  const port = Number(arg('port') ?? 8799);
  const dist = arg('dist');
  const fake = createFake({ scenario: arg('scenario') ?? 'serving', replay: arg('replay') });
  createServer((req, res) => {
    if (fake.handle(req, res)) return;
    if (dist) serveStatic(dist, req, res);
    else res.writeHead(404).end();
  }).listen(port, '127.0.0.1', () => console.log(`fake console on http://127.0.0.1:${port}`));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
