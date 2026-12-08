/** Hash routes: the backend serves one page. "#/presets/qwen38-flash-next?id=bench:151" */

export const SCREENS = [
  'configure',
  'presets',
  'serve',
  'power',
  'logs',
  'benchmarks',
  'lab',
  'chat',
  'keys',
  'console',
] as const;
export type Screen = (typeof SCREENS)[number];

export interface Route {
  screen: Screen;
  arg: string | null;
  query: Readonly<URLSearchParams>;
}

export function parseHash(hash: string): Route {
  const [path = '', search = ''] = hash.replace(/^#\/?/, '').split('?', 2);
  const [name = '', ...rest] = path.split('/');
  const screen = SCREENS.find((s) => s === name) ?? 'serve';
  let arg: string | null = rest.join('/') || null;
  try {
    arg = arg === null ? null : decodeURIComponent(arg);
  } catch {
    arg = null; // a mangled link opens the screen without it
  }
  return { screen, arg, query: new URLSearchParams(search) };
}

export function href(screen: Screen, arg?: string | null, query?: Record<string, string>): string {
  const q = query ? `?${new URLSearchParams(query).toString()}` : '';
  return `#/${screen}${arg ? `/${encodeURIComponent(arg)}` : ''}${q}`;
}

/** Screens whose argument is the model they show: another model is the same page. */
const MODEL_SCREENS: ReadonlySet<Screen> = new Set<Screen>(['configure', 'presets', 'benchmarks']);

/**
 * Whether moving from one route to the other stays on the same page, so the window keeps its scroll: another query,
 * or another model on a model's screen. Another screen, or another argument elsewhere (Lab's trace tab), is a new page.
 */
export function samePage(from: Route, to: Route): boolean {
  return from.screen === to.screen && (from.arg === to.arg || MODEL_SCREENS.has(to.screen));
}
