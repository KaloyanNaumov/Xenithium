/** Alerts as the console shows them. An alert appears only when an action exists, and never times out. */
import type { AlertLevel, ConsoleAlert, EngineAlert } from '../api/types.ts';

export interface AlertView {
  id: string;
  level: AlertLevel;
  code: string;
  title: string;
  text: string;
  setting: string | null;
  at_ms: number;
  source: 'engine' | 'console';
}

/** The engine sends one text: its first sentence is what happened, the rest what to do. */
export function splitText(text: string): { title: string; rest: string } {
  const m = /^(.*?)\.\s+(?=[A-Z])/.exec(text);
  if (!m || m[1] === undefined) return { title: text.replace(/\.$/, ''), rest: '' };
  return { title: m[1], rest: text.slice(m[0].length) };
}

export function fromEngine(a: EngineAlert): AlertView {
  const { title, rest } = splitText(a.text);
  return {
    id: `engine:${a.id}`,
    level: a.level,
    code: a.code,
    title,
    text: rest,
    setting: a.setting,
    at_ms: a.t_ms,
    source: 'engine',
  };
}

export function fromConsole(a: ConsoleAlert): AlertView {
  return {
    id: `console:${a.id}`,
    level: a.level,
    code: a.code,
    title: a.title,
    text: a.text,
    setting: a.setting,
    at_ms: a.at_ms,
    source: 'console',
  };
}

/** Errors first, then the newest. */
export function order(alerts: AlertView[]): AlertView[] {
  return [...alerts].sort(
    (a, b) => Number(a.level !== 'error') - Number(b.level !== 'error') || b.at_ms - a.at_ms,
  );
}
