/** LaTeX typesetting for chat answers, by KaTeX. The app stays offline: KaTeX and its fonts are bundled into dist. */
import katex from 'katex';

/** Answers stream, so the same formula is typeset again per tick; finished answers repeat across rerenders.
 *  A small first-in-first-out map absorbs both without holding a streaming conversation's every prefix. */
const KEEP = 256;
const cache = new Map<string, string | null>();

/**
 * The formula as HTML, or null when it does not parse. KaTeX trusts nothing without the `trust` option, which we
 * never pass: commands like \\href and \\includegraphics come back as literal red text, never as an anchor or a
 * load, and the MathML branch ships the same expression to assistive technology.
 */
export function renderMath(latex: string, display: boolean): string | null {
  const key = (display ? 'd' : 'i') + latex;
  const hit = cache.get(key);
  if (hit !== undefined) return hit;
  let html: string | null;
  try {
    html = katex.renderToString(latex, {
      displayMode: display,
      throwOnError: true,
      strict: 'ignore',
    });
  } catch {
    html = null;
  }
  if (cache.size >= KEEP) cache.delete(cache.keys().next().value as string);
  cache.set(key, html);
  return html;
}
