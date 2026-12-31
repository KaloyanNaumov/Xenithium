import { describe, expect, it } from 'vitest';
import { renderMath } from './math.ts';

describe('the LaTeX of a chat answer, typeset', () => {
  it('typesets a formula', () => {
    expect(renderMath('x^2 + 1', false)).toContain('katex');
    expect(renderMath('\\frac{a}{b}', true)).toContain('katex-display');
  });
  it('refuses what does not parse, and never runs what reaches out', () => {
    expect(renderMath('\\frac{1}{', false)).toBeNull();
    // KaTeX never trusts these: they come back as red literal text, never as an anchor or a load.
    expect(renderMath('\\href{http://example.com}{a}', false)).not.toMatch(/<a[\s>]/);
    expect(renderMath('\\includegraphics{evil}', false)).not.toContain('src=');
  });
  it('answers the same for a formula seen twice', () => {
    const once = renderMath('e^{i\\pi}+1=0', false);
    expect(renderMath('e^{i\\pi}+1=0', false)).toBe(once);
  });
});
