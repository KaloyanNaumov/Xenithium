import { describe, expect, it } from 'vitest';
import * as chat from './chat.ts';

const piece = (text: string, source: chat.Piece['source'], step: number): chat.Piece => ({
  text,
  source,
  step,
  drafted: 3,
  accepted: 1,
  logprob: null,
  t_ms: null,
});

describe('chat', () => {
  it('counts words over the joined text, a word split across pieces once', () => {
    const p = [piece('Decode ', 'model', 1), piece('bytes each ', 'draft', 2), piece('step ', 'model', 2)];
    expect(chat.draftedWords(p)).toEqual({ drafted: 2, total: 4 });
    expect(chat.stepsOf(p)).toBe(2);
    // "Decode" is cut between a draft and the model: one word, not from drafts alone
    const split = [piece('Deco', 'draft', 1), piece('de ', 'model', 1), piece('bytes ', 'draft', 2)];
    expect(chat.draftedWords(split)).toEqual({ drafted: 1, total: 2 });
    expect(chat.draftedWords([piece('Deco', 'draft', 1), piece('de ', 'draft', 1)])).toEqual({
      drafted: 1,
      total: 1,
    });
  });
  it('does not count accepted lookups as drafter words', () => {
    expect(chat.draftedWords([piece('a ', 'lookup', 1)])).toEqual({ drafted: 0, total: 1 });
  });

  it('measures speed after the first token', () => {
    const s: chat.AnswerStats = {
      ttft_ms: 310,
      gen_ms: 1000,
      usage: { prompt_tokens: 1, completion_tokens: 101 },
      tokens_per_step: null,
      cost: null,
    };
    expect(chat.tokPerSecond(s)).toBe(100);
    expect(chat.tokPerSecond({ ...s, gen_ms: 0 })).toBeNull();
    expect(chat.tokPerSecond({ ...s, usage: null })).toBeNull();
  });
  it('titles a conversation by its first question', () => {
    expect(chat.titleOf('Why?')).toBe('Why?');
    expect(chat.titleOf('  ')).toBe('New chat');
    const long = chat.titleOf('Why does a bigger KV pool not slow down decode at all on this machine');
    expect(long.length).toBeLessThanOrEqual(41);
    expect(long.endsWith('…')).toBe(true);
  });
  it('splits paragraphs and code, also while the fence is still open', () => {
    expect(chat.blocks('a\n\nb\n```py\nx = 1\n\ny\n```\nc')).toEqual([
      { kind: 'text', text: 'a', start: 0 },
      { kind: 'text', text: 'b', start: 3 },
      { kind: 'code', text: 'x = 1\n\ny', language: 'py', start: 11 },
      { kind: 'text', text: 'c', start: 24 },
    ]);
    expect(chat.blocks('a\n```\nhalf')).toEqual([
      { kind: 'text', text: 'a', start: 0 },
      { kind: 'code', text: 'half', language: '', start: 6 },
    ]);
  });
  it('keeps markup as text', () => {
    expect(chat.inline('a `<b>` **c** d')).toEqual([
      { text: 'a ', style: 'plain', start: 0 },
      { text: '<b>', style: 'code', start: 3 },
      { text: ' ', style: 'plain', start: 7 },
      { text: 'c', style: 'bold', start: 10 },
      { text: ' d', style: 'plain', start: 13 },
    ]);
  });
  it('reads LaTeX as math runs and money as text', () => {
    expect(chat.inline('so $\\alpha+\\beta$ wins')).toEqual([
      { text: 'so ', style: 'plain', start: 0 },
      { text: '\\alpha+\\beta', style: 'math', start: 4 },
      { text: ' wins', style: 'plain', start: 17 },
    ]);
    expect(chat.inline('the \\(e^{i\\pi}\\) identity')).toEqual([
      { text: 'the ', style: 'plain', start: 0 },
      { text: 'e^{i\\pi}', style: 'math', start: 6 },
      { text: ' identity', style: 'plain', start: 16 },
    ]);
    expect(chat.inline('costs $5 and $6 per run')).toEqual([
      { text: 'costs $5 and $6 per run', style: 'plain', start: 0 },
    ]);
    expect(chat.inline('use `$x$` here')).toEqual([
      { text: 'use ', style: 'plain', start: 0 },
      { text: '$x$', style: 'code', start: 5 },
      { text: ' here', style: 'plain', start: 9 },
    ]);
    expect(chat.inline('half \\(x')).toEqual([{ text: 'half \\(x', style: 'plain', start: 0 }]);
  });
  it('takes a whole-block display formula as a math block', () => {
    const latex = '\\frac{a}{b}';
    expect(chat.displayMath(`$$\n${latex}\n$$`)).toBe(latex);
    expect(chat.displayMath('  \\[ a=b \\] ')).toBe('a=b');
    expect(chat.displayMath('$$a$$ and $$b$$')).toBeNull();
    expect(chat.displayMath('plain')).toBeNull();
    expect(chat.layout(`$$\n${latex}\n$$`, [])).toEqual([
      {
        kind: 'math',
        latex,
        runs: [{ text: `$$\n${latex}\n$$`, style: 'math', piece: null }],
      },
    ]);
  });
  it('keeps a formula whole in the traced view, owned by the piece that began it', () => {
    const laid = chat.layout('so $x$ wins', [piece('so $', 'draft', 1), piece('x$ wins', 'model', 2)]);
    expect(laid).toEqual([
      {
        kind: 'text',
        runs: [
          { text: 'so ', style: 'plain', piece: 0 },
          { text: 'x', style: 'math', piece: 1 },
          { text: ' wins', style: 'plain', piece: 1 },
        ],
      },
    ]);
    expect(chat.layout('$$x$$', [piece('$$x$$', 'draft', 1)])).toEqual([
      { kind: 'math', latex: 'x', runs: [{ text: '$$x$$', style: 'math', piece: null }] },
    ]);
  });
  it('cuts the runs where the pieces change, and the text stays the same', () => {
    const text = 'Use **bold** here';
    const pieces = [piece('Use **bo', 'draft', 1), piece('ld** here', 'model', 2)];
    const laid = chat.layout(text, pieces);
    expect(laid).toEqual([
      {
        kind: 'text',
        runs: [
          { text: 'Use ', style: 'plain', piece: 0 },
          { text: 'bo', style: 'bold', piece: 0 },
          { text: 'ld', style: 'bold', piece: 1 },
          { text: ' here', style: 'plain', piece: 1 },
        ],
      },
    ]);
    const joined = (l: chat.Laid[]) => l.map((b) => b.runs.map((r) => r.text).join('')).join('|');
    expect(joined(chat.layout(text, []))).toBe(joined(laid));
  });
  it('shows text no piece carries as plain, and code whole', () => {
    const laid = chat.layout('ab\n```\ncd\n```', [piece('a', 'draft', 1)]);
    expect(laid[0]).toEqual({
      kind: 'text',
      runs: [
        { text: 'a', style: 'plain', piece: 0 },
        { text: 'b', style: 'plain', piece: null },
      ],
    });
    expect(laid[1]).toEqual({
      kind: 'code',
      language: '',
      text: 'cd',
      runs: [{ text: 'cd', style: 'plain', piece: null }],
    });
  });
  it('gives text without its trace the model as its source', () => {
    expect(chat.pieceOf('x', undefined, 4)).toEqual({
      text: 'x',
      source: 'model',
      step: 4,
      drafted: 0,
      accepted: 0,
      logprob: null,
      t_ms: null,
    });
  });
  it('survives a broken or full store', () => {
    expect(chat.loadConversations({ getItem: () => '{' })).toEqual([]);
    expect(chat.loadConversations({ getItem: () => '{"a":1}' })).toEqual([]);
    expect(chat.loadConversations({ getItem: () => '[1,null,{"id":"x","messages":[]}]' })).toHaveLength(1);
    const c = (id: string): chat.Conversation => ({
      id,
      title: '',
      updated_ms: 0,
      settings: chat.DEFAULTS,
      messages: [],
    });
    let kept = '';
    const small = {
      setItem: (_: string, v: string) => {
        if (v.length > 300) throw new Error('QuotaExceededError');
        kept = v;
      },
    };
    expect(chat.saveConversations(small, ['1', '2', '3', '4', '5', '6'].map(c))).toBe(false);
    expect((JSON.parse(kept) as chat.Conversation[])[0]?.id).toBe('1');
    const never = {
      setItem: () => {
        throw new Error('blocked');
      },
    };
    expect(chat.saveConversations(never, [c('1')])).toBe(false);
  });
});
