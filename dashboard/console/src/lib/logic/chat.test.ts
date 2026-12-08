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
  it('counts words from accepted drafts', () => {
    const p = [piece('Decode ', 'model', 1), piece('bytes each ', 'draft', 2), piece('step ', 'model', 2)];
    expect(chat.draftedWords(p)).toEqual({ drafted: 2, total: 4 });
    expect(chat.stepsOf(p)).toBe(2);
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
      { kind: 'text', text: 'a' },
      { kind: 'text', text: 'b' },
      { kind: 'code', text: 'x = 1\n\ny', language: 'py' },
      { kind: 'text', text: 'c' },
    ]);
    expect(chat.blocks('a\n```\nhalf')).toEqual([
      { kind: 'text', text: 'a' },
      { kind: 'code', text: 'half', language: '' },
    ]);
  });
  it('keeps markup as text', () => {
    expect(chat.inline('a `<b>` **c** d')).toEqual([
      { text: 'a ', style: 'plain' },
      { text: '<b>', style: 'code' },
      { text: ' ', style: 'plain' },
      { text: 'c', style: 'bold' },
      { text: ' d', style: 'plain' },
    ]);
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
