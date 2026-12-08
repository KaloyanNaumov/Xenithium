import { describe, expect, it } from 'vitest';
import * as a from './access.ts';

describe('the name of an API key', () => {
  it('is how a client is listed, so it is short, plain and only used once', () => {
    expect(a.badKeyName('agent-runner', [])).toBeNull();
    expect(a.badKeyName('  ', [])).toContain('name of the client');
    expect(a.badKeyName('my agent', [])).toContain('letters, digits');
    expect(a.badKeyName('x'.repeat(41), [])).toContain('at most 40');
    expect(a.badKeyName('Agent-Runner', ['agent-runner'])).toContain('Another key');
  });
  it('cannot be one the console uses itself', () => {
    expect(a.badKeyName('bench', [])).toContain("console's own name");
    expect(a.badKeyName('chat@local', [])).toContain('letters, digits');
  });
  it('shows only its start', () => {
    expect(a.keyHint('xen-7Qf2abcdefghijkl')).toBe('xen-7Qf2…');
  });
});

describe('the console token', () => {
  it('is made of 32 random bytes, safe in a URL and a header', () => {
    const t = a.makeToken();
    expect(t).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(t).not.toBe(a.makeToken());
    expect(a.badToken(t)).toBeNull();
    expect(a.makeToken((b) => b.fill(255))).not.toMatch(/[+/=]/);
  });
  it('says why a token is too weak', () => {
    expect(a.badToken('short')).toContain('at least 16');
    expect(a.badToken('aaaaaaaaaaaaaaaaaaaa')).toContain('different characters');
    expect(a.badToken(' correct-horse-battery')).toContain('spaces at its start');
    expect(a.badToken('correct horse battery')).toContain('without spaces');
    expect(a.badToken('x1!'.repeat(100))).toContain('at most 256');
    expect(a.badToken('correct-horse-battery')).toBeNull();
  });
});

describe('what the browser keeps', () => {
  it("lists only the console's own keys", () => {
    const data = new Map([
      ['xenithium.chat/1', '[]'],
      ['other', 'x'.repeat(100)],
      ['xenithium.chat.overlay', '1'],
    ]);
    const keys = [...data.keys()];
    const store = {
      length: keys.length,
      key: (i: number) => keys[i] ?? null,
      getItem: (k: string) => data.get(k) ?? null,
    };
    expect(a.browserUse(store)).toEqual([
      { key: 'xenithium.chat.overlay', bytes: 46 },
      { key: 'xenithium.chat/1', bytes: 36 },
    ]);
  });
  it('writes sizes', () => {
    expect(a.bytesText(512)).toBe('512 B');
    expect(a.bytesText(1536)).toBe('1.5 KiB');
    expect(a.bytesText(5 * 1024 ** 2)).toBe('5.0 MiB');
    expect(a.bytesText(2 * 1024 ** 3)).toBe('2.0 GiB');
  });
});
