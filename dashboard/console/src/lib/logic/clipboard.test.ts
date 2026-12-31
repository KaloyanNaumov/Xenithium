import { describe, expect, it } from 'vitest';
import { copyText, type CopyHost } from './clipboard.ts';

/** A document of the test's own: a textarea factory and a copy command that records what it saw. */
function fakeDoc(copyResult = true) {
  const made: {
    value: string;
    attrs: [string, string][];
    selected: boolean;
    range: [number, number] | null;
    style: Record<string, string>;
  }[] = [];
  const body: { children: unknown[] } = { children: [] };
  const doc = {
    createElement: (_name: string) => {
      const area = {
        value: '',
        attrs: [] as [string, string][],
        selected: false,
        range: null as [number, number] | null,
        style: {} as Record<string, string>,
        setAttribute: (k: string, v: string) => area.attrs.push([k, v]),
        select: () => (area.selected = true),
        setSelectionRange: (a: number, b: number) => (area.range = [a, b]),
      };
      made.push(area);
      return area;
    },
    execCommand: (_name: string) => {
      last = made.length > 0 ? made[made.length - 1] : undefined;
      return copyResult;
    },
    get body() {
      return {
        appendChild: (n: unknown) => body.children.push(n),
        removeChild: (n: unknown) => body.children.splice(body.children.indexOf(n), 1),
      };
    },
  };
  let last: (typeof made)[number] | undefined;
  return { doc, made, body, copied: () => last };
}

const asHost = (doc: unknown, clipboard?: CopyHost['clipboard']): CopyHost =>
  ({ clipboard, document: doc }) as unknown as CopyHost;

describe('copying from a console page', () => {
  it('uses the async clipboard where the browser has it', async () => {
    const written: string[] = [];
    const d = fakeDoc();
    const ok = await copyText('a code', asHost(d.doc, { writeText: async (t) => void written.push(t) }));
    expect(
      ok && written.join() === 'a code' && d.made.length === 0,
      'clipboard API present: it copies, no selection made',
    );
  });
  it('falls back to a selection copy on a plain-HTTP page', async () => {
    const d = fakeDoc();
    const ok = await copyText('a code', asHost(d.doc, undefined));
    const area = d.copied();
    expect(
      ok &&
        area?.value === 'a code' &&
        area.selected &&
        area.range?.[1] === 6 &&
        area.attrs.some(([k, v]) => k === 'readonly' && v === '') &&
        d.body.children.length === 0,
      'no clipboard API: a hidden read-only textarea, selected, copied, and taken out again',
    );
  });
  it('tries the selection when the clipboard refuses', async () => {
    const d = fakeDoc();
    const refused = {
      writeText: async () => {
        throw new Error('NotAllowedError');
      },
    };
    const ok = await copyText('a code', asHost(d.doc, refused));
    expect(ok && d.made.length === 1, 'a refused clipboard falls through to the selection copy');
  });
  it('says failed only when both ways fail', async () => {
    const d = fakeDoc(false);
    const ok = await copyText('a code', asHost(d.doc, undefined));
    expect(!ok, 'no clipboard, no copy command: false, and the textarea still leaves no trace');
    expect(d.body.children.length === 0, 'the failed path removes its textarea too');
  });
});
