/** The console sign-in token: making one, judging one, and what the browser itself keeps. */

export const MIN_TOKEN = 16;

/** 32 random bytes as URL-safe text. getRandomValues also works over plain HTTP, unlike crypto.subtle. */
export function makeToken(
  random: (b: Uint8Array<ArrayBuffer>) => void = (b) => void crypto.getRandomValues(b),
): string {
  const bytes = new Uint8Array(32);
  random(bytes);
  return btoa(String.fromCharCode(...bytes))
    .replaceAll('+', '-')
    .replaceAll('/', '_')
    .replaceAll('=', '');
}

/** Why a token cannot be used, or null. */
export function badToken(token: string): string | null {
  if (token !== token.trim()) return 'Remove the spaces at its start or end.';
  if (token.length < MIN_TOKEN) return `Use at least ${MIN_TOKEN} characters.`;
  if (token.length > 256) return 'Use at most 256 characters.';
  if (!/^[\x21-\x7e]+$/.test(token)) return 'Use letters, digits and symbols, without spaces.';
  if (new Set(token).size < 6) return 'Use more different characters.';
  return null;
}

/** Names the console gives its own requests. */
const OWN_NAMES = ['bench', 'lab', 'chat'];

/** Why an API key cannot be called that, or null. The name is how Power and cost lists the client. */
export function badKeyName(name: string, taken: string[]): string | null {
  const n = name.trim();
  if (n === '') return 'Give it the name of the client that will use it.';
  if (n.length > 40) return 'Use at most 40 characters.';
  if (!/^[\w.-]+$/.test(n)) return 'Use letters, digits, dots, dashes and underscores.';
  if (OWN_NAMES.includes(n.toLowerCase())) return `"${n}" is the console's own name for its requests.`;
  if (taken.some((t) => t.toLowerCase() === n.toLowerCase())) return 'Another key has this name.';
  return null;
}

/** How a key is recognised in a list, without giving it away. */
export function keyHint(key: string): string {
  return `${key.slice(0, 8)}…`;
}

/** What this browser keeps, by key. Sizes are UTF-16, as browsers count them. */
export function browserUse(
  store: Pick<Storage, 'length' | 'key' | 'getItem'>,
): { key: string; bytes: number }[] {
  const out: { key: string; bytes: number }[] = [];
  for (let i = 0; i < store.length; i++) {
    const key = store.key(i);
    if (key?.startsWith('xenithium.'))
      out.push({ key, bytes: 2 * (key.length + (store.getItem(key)?.length ?? 0)) });
  }
  return out.sort((a, b) => a.key.localeCompare(b.key));
}

/** 1536 → "1.5 KiB" */
export function bytesText(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KiB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MiB`;
  return `${(n / 1024 ** 3).toFixed(1)} GiB`;
}
