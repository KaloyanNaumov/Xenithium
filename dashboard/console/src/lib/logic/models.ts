/** Which models the model bar shows without opening the whole list. */
import type { Model } from '../api/types.ts';

/** Before the bar has measured itself */
export const SHOWN = 4;
/** However wide the screen, more than this is a list to search, not a row to scan. */
export const MOST_SHOWN = 6;

/** How many cards of at least `card` px fit side by side in `width` px: one row, never fewer than one. */
export function fitting(width: number, card = 280, gap = 10): number {
  if (!(width > 0)) return SHOWN;
  return Math.max(1, Math.min(MOST_SHOWN, Math.floor((width + gap) / (card + gap))));
}

/**
 * Up to `n`, in their own order so none moves when another is chosen. Models that can be served come
 * first. The chosen one is always among them, and so is the one being served while there is room.
 */
export function shownModels(
  models: Model[],
  chosen: string | null,
  n = SHOWN,
  serving: string | null = null,
): Model[] {
  const order = [...models.filter((m) => m.servable), ...models.filter((m) => !m.servable)];
  const keep: Model[] = [];
  for (const id of [chosen, serving]) {
    const m = order.find((x) => x.id === id);
    if (m && !keep.includes(m)) keep.push(m);
  }
  const room = Math.max(1, n);
  const picked = new Set(keep.slice(0, room));
  for (const m of order) if (picked.size < room) picked.add(m);
  return order.filter((m) => picked.has(m));
}
