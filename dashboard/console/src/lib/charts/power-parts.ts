/** The parts of the day's power, bottom to top, in their data-role colours. */
import { token } from '../../design/tokens.gen.ts';

export const POWER_PARTS = [
  { key: 'idle_w', split: 'idle', label: 'idle', colour: token['data-other'] },
  { key: 'decode_w', split: 'decode', label: 'decode', colour: token['data-decode-model'] },
  { key: 'restore_w', split: 'restore', label: 'cache restore', colour: token['data-kv-cache'] },
  { key: 'prefill_w', split: 'prefill', label: 'prefill', colour: token['data-weights-prompts'] },
  { key: 'host_w', split: 'host', label: 'host', colour: token['data-tint-host'] },
] as const;

const ORDER = ['prefill', 'restore', 'decode', 'idle', 'host'];

/** The same parts in the order legends list them. */
export const LEGEND_PARTS = [...POWER_PARTS].sort((a, b) => ORDER.indexOf(a.split) - ORDER.indexOf(b.split));
