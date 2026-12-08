/**
 * Fixtures for the fake. All numbers are illustrative: they follow the reference screens,
 * not any measurement. Setting keys other than the ones AGENTS.md names are placeholders.
 */
import type {
  BenchEstimate,
  BenchPhaseStep,
  BenchPreset,
  BenchRun,
  BenchSpec,
  BenchSuiteOption,
  Catalogue,
  LabExperiment,
  Machine,
  Model,
  Preset,
  SettingDef,
  SettingValues,
  SimpleBenchSpec,
  SlotInfo,
} from '../../src/lib/api/types.ts';
import { scenarios } from './scenarios.ts';

export const machine: Machine = {
  hostname: 'arc-box',
  cards: ['0000:03:00.0', '0000:04:00.0', '0000:83:00.0', '0000:84:00.0'].map((pci, index) => ({
    index,
    name: 'Intel Arc Pro B70',
    short: 'B70',
    pci,
    vram_gib: 32,
    usable_gib: 31,
    read_gb_s: 604,
    power_cap_w: 220,
  })),
  ram_gib: 251,
  engine: { version: '0.9.0', commit: '9e542a1' },
};

export const FLASH = 'qwen38-flash-next';
export const SWIFT = 'qwen38-27b-swift15';
const FLASH_W = '7d2f9c41e08b6a55d3f1c2907be4418a6f0d92c7e1b35a84f6029d7c8e13ab40';
const SWIFT_W = '5c1e9a4f20d7b86e1f93c05da7428e61bb0c3f95d2e84a7716fc09e3d5a8b214';

export const models: Model[] = [
  {
    id: FLASH,
    arch: 'qwen3x',
    path: '~/models/qwen38-flash-next',
    settings_file: 'models/qwen38-flash-next.env',
    weights_id: FLASH_W,
    size_gb: 41.2,
    max_context_tokens: 1048576,
    cards: 4,
    servable: true,
    reason: null,
  },
  {
    id: SWIFT,
    arch: 'qwen35',
    path: '~/models/swift15',
    settings_file: 'models/qwen38-27b-swift15.env',
    weights_id: SWIFT_W,
    size_gb: 14.2,
    max_context_tokens: 262144,
    cards: 2,
    servable: true,
    reason: null,
  },
  {
    id: 'llava-next-13b',
    arch: 'llava',
    path: '~/models/llava-next-13b',
    settings_file: 'models/llava-next-13b.env',
    weights_id: null,
    size_gb: 26.1,
    max_context_tokens: 4096,
    cards: 1,
    servable: false,
    reason: 'the engine cannot serve the llava architecture',
  },
];

/** For the many-models scenario: a machine with a shelf of models, some the engine cannot serve. */
export const moreModels: Model[] = (
  [
    ['qwen38-flash-lite', 'qwen3x', 18.4, 1048576, 2, null],
    ['qwen38-flash-next-int4', 'qwen3x', 22.7, 1048576, 2, null],
    ['qwen38-coder-flash', 'qwen3x', 41.6, 524288, 4, null],
    ['qwen38-9b-swift15', 'qwen35', 5.1, 262144, 1, null],
    ['qwen38-27b-swift15-int4', 'qwen35', 8.3, 262144, 1, null],
    ['qwen38-72b-swift15', 'qwen35', 39.8, 262144, 4, null],
    ['gemma-4-27b-it', 'gemma4', 16.9, 131072, 2, null],
    ['gemma-4-12b-it', 'gemma4', 7.6, 131072, 1, null],
    ['llama-5-scout-48b', 'llama5', 31.2, 524288, 4, null],
    ['llama-5-8b-instruct', 'llama5', 4.9, 131072, 1, null],
    ['mistral-medium-4-62b', 'mistral4', 36.4, 262144, 4, null],
    ['mistral-small-4-24b', 'mistral4', 14.1, 131072, 2, null],
    [
      'deepseek-v4-lite',
      'deepseek4',
      92.5,
      163840,
      4,
      'needs 92.5 GB, more than the 4 cards hold with a KV pool',
    ],
    ['whisper-large-v4', 'whisper', 3.2, 448, 1, 'the engine cannot serve the whisper architecture'],
    ['flux-2-dev', 'flux', 23.8, 512, 1, 'the engine cannot serve the flux architecture'],
  ] as const
).map(([id, arch, size, ctx, cards, reason]) => ({
  id,
  arch,
  path: `~/models/${id}`,
  settings_file: `models/${id}.env`,
  weights_id: null,
  size_gb: size,
  max_context_tokens: ctx,
  cards,
  servable: reason === null,
  reason,
}));

function setting(
  key: string,
  name: string,
  group: string,
  over: Partial<SettingDef> & Pick<SettingDef, 'type' | 'default'>,
): SettingDef {
  return {
    key,
    name,
    group,
    unit: null,
    values: [],
    custom: false,
    folder_list: false,
    min: null,
    max: null,
    help: '',
    gives: '',
    takes: '',
    output: 'Nothing. Replies are identical.',
    memory: '',
    inexact_values: [],
    labels: {},
    format: null,
    role: null,
    relevant: true,
    irrelevant_reason: null,
    depends_on_checkpoint: false,
    in_plan: true,
    restart: true,
    ...over,
  };
}

const GROUPS = [
  'Model and network',
  'Capacity and memory',
  'Speculative decoding',
  'Prompt processing and cache',
  'Queue',
  'Power',
  'Tracing',
  'Adapters',
];
const [NET, CAP, SPEC, PROMPT, QUEUE, POWER, TRACING, ADAPTERS] = GROUPS as [
  string,
  string,
  string,
  string,
  string,
  string,
  string,
  string,
];

export function catalogue(modelId: string): Catalogue {
  const flash = modelId === FLASH;
  const no = (reason: string) => ({ relevant: false, irrelevant_reason: reason });
  const settings: SettingDef[] = [
    setting('XEN_MODEL', 'Model', NET, {
      type: 'path',
      default: modelId,
      custom: true,
      in_plan: false,
      help: 'The checkpoint folder to serve.',
      gives: 'Choose another checkpoint of this model.',
      labels: {},
    }),
    setting('XEN_TP', 'Cards', NET, {
      type: 'int',
      default: flash ? '4' : '2',
      values: ['1', '2', '4'],
      labels: { '1': '1', '2': '2, tensor parallel', '4': '4, tensor parallel' },
      help: 'How many cards share the model. Every card holds a part of every layer.',
      gives: 'More bandwidth per step and more VRAM for KV.',
      takes: 'Time for the exchange between cards at each layer.',
    }),
    setting('XEN_ADDR', 'Address', NET, {
      type: 'text',
      default: '0.0.0.0:8000',
      custom: true,
      in_plan: false,
      help: 'Where the server listens. 0.0.0.0 accepts requests from the whole network, and the server has no sign-in.',
      gives: 'Reachable from other machines.',
      takes: 'Anyone who reaches the port can use the model.',
    }),
    setting('XEN_SLOTS', 'Streams at once', CAP, {
      type: 'int',
      default: '4',
      values: ['1', '2', '4', '8', '12', '16'],
      help: 'How many requests are decoded together. More requests wait in the queue.',
      gives: 'More tokens per second for all streams together when several requests run at once.',
      takes: 'Speed of each single stream. Every slot keeps its own state and drafter context.',
      output: "Nothing. A request's reply does not depend on what else runs.",
    }),
    setting('XEN_MAX_CONTEXT', 'Max context', CAP, {
      type: 'int',
      unit: 'tokens',
      default: '262144',
      values: ['32768', '65536', '131072', '262144', '524288', '1048576'],
      custom: true,
      min: 1024,
      max: models.find((m) => m.id === modelId)?.max_context_tokens ?? 262144,
      help: 'The longest conversation the server accepts, prompt and reply together.',
      gives: 'Longer conversations and documents.',
      takes: 'Nothing directly, since the pool is shared. The pool must hold at least one full context.',
    }),
    setting('XEN_KV_POOL_TOKENS', 'KV pool', CAP, {
      type: 'int',
      unit: 'tokens',
      default: 'auto',
      values: ['262144', '524288', '786432', '1048576', '1310720'],
      custom: true,
      min: 65536,
      help: 'Tokens of KV cache shared by all streams. A conversation takes pages as it grows, so the pool decides how many long conversations fit side by side before one has to wait.',
      gives: 'Fewer waits when long agent runs overlap.',
      takes: '',
    }),
    setting('XEN_KV', 'KV precision', CAP, {
      type: 'enum',
      default: 'int8',
      values: ['bf16', 'int8', 'int8-v4'],
      inexact_values: ['int8', 'int8-v4'],
      help: 'Precision of the KV cache. It decides how many tokens fit in the pool and how many bytes each step reads.',
      gives:
        'int8 holds twice the tokens of bf16. int8-v4 holds about 1.3 × the tokens of int8 and speeds up long conversations.',
      takes: 'int8-v4: slower prompts, and draft trees fall back to chains.',
      output: 'int8 and int8-v4 change output slightly. bf16 is the reference.',
    }),
    setting('XEN_RESERVE_GIB', 'VRAM kept free', CAP, {
      type: 'float',
      unit: 'GiB',
      default: '0.5',
      values: ['0.25', '0.5', '1', '2'],
      custom: true,
      min: 0,
      max: 16,
      help: 'VRAM left unused on each card, for the driver and other programs.',
      gives: 'Room for other GPU programs.',
      takes: 'KV pool.',
    }),
    setting('XEN_HOT', 'Hot experts in VRAM', CAP, {
      type: 'int',
      default: '',
      values: [''],
      custom: true,
      min: 0,
      labels: { '': 'auto (as many as fit)' },
      help: 'MoE models: how many routed experts live in GPU memory (hot), counted over all layers. The others stay in pinned host RAM.',
      gives: 'More hot experts: decode and prompt reading speed.',
      takes: 'More hot experts: VRAM, so a smaller KV pool.',
      ...(flash ? {} : no('this model has no experts')),
    }),
    setting('XEN_MTP', 'MTP drafter', SPEC, {
      type: 'path',
      default: '/models/qwen38-flash-next-mtp',
      values: ['', '/models/qwen38-flash-next-mtp'],
      custom: true,
      folder_list: true,
      labels: {
        '': 'off',
        '/models/qwen38-flash-next-mtp': 'qwen38-flash-next-mtp · 0.6 GiB',
      },
      depends_on_checkpoint: true,
      help: "Draft the next tokens with the model's own MTP layer, for the model to check.",
      gives: 'Decode speed: more tokens accepted per step.',
      takes: '0.6 GiB per card for the drafter.',
      output: 'Nothing. Every token is verified by the model.',
      ...(flash ? {} : no('this model drafts with DSpine or DFlash, not an MTP layer')),
    }),
    setting('XEN_MTP_DEPTH', 'MTP draft depth', SPEC, {
      type: 'int',
      default: '3',
      values: ['1', '2', '3'],
      help: 'How many tokens the MTP layer drafts per step.',
      gives: 'More accepted tokens per step when the text is easy to guess.',
      takes: 'Step time: each extra draft is verified whether it is accepted or not.',
      output: 'Nothing. Every token is verified by the model.',
      ...(flash ? {} : no('this model drafts with DSpine or DFlash, not an MTP layer')),
    }),
    setting('XEN_DRAFTER', 'Drafter', SPEC, {
      type: 'enum',
      default: 'DSpine b16',
      values: ['MTP', 'DFlash 2', 'DSpine b16'],
      depends_on_checkpoint: true,
      help: 'The model that guesses the next tokens for the big model to check.',
      gives: 'Decode speed: more tokens accepted per step. DSpine drafts up to 15.',
      takes: 'VRAM per card for the drafter and its context in every slot.',
      output: 'Nothing. Every token is verified by the model.',
      ...(flash ? no('Flash-Next drafts with its own MTP layer') : {}),
    }),
    setting('XEN_DRAFTER_MODEL', 'DFlash drafter', SPEC, {
      type: 'path',
      default: '',
      values: ['', '/models/qwen38-27b-dspine-b16', '/models/qwen38-27b-dflash2'],
      custom: true,
      folder_list: true,
      labels: {
        '': 'MTP layer',
        '/models/qwen38-27b-dspine-b16': 'qwen38-27b-dspine-b16 · 3.4 GiB',
        '/models/qwen38-27b-dflash2': 'qwen38-27b-dflash2 · 2.1 GiB',
      },
      depends_on_checkpoint: true,
      help: 'A separate block drafter, alone or beside the MTP drafter.',
      gives: 'Decode speed: more tokens accepted per step.',
      takes: 'VRAM per card for the drafter and its context in every slot.',
      output: 'Nothing. Every token is verified by the model.',
    }),
    setting('XEN_DRAFTER_TREE', 'Draft tree', SPEC, {
      type: 'int',
      default: '7',
      values: ['0', '7'],
      help: 'Guess a small tree of alternatives instead of one line, and keep the longest branch the model agrees with.',
      gives: 'Decode speed at few streams.',
      takes: 'Nothing. Needs an int8 or bf16 KV cache.',
      output: 'Nothing. Every token is verified by the model.',
      ...(flash ? no('Flash-Next drafts chains with its MTP layer') : {}),
    }),
    setting('XEN_PREFILL_CHUNK', 'Prompt chunk', PROMPT, {
      type: 'int',
      default: flash ? '4096' : '2048',
      values: ['2048', '4096', '8192'],
      help: 'How many prompt tokens one prefill call reads.',
      gives: 'Prompt reading speed on long prompts.',
      takes: 'VRAM for the prompt buffers.',
    }),
    setting('XEN_PREFILL_W4', 'Prompt matmul numerics', PROMPT, {
      type: 'enum',
      default: 'a8',
      values: ['a8', 'dequant', 'exact'],
      inexact_values: ['a8', 'dequant'],
      help: 'Arithmetic of the int4 matrices while a prompt is read.',
      gives: 'a8 is the largest single gain for prompts: int8 activations run DPAS at twice the rate.',
      takes: 'a8 takes 0.18 GiB per card for its buffers.',
      output: 'a8 and dequant change output slightly. exact matches decode.',
    }),
    setting('XEN_PREFIX_CACHE', 'Prefix cache', PROMPT, {
      type: 'float',
      unit: 'GiB',
      default: '24',
      values: ['off', '8', '24', '48'],
      custom: true,
      min: 1,
      labels: { off: 'off' },
      format: 'on, {} GiB host RAM',
      help: 'Remember finished conversations in host RAM, so the next turn reads only what is new.',
      gives: 'Time to first token on every later turn.',
      takes: 'Host RAM for snapshots, and staging buffers in VRAM.',
      output: 'Nothing when a request runs alone.',
    }),
    setting('XEN_QUEUE_LIMIT', 'Queue limit', QUEUE, {
      type: 'int',
      default: '64',
      values: ['0', '16', '64', '256'],
      custom: true,
      min: 0,
      max: 65536,
      in_plan: false,
      help: 'How many requests may wait. The next one is refused.',
      gives: 'Bursts wait instead of failing.',
      takes: 'Waiting time for the last ones in the queue.',
    }),
    setting('XEN_QUEUE_TIMEOUT', 'Queue timeout', QUEUE, {
      type: 'int',
      unit: 's',
      default: '120',
      values: ['30', '120', '600'],
      custom: true,
      min: 1,
      max: 86400,
      in_plan: false,
      help: 'How long a request may wait before it is refused.',
      gives: 'Slow requests get an answer.',
      takes: 'Clients learn later that the server is full.',
    }),
    setting('XEN_POWER_CAP_W', 'Power cap', POWER, {
      type: 'int',
      unit: 'W',
      default: 'off',
      values: ['off', '160', '180', '200'],
      custom: true,
      min: 50,
      max: 600,
      labels: { off: 'off, cards as they are' },
      role: 'power_cap',
      in_plan: false,
      help: 'The most power each card may draw. Off leaves the cards at the limit they already have.',
      gives: 'A smaller electricity bill and less heat.',
      takes: 'Speed whenever a card would draw more than the cap.',
    }),
    setting('XEN_TRACE', 'Request tracing', TRACING, {
      type: 'enum',
      default: 'light',
      values: ['off', 'light', 'full'],
      in_plan: false,
      help: "The most a request may ask to record of itself, for the Lab's request trace. Requests ask; this caps them.",
      gives:
        'light: tokens, cache reuse, router picks, the top 64 scores, sampling, the draft check and kernel times. full: all of light, plus embeddings, residual size per layer, attention top keys per head and the change of each Gated DeltaNet state.',
      takes:
        '~ 2% step time at light, ~ 12 to 15% at full, on traced steps only; every stream in such a step waits for it. Nothing when no request asks.',
      output: 'Nothing. Bit-exact: the trace only reads.',
      memory:
        '~ 64 MiB of host RAM for the trace ring at light. Full adds ~ 6 MiB of VRAM per card from the reserve and a 512 MiB ring.',
    }),
    // A category neither model reads anything of: it folds into one line.
    setting('XEN_LORA', 'Adapter', ADAPTERS, {
      type: 'path',
      default: '',
      custom: true,
      in_plan: false,
      help: 'A LoRA adapter applied over the weights at load.',
      gives: 'A tuned model without a second copy of its weights.',
      takes: 'VRAM for the adapter on every card.',
      ...no('this model has no adapter support'),
    }),
  ];
  return {
    groups: GROUPS,
    settings,
    aliases: { XEN_BATCH: 'XEN_SLOTS', XEN_KV_TYPE: 'XEN_KV', XEN_SPEC_TREE: 'XEN_DRAFTER_TREE' },
    removed: { XEN_USE_GRAPH: 'no longer read: command graphs are always on since engine 0.8' },
  };
}

export const savedValues: Record<string, SettingValues> = {
  [FLASH]: {
    XEN_SLOTS: '16',
    XEN_MAX_CONTEXT: '262144',
    XEN_KV_POOL_TOKENS: '524288',
    XEN_KV: 'int8',
    XEN_MTP_DEPTH: '3',
    XEN_PREFILL_CHUNK: '4096',
    XEN_PREFILL_W4: 'a8',
    XEN_PREFIX_CACHE: '24',
    // A lab machine: the reference trace is captured at full.
    XEN_TRACE: 'full',
  },
  [SWIFT]: { XEN_SLOTS: '4', XEN_MAX_CONTEXT: '262144', XEN_KV: 'int8', XEN_DRAFTER: 'DSpine b16' },
  'llava-next-13b': {},
};

/* ---------- live slots ---------- */

const s = (
  slot: number,
  id: string,
  state: SlotInfo['state'],
  tokens: number,
  tok_s: number | null,
  tps: number | null,
  client: string,
): SlotInfo => ({
  slot,
  request_id: `chatcmpl-${id}`,
  state,
  tokens,
  context_tokens: 262144,
  tok_s,
  tokens_per_step: tps,
  ttft_ms: state === 'prefill' ? null : 310,
  client,
  prefill_tokens: state === 'prefill' ? tokens : null,
  prefill_total_tokens: state === 'prefill' ? Math.round(tokens / 0.4502) : null,
});

export const slots: SlotInfo[] = [
  s(0, '9f2a', 'decode', 41210, 212, 2.4, 'agent-runner'),
  s(1, '77c1', 'decode', 8902, 196, 2.2, 'agent-runner'),
  s(2, 'a03e', 'prefill', 118400, null, null, 'docs-qa'),
  s(3, '5b19', 'decode', 2315, 204, 2.5, 'webui'),
  s(4, 'e4d0', 'decode', 63877, 181, 2.1, 'agent-runner'),
  s(5, '1c8b', 'decode', 15044, 190, 2.3, 'docs-qa'),
  s(6, '0d6f', 'decode', 590, 221, 2.6, 'webui'),
  s(7, 'c7aa', 'decode', 27331, 187, 2.3, 'agent-runner'),
  s(8, '8e51', 'parked', 12480, null, null, 'webui'),
];

/* ---------- presets and runs ---------- */

const day = (d: number, h = 12, m = 0) => new Date(2026, 10, d, h, m).getTime();
const here = { cards: 4, gpu: 'Arc Pro B70', vram_gib: 32 };

function preset(over: Partial<Preset> & Pick<Preset, 'id' | 'source' | 'name' | 'settings'>): Preset {
  return {
    description: null,
    tag: null,
    file_name: null,
    saved_at_ms: null,
    run_id: null,
    hidden: false,
    foreign_model: null,
    model: null,
    machine: null,
    engine: null,
    results: null,
    ...over,
  };
}

const flashModel = { id: FLASH, arch: 'qwen3x', weights_id: FLASH_W };
const swiftModel = { id: SWIFT, arch: 'qwen35', weights_id: SWIFT_W };

const streamsOf = (r: BenchRun) =>
  r.results.streams.flatMap(({ streams, all_tok_s }) => (all_tok_s === null ? [] : [{ streams, all_tok_s }]));

function bench(
  id: number,
  name: string,
  presetName: string,
  values: SettingValues,
  all: number[],
  tps: number,
  at: number,
  over: Partial<BenchRun> = {},
): BenchRun {
  return {
    id,
    name,
    preset: presetName,
    imported: false,
    file_name: null,
    model: { id: FLASH, weights_id: FLASH_W },
    corpus: { id: 'code-docs', name: 'code + docs', size: 'medium', hash: '3f9a11c2' },
    bench: { name: 'Full', prompt_tokens: 2048, output_tokens: 512, repeats: 3 },
    machine: { cards: 4, gpu: 'Arc Pro B70', power_cap_w: 220 },
    engine: { version: '0.9.0', commit: '9e542a1' },
    settings_hash: `b91c${id}`,
    settings: values,
    finished_at_ms: at,
    exact: false,
    results: {
      streams: [1, 2, 4, 8, 16].flatMap((n, i) => {
        const v = all[i];
        // The server's decode rate leaves out prompt reading: above the end-to-end figure, more so with more streams.
        return v === undefined
          ? []
          : [
              {
                streams: n,
                all_tok_s: v,
                per_stream_tok_s: v / n,
                decode_tok_s: Math.round(v * (1 + 0.06 * (i + 1))),
              },
            ];
      }),
      tokens_per_step: tps,
      accepted_per_step: Math.round((tps - 1) * 100) / 100,
      ttft_p95_s: 0.86,
      energy_cost_per_1m_output: 0.043,
    },
    ...over,
  };
}

const flashBase = savedValues[FLASH] ?? {};

export const runs: BenchRun[] = [
  bench(
    151,
    'Run 151 · MTP depth 2',
    'Run 151 · MTP depth 2',
    { ...flashBase, XEN_MTP_DEPTH: '2' },
    [198, 370, 612, 1032, 1648],
    2.02,
    day(22, 18, 40),
    {
      results: {
        streams: [198, 370, 612, 1032, 1648].map((v, i) => ({
          streams: 2 ** i,
          all_tok_s: v,
          per_stream_tok_s: v / 2 ** i,
        })),
        tokens_per_step: 2.02,
        accepted_per_step: 1.02,
        ttft_p95_s: 0.84,
        energy_cost_per_1m_output: 0.042,
      },
    },
  ),
  bench(150, 'Balanced', 'Balanced', flashBase, [187, 352, 590, 1010, 1690], 2.31, day(22, 17, 55)),
  bench(
    148,
    'Run 148 · chunk 8,192',
    'Run 148 · chunk 8,192',
    { ...flashBase, XEN_PREFILL_CHUNK: '8192' },
    [189, 355, 594, 1019, 1702],
    2.3,
    day(21, 22, 10),
  ),
  bench(146, 'Balanced', 'Balanced', flashBase, [171, 318, 521, 840, 1240], 2.18, day(21, 20, 2), {
    corpus: { id: 'long-docs', name: 'long documents', size: 'medium', hash: 'c10477de' },
  }),
  bench(
    412,
    'bench-run-0412.json',
    'bench-run-0412.json',
    { ...flashBase, XEN_SLOTS: '8', XEN_KV: 'int8-v4' },
    [158, 270, 388, 472, 540],
    2.9,
    0,
    {
      imported: true,
      file_name: 'bench-run-0412.json',
      finished_at_ms: null,
      machine: { cards: 2, gpu: 'Arc Pro B60', power_cap_w: 200 },
      engine: { version: '0.8.4', commit: '7d02c4f' },
    },
  ),
];

const runBy = (id: number) => runs.find((r) => r.id === id) as BenchRun;

export const presets: Record<string, Preset[]> = {
  [FLASH]: [
    preset({
      id: 'builtin:flash:exact',
      source: 'builtin',
      name: 'Exact',
      tag: 'bit-exact',
      description: 'bf16 KV and exact prompt maths: output matches a plain run bit for bit.',
      settings: { XEN_SLOTS: '16', XEN_KV: 'bf16', XEN_PREFILL_W4: 'exact', XEN_MTP_DEPTH: '3' },
    }),
    preset({
      id: 'builtin:flash:balanced',
      source: 'builtin',
      name: 'Balanced',
      tag: 'default',
      description: 'The default: MTP drafting three tokens deep, int8 KV, int8 prompt maths.',
      settings: { ...flashBase },
    }),
    preset({
      id: 'builtin:flash:fastest',
      source: 'builtin',
      name: 'Fastest for one user',
      tag: '1 stream',
      description: 'One stream with the largest prompt chunk: the quickest single conversation.',
      settings: { ...flashBase, XEN_SLOTS: '1', XEN_PREFILL_CHUNK: '8192' },
    }),
    preset({
      id: 'builtin:flash:docs',
      source: 'builtin',
      name: 'Long documents',
      tag: '4 streams',
      description: 'Four streams with int8-v4 KV, so long contexts fit side by side.',
      settings: { ...flashBase, XEN_SLOTS: '4', XEN_KV: 'int8-v4', XEN_KV_POOL_TOKENS: '1048576' },
    }),
    preset({
      id: 'user:flash:agents',
      source: 'user',
      name: 'Agent fleet 24/7',
      saved_at_ms: day(20),
      model: flashModel,
      machine: here,
      settings: { ...flashBase, XEN_MAX_CONTEXT: '131072', XEN_QUEUE_LIMIT: '256' },
    }),
    preset({
      id: 'bench:151',
      source: 'bench',
      name: 'Run 151 · MTP depth 2',
      saved_at_ms: day(22, 18, 40),
      run_id: 151,
      model: flashModel,
      machine: here,
      engine: { commit: '9e542a1' },
      settings: { XEN_MTP_DEPTH: '2', XEN_PREFILL_CHUNK: '8192', XEN_SLOTS: '12' },
      results: { corpus: 'code + docs', run_id: 151, tokens_per_step: 2.02, streams: streamsOf(runBy(151)) },
    }),
    preset({
      id: 'bench:148',
      source: 'bench',
      name: 'Run 148 · chunk 8,192',
      saved_at_ms: day(21, 22, 10),
      run_id: 148,
      model: flashModel,
      machine: here,
      engine: { commit: '9e542a1' },
      settings: { XEN_PREFILL_CHUNK: '8192' },
      results: { corpus: 'code + docs', run_id: 148, tokens_per_step: 2.3, streams: streamsOf(runBy(148)) },
    }),
    preset({
      id: 'import:0412',
      source: 'import',
      name: 'bench-run-0412.json',
      file_name: 'bench-run-0412.json',
      saved_at_ms: day(23),
      model: { id: FLASH, weights_id: '7d2f9c41…' },
      machine: { cards: 2, gpu: 'Arc Pro B60', vram_gib: 24 },
      engine: { commit: '7d02c4f' },
      settings: { XEN_BATCH: '8', XEN_KV: 'int8-v4', XEN_DRAFTER_TREE: '7', XEN_USE_GRAPH: '1' },
      results: { corpus: 'code + docs', run_id: 412, tokens_per_step: 2.9, streams: streamsOf(runBy(412)) },
    }),
  ],
  [SWIFT]: [
    preset({
      id: 'builtin:swift:exact',
      source: 'builtin',
      name: 'Exact',
      tag: 'bit-exact',
      description: 'Output matches a plain run bit for bit: bf16 KV and exact prompt maths.',
      settings: { XEN_KV: 'bf16', XEN_PREFILL_W4: 'exact' },
    }),
    preset({
      id: 'builtin:swift:balanced',
      source: 'builtin',
      name: 'Balanced',
      tag: 'default',
      description: 'The default: int8 KV and int8 prompt maths, with small numeric changes to output.',
      settings: { ...savedValues[SWIFT] },
    }),
    preset({
      id: 'user:swift:docs',
      source: 'user',
      name: 'Docs QA, 8 streams',
      saved_at_ms: day(20),
      model: swiftModel,
      machine: { ...here, cards: 2 },
      settings: { XEN_SLOTS: '8', XEN_PREFILL_CHUNK: '4096' },
    }),
  ],
  'llava-next-13b': [],
};

/* ---------- benchmark presets ---------- */

export const corpora = [
  { id: 'code-docs', name: 'code + docs', hash: '3f9a11c2' },
  { id: 'long-docs', name: 'long documents', hash: 'c10477de' },
];

export const benchPresets: Omit<BenchPreset, 'minutes' | 'unestimated' | 'cannot_run' | 'peak_streams'>[] = [
  {
    id: 'builtin:quick',
    source: 'builtin',
    name: 'Quick',
    spec: {
      corpus_id: 'code-docs',
      streams: [1, 2, 4, 8, 16],
      prompt_tokens: 2048,
      output_tokens: 256,
      depths_tokens: [8192],
      repeats: 1,
    },
  },
  {
    id: 'builtin:full',
    source: 'builtin',
    name: 'Full',
    spec: {
      corpus_id: 'code-docs',
      streams: [1, 2, 4, 8, 16],
      prompt_tokens: 2048,
      output_tokens: 512,
      depths_tokens: [8192, 32768, 131072],
      repeats: 3,
    },
  },
];

/** The bench's suites as GET /api/bench/options lists them (tools/bench/registry.cpp). */
export const suites: BenchSuiteOption[] = [
  {
    id: 'quick',
    about: 'A first look: every headline number once.',
    minutes: 3,
    steps: [
      { scenario: 'decode', params: { passes: '1' } },
      { scenario: 'concurrency', params: { levels: '1,4,8', requests: '16' } },
      { scenario: 'prefill', params: { depths: '2000,8000,32000', runs: '1' } },
      { scenario: 'deep-decode', params: { depths: '32000', repeats: '1' } },
    ],
  },
  {
    id: 'standard',
    about:
      'The numbers to quote for a build: decode, concurrency, prefill to 128K, decode at depth, an agent session, answer quality.',
    minutes: 13,
    steps: [
      { scenario: 'decode', params: {} },
      { scenario: 'concurrency', params: {} },
      { scenario: 'prefill', params: { depths: '2000,8000,32000,64000,128000' } },
      { scenario: 'deep-decode', params: { depths: '32000,109000' } },
      { scenario: 'turns', params: {} },
      { scenario: 'structured', params: {} },
      { scenario: 'quality', params: {} },
    ],
  },
  {
    id: 'long',
    about: 'Long contexts: prefill to 250K, decode at depth, the needle, a long agent session.',
    minutes: 13,
    steps: [
      { scenario: 'prefill', params: { depths: '32000,64000,128000,250000' } },
      { scenario: 'deep-decode', params: {} },
      { scenario: 'needle', params: {} },
      { scenario: 'turns', params: { start_tokens: '64000' } },
    ],
  },
  {
    id: 'check',
    about:
      "Is the output still right: answer quality, financial statements, the needle to the context's end, reply repeatability, schema output, image input, tool calls.",
    minutes: 8,
    steps: ['quality', 'finance', 'needle', 'repeat', 'structured', 'vision', 'tool-calls'].map(
      (scenario) => ({
        scenario,
        params: {},
      }),
    ),
  },
];

/** The phases a simple spec runs, as the console maps it (bench_spec.cpp simple_phases). */
export function stepsOfSimple(spec: SimpleBenchSpec): BenchPhaseStep[] {
  const repeats = String(spec.repeats);
  const depths = spec.depths_tokens.join(',');
  return [
    { scenario: 'decode', title: 'Decode', params: { passes: repeats } },
    ...(spec.streams.some((n) => n > 1)
      ? [
          {
            scenario: 'concurrency',
            title: 'Concurrency sweep',
            params: { levels: spec.streams.join(','), requests: String(8 * spec.repeats) },
          },
        ]
      : []),
    ...(spec.depths_tokens.length > 0
      ? [
          { scenario: 'prefill', title: 'Prefill by depth', params: { depths, runs: repeats } },
          {
            scenario: 'deep-decode',
            title: 'Decode at depth',
            params: { depths, repeats, reply_tokens: String(spec.output_tokens) },
          },
        ]
      : []),
  ];
}

/** The scenarios the fake's estimate has a made-up model for, as the console's has a real one. */
const ESTIMATED = ['decode', 'concurrency', 'prefill', 'deep-decode'];

/** A made-up estimate: the real one comes from the launcher, which knows the model's speed. */
export function estimate(spec: BenchSpec): BenchEstimate {
  const peak_streams = peakStreams(spec);
  if (!('steps' in spec)) return { minutes: estimateMinutes(spec), unestimated: [], peak_streams };
  const timed = spec.steps.filter((s) => ESTIMATED.includes(s.scenario)).length;
  const unestimated = [...new Set(spec.steps.map((s) => s.scenario).filter((id) => !ESTIMATED.includes(id)))];
  return { minutes: Math.max(1, 2 * timed), unestimated, peak_streams };
}

/** The parameter that sets a scenario's requests in flight, and the requests beside them (tools/launch/web/bench_steps.cpp). */
const STREAM_COUNTS: Record<string, { key: string; beside: number }> = {
  concurrency: { key: 'levels', beside: 0 },
  rag: { key: 'concurrency', beside: 0 },
  'chat-sessions': { key: 'users', beside: 0 },
  autocomplete: { key: 'developers', beside: 0 },
  'long-agents': { key: 'agents', beside: 0 },
  burst: { key: 'requests', beside: 0 },
  'late-arrival': { key: 'streams', beside: 1 },
  mixed: { key: 'short_streams', beside: 1 },
  'prefill-decode': { key: 'decoders', beside: 1 },
};

/** The most requests any step has in flight at once; a simple spec's are its stream counts. */
export function peakStreams(spec: BenchSpec): number {
  if (!('steps' in spec)) return Math.max(1, ...spec.streams);
  const counts = spec.steps.map((step) => {
    const count = STREAM_COUNTS[step.scenario];
    if (!count) return 1;
    const own = scenarios
      .find((s) => s.id === step.scenario)
      ?.params.find((p) => p.key === count.key)?.default;
    const values = (step.params[count.key] ?? own ?? '1').split(',').map(Number);
    return Math.max(...values) + count.beside;
  });
  return Math.max(1, ...counts);
}

function estimateMinutes(spec: SimpleBenchSpec): number {
  const streams = spec.streams.length * 0.9 * (spec.output_tokens / 256) * (0.5 + spec.prompt_tokens / 4096);
  const depths = spec.depths_tokens.reduce((m, d) => m + 1 + d / 65536, 0);
  const corpus = spec.corpus_id === 'long-docs' ? 2 : 1;
  return Math.max(1, Math.round(spec.repeats * corpus * (streams + depths)));
}

/* ---------- lab ---------- */

export const experiments: LabExperiment[] = [
  {
    id: 'exp-12',
    model_id: FLASH,
    name: 'KV precision',
    key: 'XEN_KV',
    baseline: 'int8',
    candidate: 'int8-v4',
    reference: 'bf16',
    corpus: 'long documents + code tests, same seed',
    state: 'done',
    minutes: 38,
    finished_at_ms: day(24, 11, 20),
    verdict: {
      exactness: 'within_limits',
      prompts_verified: null,
      title: 'Worth it for long contexts',
      text: 'One code test changed result: a regex answer differs in its last line. Short chats gain nothing (8K: +1%). Use it when long documents or agent runs fill the pool.',
      headline: [
        { label: 'KV room at the same VRAM', value: '+29%', note: '524,288 → 676,000 tokens' },
        { label: 'Per stream at 256K context', value: '+11%', note: '142 → 158 tok/s' },
        { label: 'All streams at 16 streams', value: '+7%', note: '1,690 → 1,808 tok/s' },
        {
          label: 'Output against bf16',
          value: '0.0034',
          note: 'KL divergence, limit 0.005 · int8 is 0.0011',
        },
      ],
    },
    by_context: {
      contexts_tokens: [8192, 32768, 131072, 262144],
      baseline_tok_s: [196, 190, 168, 142],
      candidate_tok_s: [197, 193, 182, 158],
      note: '4 streams, MTP depth 3. The gap grows with context because each step reads fewer KV bytes.',
    },
    acceptance: null,
    step: null,
    quality: [
      {
        measure: 'KL divergence from bf16',
        reference: '0',
        baseline: '0.0011',
        candidate: '0.0034',
        limit: { text: 'under 0.005', level: 'ok' },
      },
      {
        measure: 'Top-1 agreement with bf16',
        reference: '100%',
        baseline: '99.1%',
        candidate: '98.2%',
        limit: { text: 'at least 97%', level: 'ok' },
      },
      {
        measure: 'Code tests passed',
        reference: '41 of 41',
        baseline: '41 of 41',
        candidate: '40 of 41',
        limit: { text: 'no new failures', level: 'warn' },
      },
      { measure: 'Tokens per step', reference: '2.33', baseline: '2.31', candidate: '2.27', limit: null },
    ],
    diverged: [
      {
        prompt: 'Write a regex that matches ISO dates, and test it on three lines.',
        baseline: "re.compile(r'\\d{4}-\\d{2}-\\d{2}')\n# matches line 1 and 3",
        candidate: "re.compile(r'\\d{4}-\\d{2}-\\d{2}')\n# matches line 1, 2 and 3",
      },
    ],
  },
  {
    id: 'exp-11',
    model_id: FLASH,
    name: 'MTP draft depth',
    key: 'XEN_MTP_DEPTH',
    baseline: '3',
    candidate: '2',
    reference: null,
    corpus: 'code + docs, same seed',
    state: 'done',
    minutes: 21,
    finished_at_ms: day(22, 19, 5),
    verdict: {
      exactness: 'identical',
      prompts_verified: 400,
      title: 'Better for one user, worse for a fleet',
      text: 'A shallower draft makes shorter steps. At 16 streams the wider step reads the same weights for fewer accepted tokens.',
      headline: [
        { label: 'Per stream, 1 stream', value: '+6%', note: '187 → 198 tok/s' },
        { label: 'All streams at 16 streams', value: '−2%', note: '1,690 → 1,648 tok/s' },
        { label: 'Tokens per step', value: '−13%', note: '2.31 → 2.02' },
        { label: 'KV pool', value: '+0%', note: '524,288 tokens either way' },
      ],
    },
    by_context: null,
    acceptance: { positions: [1, 2, 3], baseline: [0.68, 0.41, 0.22], candidate: [0.68, 0.41, null] },
    step: {
      baseline_ms: 11.4,
      candidate_ms: 10.2,
      baseline_tokens_per_step: 2.31,
      candidate_tokens_per_step: 2.02,
    },
    quality: [],
    diverged: [],
  },
];
