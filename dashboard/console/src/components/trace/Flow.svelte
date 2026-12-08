<script lang="ts">
  /**
   * View 2: one step's rows flowing through one layer of the model, from the request trace's step and its
   * detail. Widths follow the model's real sizes (its shape); colours follow the data roles. Nothing on it is
   * made up: where a part was not captured, it says so.
   */
  import * as f from '../../lib/format/format.ts';
  import { chances, chip, headAttention } from '../../lib/logic/trace.ts';
  import { STAGE_SPAN, type Stage, type TraceState } from '../../screens/trace.svelte.ts';

  let { s }: { s: TraceState } = $props();

  const VBW = 1180;
  const ROWT = 196;
  const ROWB = 470;
  const ATT_TOP = 206;
  const HY = 142;
  /** Top of the next-token panel's list */
  const ptop = HY + 30;
  const EXH = 4.4;
  const EXG = 24;

  const step = $derived(s.step!);
  const shape = $derived(s.shape!);
  const detail = $derived(s.detail);
  const layer = $derived(s.layer);
  const A = $derived(shape.layers[layer - 1]?.kind === 'attention');
  const moe = $derived(shape.experts > 0);
  const rows = $derived(step.rows);
  const n = $derived(rows.length);
  const level = $derived(detail?.level ?? s.request?.level ?? 'light');
  const capture = $derived(detail?.layers.find((l) => l.layer === layer) ?? null);
  const scored = $derived(detail?.scores.map((x) => x.row) ?? (step.phase === 'decode' ? [0] : [n - 1]));
  const sel = $derived(scored.includes(s.row) ? s.row : (scored[scored.length - 1] ?? 0));
  const headDim = $derived(shape.head_dim ?? 128);
  const heads = $derived(A ? shape.attention_heads : (shape.gdn_heads ?? 1));
  const dims = $derived({
    q: A ? shape.attention_heads * headDim : (shape.gdn_heads ?? 1) * headDim,
    kv: A ? shape.kv_heads * headDim : (shape.gdn_heads ?? 1) * headDim,
  });

  // the timeline
  const on = $derived(s.fPlaying || s.frozen);
  function prog(id: Stage): number {
    if (!on) return 1;
    const [a, b] = STAGE_SPAN[id];
    return Math.max(0, Math.min(1, (s.t - a) / (b - a)));
  }
  const op = (id: Stage) => {
    const p = prog(id);
    return p > 0 ? 0.25 + 0.75 * Math.min(1, p * 1.6) : 0.1;
  };
  const stage = $derived(s.stage);

  // layout
  const dimW = (d: number) => Math.max(5, Math.min(80, (d * Math.min(1, 2048 / shape.hidden_size)) / 70));
  const X = $derived.by(() => {
    const wE = dimW(shape.hidden_size);
    const emb = 150;
    const blk0 = emb + wE + 26;
    const n1 = blk0 + 20;
    // q, k and v share a fixed room, so every column after them stays put from layer to layer and the
    // scores panel always fits; a layer with wider vectors draws them narrower.
    const QKV_ROOM = 80;
    const AO_ROOM = 59;
    const fit = Math.min(1, QKV_ROOM / (dimW(dims.q) + 2 * dimW(dims.kv)));
    const wQ = dimW(dims.q) * fit;
    const wK = dimW(dims.kv) * fit;
    const wV = wK;
    const q = n1 + 26;
    const k = q + wQ + 16;
    const v = k + wK + 10;
    const att = q + QKV_ROOM + 26 + 26;
    const attW = 128;
    const ao = att + attW + 24;
    const wAO = Math.min(AO_ROOM, dimW(dims.q));
    const add1 = ao + AO_ROOM + 26;
    const n2 = add1 + 20;
    const ff = n2 + 22;
    const ffW = moe ? 110 : 104;
    const fo = ff + ffW + 22;
    const add2 = fo + wE + 18;
    const blk1 = add2 + 16;
    const nf = blk1 + 20;
    const lm = nf + 16;
    const wLM = 40;
    const pr = lm + wLM + 28;
    return {
      tok: 118,
      emb,
      wE,
      blk0,
      n1,
      wQ,
      wK,
      wV,
      q,
      k,
      v,
      att,
      attW,
      ao,
      wAO,
      add1,
      n2,
      ff,
      ffW,
      fo,
      add2,
      blk1,
      nf,
      lm,
      wLM,
      pr,
      prW: VBW - pr - 8,
    };
  });
  const adds = $derived<[number, Stage][]>([
    [X.add1, 'o'],
    [X.add2, 'x2'],
  ]);
  const by0 = 58;
  const by1 = 486;
  const ry = by0 + 52;
  const rh = $derived(Math.min(30, (ROWB - ROWT) / n));
  const th = $derived(Math.max(3, Math.min(15, rh * 0.56)));
  const y = (i: number) => ROWT + (ROWB - ROWT - rh * n) / 2 + rh * (i + 0.5);
  const attH = $derived(Math.min(200, n * 16));
  const attY = (i: number) => ATT_TOP + ((i + 0.5) * attH) / n;
  const curve = (x1: number, y1: number, x2: number, y2: number) => {
    const mx = (x1 + x2) / 2;
    return `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`;
  };

  // the context the rows can see
  const positions = $derived(s.context.length + rows.filter((r) => r.kind === 'draft').length);
  const cached = $derived(s.tokens?.cached_tokens ?? 0);
  const attention = $derived.by(() => {
    if (!A || !capture?.attention) return null;
    return rows.map((r) => headAttention(capture, s.head, r.row, positions));
  });
  const cols = $derived(Math.min(40, positions));
  const colTexts = $derived.by(() => {
    const texts: string[] = s.context.map((t) => (t === null ? '⟨cached⟩' : chip(t)));
    for (const r of rows) if (r.position >= texts.length) texts[r.position] = chip(r.text);
    return texts;
  });

  // experts
  const placement = $derived(
    shape.expert_placement.length > 0
      ? shape.expert_placement
      : [{ card: 0, first: 0, last: Math.max(0, shape.experts - 1) }],
  );
  const perCard = $derived(Math.max(...placement.map((p) => p.last - p.first + 1)));
  const rowsPer = $derived(Math.ceil(perCard / 16));
  const expY0 = (c: number) => {
    const tot = placement.length * (rowsPer * EXH + EXG);
    return ROWT + (ROWB - ROWT - tot) / 2 + c * (rowsPer * EXH + EXG);
  };
  function expPos(e: number) {
    const ci = placement.findIndex((p) => e >= p.first && e <= p.last);
    const p = placement[Math.max(0, ci)]!;
    const i = e - p.first;
    const cs = X.ffW / 16;
    return { x: X.ff + (i % 16) * cs, y: expY0(Math.max(0, ci)) + 14 + Math.floor(i / 16) * EXH + EXH / 2 };
  }
  const picks = $derived(capture?.router?.map((r) => r.experts.map(([e]) => e)) ?? null);
  /** Experts this step's rows asked, and by which rows */
  const lit = $derived.by(() => {
    const m: Record<number, number[]> = {};
    picks?.forEach((es, i) => es.forEach((e) => (m[e] = [...(m[e] ?? []), i])));
    return m;
  });
  const litIn = (p: { first: number; last: number }) =>
    Object.entries(lit)
      .map(([e, by]) => ({ e: Number(e), by }))
      .filter((x) => x.e >= p.first && x.e <= p.last);

  // the next token
  const scores = $derived(detail?.scores.find((x) => x.row === sel) ?? null);
  const odds = $derived(
    scores
      ? chances(scores.top, scores.pick, s.temperature, s.cut, s.cut === 'p' ? s.cutValue : s.cutValue * 20)
      : [],
  );
  const keptCount = $derived(odds.filter((c) => c.kept).length);
  const draftRow = $derived(scores && scores.draft !== null ? (scores.top[scores.draft] ?? null) : null);
  const pick = $derived(scores && scores.pick !== null ? (scores.top[scores.pick] ?? null) : null);

  // the KV cache
  const tokensIn = $derived(positions);
  const pages = $derived(capture?.attention?.kv_pages_read ?? null);

  const caption = $derived.by(() => {
    if (!on) {
      return step.phase === 'decode'
        ? `Step ${step.step} done: +${f.plural(step.out.length, 'token')}`
        : 'Prefill done: the first token is picked';
    }
    const labels: Record<Stage, string> = {
      tok: 'Tokenize',
      emb: 'Embedding lookup',
      pre: `Layers 1–${Math.max(1, layer - 1)} run the same way`,
      n1: 'Norm',
      qkv: A ? 'Queries, keys, values' : 'Queries, keys, values, gates',
      kvw: A ? 'Write K and V to the KV cache' : 'Update the layer state',
      att: A ? 'Attention' : 'Read the state',
      o: 'Output projection',
      x1: 'Cards add their parts',
      n2: 'Norm',
      rt: moe ? 'Router picks experts' : 'Up and gate',
      ff: moe ? 'Experts' : 'Down',
      x2: 'Cards add their parts',
      post: `Layers ${Math.min(layer + 1, shape.layers.length)}–${shape.layers.length} run the same way`,
      lm: 'Scores for every token',
      pr: 'Probabilities and the pick',
      ver: step.phase === 'decode' ? 'Draft check, then new guesses' : 'First token, then first guesses',
    };
    return labels[stage];
  });
  const shownLayer = $derived.by(() => {
    const L = shape.layers.length;
    if (on && stage === 'pre') return Math.min(L, 1 + Math.floor(prog('pre') * (layer - 1)));
    if (on && stage === 'post') return Math.min(L, layer + 1 + Math.floor(prog('post') * (L - layer)));
    return layer;
  });
  const lw = $derived(Math.min(4.2, 150 / shape.layers.length));
  const sx0 = $derived(X.blk1 - 46 - shape.layers.length * lw);

  let hoverRow = $state<number | null>(null);
  const shownRow = $derived(hoverRow ?? sel);

  function key(e: KeyboardEvent, fn: () => void) {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fn();
    }
  }
  const nextRow = (d: 1 | -1) => {
    const k = scored.indexOf(sel);
    s.row = scored[(k + d + scored.length) % scored.length] ?? sel;
  };
  const tip = (r: (typeof rows)[number]) => `${chip(r.text)} · id ${r.token_id} · position ${r.position}`;
</script>

{#snippet band(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  w: number,
  colour: string,
  st: Stage,
  row: number | null,
  opacity = 0.42,
)}
  {@const p = prog(st)}
  <path
    d={curve(x1, y1, x2, y2)}
    stroke={colour}
    stroke-width={w}
    fill="none"
    stroke-opacity={row !== null && hoverRow !== null && hoverRow !== row ? 0.06 : opacity}
    pathLength="1"
    stroke-dasharray="1 1"
    stroke-dashoffset={1 - p}
  />
{/snippet}

{#snippet mag(x: number, yy: number, v: 'emb' | 'mm' | 'att' | 'exp' | 'prob', label: string)}
  <g
    class="mag"
    role="button"
    tabindex="0"
    aria-label="Open the maths: {label}"
    onclick={() => (s.maths = v)}
    onkeydown={(e) => key(e, () => (s.maths = v))}
  >
    <circle cx={x} cy={yy} r="9" fill="var(--white)" stroke="var(--ink)" stroke-width="1.3" />
    <circle cx={x - 1.5} cy={yy - 1.5} r="3.6" fill="none" stroke="var(--ink)" stroke-width="1.4" />
    <line
      x1={x + 1.2}
      y1={yy + 1.2}
      x2={x + 4.6}
      y2={yy + 4.6}
      stroke="var(--ink)"
      stroke-width="1.6"
      stroke-linecap="round"
    />
  </g>
{/snippet}

{#snippet head(x: number, yy: number, text: string, sub: string, anchor: 'middle' | 'start' = 'middle')}
  <text {x} y={yy} font-size="12.5" font-weight="650" text-anchor={anchor}>{text}</text>
  {#if sub}<text {x} y={yy + 14} font-size="11" fill="var(--muted)" text-anchor={anchor}>{sub}</text>{/if}
{/snippet}

<svg
  class={['flow', s.maths && 'faded']}
  viewBox="0 0 {VBW} 610"
  role="group"
  aria-label="How this step's rows flow through layer {layer} of the model"
>
  <defs>
    <linearGradient id="gEmb" x1="0" x2="1">
      <stop offset="0" stop-color="var(--data-other-soft)" /><stop
        offset="1"
        stop-color="var(--data-other)"
      />
    </linearGradient>
    <linearGradient id="gQ" x1="0" x2="1">
      <stop offset="0" stop-color="var(--data-decode-model-soft)" /><stop
        offset="1"
        stop-color="var(--data-decode-model)"
      />
    </linearGradient>
    <linearGradient id="gK" x1="0" x2="1">
      <stop offset="0" stop-color="var(--data-kv-cache-soft)" /><stop
        offset="1"
        stop-color="var(--data-kv-cache)"
      />
    </linearGradient>
    <linearGradient id="gT" x1="0" x2="1">
      <stop offset="0" stop-color="var(--data-weights-prompts-soft)" /><stop
        offset="1"
        stop-color="var(--data-weights-prompts)"
      />
    </linearGradient>
    <linearGradient id="gFade" x1="0" x2="1">
      <stop offset="0" stop-color="var(--data-other)" stop-opacity="0" /><stop
        offset="1"
        stop-color="var(--data-other)"
        stop-opacity=".35"
      />
    </linearGradient>
    <linearGradient id="gFadeR" x1="0" x2="1">
      <stop offset="0" stop-color="var(--data-other)" stop-opacity=".35" /><stop
        offset="1"
        stop-color="var(--data-other)"
        stop-opacity="0"
      />
    </linearGradient>
    <pattern id="hatchM" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="1.6" height="5" fill="var(--line-rule)" />
    </pattern>
    <marker
      id="arr"
      viewBox="0 0 10 10"
      refX="6"
      refY="5"
      markerWidth="7"
      markerHeight="7"
      orient="auto-start-reverse"
    >
      <path d="M0,0 L10,5 L0,10 z" fill="var(--data-decode-model)" />
    </marker>
  </defs>

  <!-- the layer block, with the other layers stacked behind it -->
  {#each [3, 2, 1] as k (k)}
    <rect
      x={X.blk0 + k * 5}
      y={by0 - k * 5}
      width={X.blk1 - X.blk0}
      height={by1 - by0}
      rx="12"
      fill="var(--white)"
      stroke="var(--line-rule)"
      stroke-opacity={0.5 + 0.15 * (3 - k)}
    />
  {/each}
  <rect
    x={X.blk0}
    y={by0}
    width={X.blk1 - X.blk0}
    height={by1 - by0}
    rx="12"
    fill="#FAFBFC"
    stroke="var(--data-other-soft)"
  />
  <rect x={X.blk0 - 22} y={by0 + 30} width="22" height={by1 - by0 - 60} fill="url(#gFade)" />
  <rect x={X.blk1} y={by0 + 30} width="22" height={by1 - by0 - 60} fill="url(#gFadeR)" />
  <g
    class="click"
    role="button"
    tabindex="0"
    aria-label="Previous layer"
    onclick={() => s.goLayer(layer - 1)}
    onkeydown={(e) => key(e, () => s.goLayer(layer - 1))}
  >
    <rect
      x={X.blk0 + 8}
      y={by0 + 8}
      width="26"
      height="22"
      rx="5"
      fill="var(--white)"
      stroke="var(--data-other-soft)"
    />
    <text x={X.blk0 + 21} y={by0 + 23} font-size="12" text-anchor="middle">◀</text>
  </g>
  <g
    class="click"
    role="button"
    tabindex="0"
    aria-label="Next layer"
    onclick={() => s.goLayer(layer + 1)}
    onkeydown={(e) => key(e, () => s.goLayer(layer + 1))}
  >
    <rect
      x={X.blk1 - 34}
      y={by0 + 8}
      width="26"
      height="22"
      rx="5"
      fill="var(--white)"
      stroke="var(--data-other-soft)"
    />
    <text x={X.blk1 - 21} y={by0 + 23} font-size="12" text-anchor="middle">▶</text>
  </g>
  <text x={X.blk0 + 42} y={by0 + 24} font-size="13" font-weight="650">
    Layer {shownLayer} of {shape.layers.length} · {shape.layers[shownLayer - 1]?.kind === 'attention'
      ? 'full attention'
      : 'Gated DeltaNet'}{moe ? ' + experts' : ' + feed-forward'}
  </text>
  {#each shape.layers as l, i (i)}
    <rect
      class="click"
      x={sx0 + i * lw}
      y={by0 + 12}
      width={lw - 1}
      height="14"
      rx="1"
      fill={l.kind === 'attention' ? 'var(--data-kv-cache-soft)' : 'var(--line-soft)'}
      stroke={i + 1 === shownLayer ? 'var(--data-decode-model)' : 'none'}
      stroke-width="1.4"
      role="presentation"
      onclick={() => s.goLayer(i + 1)}
    >
      <title>Layer {i + 1} · {l.kind === 'attention' ? 'attention' : 'Gated DeltaNet'}</title>
    </rect>
  {/each}

  <!-- the residual stream -->
  <path
    class="res"
    d="M{X.emb + X.wE},{ry} H{X.nf}"
    stroke="var(--data-other)"
    stroke-width="1.6"
    fill="none"
  >
    <title>Residual stream: the row's running total. Each part adds its result to it.</title>
  </path>
  <text x={X.n1 + 4} y={ry - 6} font-size="10.5" fill="var(--muted)">
    residual stream: each part adds to it
  </text>
  {#each adds as [x, st] (st)}
    <line x1={x} x2={x} y1={ry} y2={y(0) - 10} stroke="var(--data-other-soft)" stroke-dasharray="2 2" />
    <circle
      cx={x}
      cy={ry}
      r="4.5"
      fill="var(--white)"
      stroke="var(--data-other)"
      stroke-width="2"
      opacity={op(st)}
    >
      <title>Add: the part's result joins the residual stream</title>
    </circle>
  {/each}

  <!-- column heads -->
  {@render head(62, HY, 'Tokens', step.phase === 'decode' ? f.plural(n, 'row') : `${n} read`)}
  {@render head(X.emb + X.wE / 2, HY, 'Embedding', f.int(shape.hidden_size))}
  {@render mag(X.emb + X.wE / 2 + 46, HY - 4, 'emb', 'embedding')}
  {@render head(X.q + X.wQ / 2, HY, 'Q', f.int(dims.q))}
  {@render head(X.k + X.wK / 2 - 2, HY, 'K', '')}
  {@render head(X.v + X.wV / 2 + 4, HY, 'V', '')}
  <text x={X.k} y={HY + 14} font-size="11" fill="var(--muted)">{f.int(dims.kv)} · {f.int(dims.kv)}</text>
  {@render mag(X.v + X.wV + 22, HY - 4, 'mm', 'the matrix multiply')}
  {@render head(X.att + X.attW / 2, HY, A ? 'Attention' : 'Layer state', '')}
  {@render mag(X.att + X.attW / 2 + (A ? 44 : 50), HY - 4, 'att', A ? 'attention' : 'the layer state')}
  {@render head(X.ao + X.wAO / 2, HY, 'Out', f.int(shape.hidden_size))}
  {@render head(
    X.ff + X.ffW / 2,
    HY,
    moe ? 'Experts' : 'Feed-forward',
    moe
      ? `${shape.experts_per_token} of ${shape.experts} per row`
      : `${f.int(shape.hidden_size)} → ${f.int(shape.intermediate_size ?? 0)}`,
  )}
  {@render mag(X.ff + X.ffW / 2 + 46, HY - 4, 'exp', moe ? 'experts' : 'feed-forward')}
  {@render head(X.lm + X.wLM / 2, HY, 'Scores', f.int(shape.vocab_size))}
  {@render head(X.pr + 4, HY, 'Next token', '', 'start')}
  {@render mag(X.pr + 88, HY - 4, 'prob', 'probabilities')}

  <rect x="6" y={HY + 22} width="116" height="18" rx="4" fill="var(--paper)" />
  <text x="64" y={HY + 35} font-size="10.5" fill="var(--muted)" text-anchor="middle">
    {step.phase === 'decode'
      ? `${f.int(s.context.length - 1)} in the KV cache`
      : `+${cached} from prefix cache`}
  </text>

  <!-- the rows -->
  {#each rows as r, i (r.row)}
    {@const yy = y(i)}
    {@const txt = chip(r.text)}
    {@const w = Math.min(108, txt.length * 6.9 + 10)}
    {@const draft = r.kind === 'draft'}
    {@const scoredRow = scored.includes(i)}
    <g
      class="rowchip"
      role="button"
      tabindex="-1"
      opacity={op('tok')}
      onmouseenter={() => (hoverRow = i)}
      onmouseleave={() => (hoverRow = null)}
      onclick={() => scoredRow && (s.row = i)}
      onkeydown={(e) => key(e, () => scoredRow && (s.row = i))}
    >
      <title>{tip(r)}</title>
      <rect
        x={X.tok - w}
        y={yy - 9}
        width={w}
        height="18"
        rx="4"
        fill="var(--white)"
        stroke={draft ? 'var(--data-weights-prompts)' : 'var(--line-rule)'}
        stroke-dasharray={draft ? '3 2' : undefined}
      />
      <text x={X.tok - w / 2} y={yy + 4} font-size="11.5" text-anchor="middle" class="mono-t">
        {txt.length > 14 ? txt.slice(0, 13) + '…' : txt}
      </text>
    </g>
    {#if r.kind !== 'prompt'}
      <text x={X.tok - w - 4} y={yy + 4} font-size="10" fill="var(--muted)" text-anchor="end">
        {draft ? 'guess' : 'newest'}
      </text>
    {/if}
    {@render band(X.tok, yy, X.emb, yy, th, 'var(--data-other)', 'emb', i)}
    <rect x={X.emb} y={yy - th / 2} width={X.wE} height={th} rx="2" fill="url(#gEmb)" opacity={op('emb')}>
      <title>{txt} embedding · {f.int(shape.hidden_size)} numbers · id {r.token_id}</title>
    </rect>
    {@render band(X.emb + X.wE, yy, X.n1, yy, th, 'var(--data-other)', 'pre', i)}
    <circle
      cx={X.n1}
      cy={yy}
      r="4.5"
      fill="var(--white)"
      stroke="var(--data-other)"
      stroke-width="2"
      opacity={op('n1')}
    >
      <title>RMS norm: scales the row to a steady size</title>
    </circle>
    {@render band(X.n1, yy, X.q, yy, th, 'var(--data-decode-model)', 'qkv', i)}
    {@render band(X.n1, yy, X.k, yy, th * 0.6, 'var(--data-kv-cache)', 'qkv', i)}
    {@render band(X.n1, yy, X.v, yy, th * 0.6, A ? 'var(--data-kv-cache)' : 'var(--data-other)', 'qkv', i)}
    <rect x={X.q} y={yy - th / 2} width={X.wQ} height={th} rx="2" fill="url(#gQ)" opacity={op('qkv')}>
      <title>Q, row {i + 1}: {heads} heads × {headDim}</title>
    </rect>
    <rect x={X.k} y={yy - th / 2} width={X.wK} height={th} rx="2" fill="url(#gK)" opacity={op('qkv')}>
      <title>
        K, row {i + 1}{A
          ? `: ${shape.kv_heads} heads × ${headDim}, shared by ${shape.attention_heads / Math.max(1, shape.kv_heads)} query heads each`
          : ''}
      </title>
    </rect>
    <rect
      x={X.v}
      y={yy - th / 2}
      width={X.wV}
      height={th}
      rx="2"
      fill={A ? 'url(#gK)' : 'url(#gEmb)'}
      opacity={op('qkv')}
    >
      <title>V, row {i + 1}</title>
    </rect>
    {@render band(X.q + X.wQ, yy, X.att, attY(i), th * 0.7, 'var(--data-decode-model)', 'att', i)}
    {@render band(X.att + X.attW, attY(i), X.ao, yy, th, 'var(--data-other)', 'o', i)}
    <rect x={X.ao} y={yy - th / 2} width={X.wAO} height={th} rx="2" fill="url(#gEmb)" opacity={op('o')}>
      <title>Attention output, row {i + 1}</title>
    </rect>
    {@render band(X.ao + X.wAO, yy, X.add1, yy, th, 'var(--data-other)', 'o', i)}
    {@render band(X.add1, yy, X.n2, yy, th, 'var(--data-other)', 'n2', i)}
    <circle
      cx={X.n2}
      cy={yy}
      r="4.5"
      fill="var(--white)"
      stroke="var(--data-other)"
      stroke-width="2"
      opacity={op('n2')}
    >
      <title>RMS norm</title>
    </circle>
    {#if moe}
      {#if picks && shownRow === i}
        {#each picks[i] ?? [] as e (e)}
          {@const pp = expPos(e)}
          {@render band(X.n2, yy, pp.x, pp.y, 1.4, 'var(--data-weights-prompts)', 'rt', i, 0.7)}
          {@render band(pp.x + 3, pp.y, X.fo, yy, 1.4, 'var(--data-weights-prompts)', 'ff', i, 0.7)}
        {/each}
      {:else}
        {@render band(X.n2, yy, X.ff - 2, yy, th * 0.5, 'var(--data-weights-prompts)', 'rt', i, 0.25)}
        {@render band(X.ff + X.ffW + 2, yy, X.fo, yy, th * 0.5, 'var(--data-weights-prompts)', 'ff', i, 0.25)}
      {/if}
    {:else}
      {@render band(X.n2, yy, X.ff, yy, th, 'var(--data-weights-prompts)', 'rt', i)}
      <rect x={X.ff} y={yy - th / 2} width={X.ffW} height={th} rx="2" fill="url(#gT)" opacity={op('rt')}>
        <title>
          Feed-forward, row {i + 1}{shape.intermediate_size
            ? `: ${f.int(shape.intermediate_size)} numbers wide`
            : ''}
        </title>
      </rect>
      {@render band(X.ff + X.ffW, yy, X.fo, yy, th, 'var(--data-weights-prompts)', 'ff', i)}
    {/if}
    <rect x={X.fo} y={yy - th / 2} width={X.wE} height={th} rx="2" fill="url(#gEmb)" opacity={op('ff')}>
      <title>Layer {layer} output, row {i + 1}</title>
    </rect>
    {@render band(X.fo + X.wE, yy, X.add2, yy, th, 'var(--data-other)', 'x2', i)}
    {#if scoredRow}
      {@render band(X.add2, yy, X.nf, yy, th, 'var(--data-other)', 'post', i)}
      <circle
        cx={X.nf}
        cy={yy}
        r="4.5"
        fill="var(--white)"
        stroke="var(--data-other)"
        stroke-width="2"
        opacity={op('post')}
      >
        <title>Final norm</title>
      </circle>
      {@render band(X.nf, yy, X.lm, yy, th, 'var(--data-decode-model)', 'lm', i)}
      <rect
        class="click"
        x={X.lm}
        y={yy - th / 2}
        width={X.wLM}
        height={th}
        rx="2"
        fill="url(#gQ)"
        opacity={op('lm')}
        role="presentation"
        onclick={() => (s.row = i)}
      >
        <title>{f.int(shape.vocab_size)} scores, row {i + 1} (bar cut short)</title>
      </rect>
      <path
        d="M{X.lm + X.wLM * 0.55},{yy - th / 2 - 2} l4,{th / 2 + 2} l-4,{th / 2 + 2}"
        stroke="var(--white)"
        stroke-width="2.4"
        fill="none"
        opacity={op('lm')}
      />
      {#if i === sel}
        {@render band(X.lm + X.wLM, yy, X.pr - 6, 196, th, 'var(--data-decode-model)', 'pr', i)}
      {/if}
    {:else}
      <line
        x1={X.add2}
        x2={X.nf + 30}
        y1={yy}
        y2={yy}
        stroke="var(--data-other-soft)"
        stroke-dasharray="2 3"
        opacity={op('post')}
      />
      {#if rows.slice(0, i).every((_, j) => scored.includes(j))}
        <text x={X.add2 + 2} y={yy - 6} font-size="9.5" fill="var(--muted)">
          {step.phase === 'decode' ? 'after a miss: not scored' : 'only the last row is scored'}
        </text>
      {/if}
    {/if}
  {/each}

  <!-- attention or the layer state -->
  {#each [3, 2, 1] as k (k)}
    <rect
      x={X.att + k * 4}
      y={ATT_TOP - 22 - k * 4}
      width={X.attW}
      height={attH + 30}
      rx="6"
      fill="var(--white)"
      stroke="var(--line-rule)"
    />
  {/each}
  <rect
    x={X.att}
    y={ATT_TOP - 22}
    width={X.attW}
    height={attH + 30}
    rx="6"
    fill="var(--white)"
    stroke="var(--data-other-soft)"
  />
  <g
    class="click"
    role="button"
    tabindex="0"
    aria-label="Previous head"
    onclick={() => s.nextHead(-1)}
    onkeydown={(e) => key(e, () => s.nextHead(-1))}
  >
    <text x={X.att + 10} y={ATT_TOP - 8} font-size="12">◀</text>
  </g>
  <g
    class="click"
    role="button"
    tabindex="0"
    aria-label="Next head"
    onclick={() => s.nextHead(1)}
    onkeydown={(e) => key(e, () => s.nextHead(1))}
  >
    <text x={X.att + X.attW - 18} y={ATT_TOP - 8} font-size="12">▶</text>
  </g>
  <text x={X.att + X.attW / 2} y={ATT_TOP - 8} font-size="11" text-anchor="middle" fill="var(--muted)">
    {A ? `head ${s.head + 1} of ${heads}` : `state, head ${s.head + 1}`}
  </text>
  {#if level === 'light' || (!detail && !s.detailError)}
    <rect
      x={X.att + 6}
      y={ATT_TOP}
      width={X.attW - 12}
      height={attH}
      rx="4"
      fill="url(#hatchM)"
      opacity={op('att')}
    />
    <text
      x={X.att + X.attW / 2}
      y={ATT_TOP + attH / 2 + 4}
      font-size="11"
      text-anchor="middle"
      fill="var(--muted)"
    >
      {detail || s.request?.level === 'light' ? 'not captured at light' : 'loading…'}
    </text>
  {:else if A && attention}
    {@const cw = (X.attW - 12) / cols}
    {@const per = positions / cols}
    {#each attention as w, i (i)}
      {#each { length: cols } as _, c (c)}
        {@const from = Math.floor(c * per)}
        {@const to = Math.max(from + 1, Math.floor((c + 1) * per))}
        {@const v = (w ?? []).slice(from, to).reduce((a, b) => a + b, 0)}
        {@const masked = from > rows[i]!.position}
        <rect
          x={X.att + 6 + c * cw}
          y={ATT_TOP + (i * attH) / n + 1}
          width={cw - 0.6}
          height={attH / n - 2}
          fill={masked ? 'url(#hatchM)' : 'var(--data-kv-cache)'}
          fill-opacity={masked ? 1 : Math.max(0.06, Math.min(1, 0.06 + v * 3.2))}
          opacity={hoverRow !== null && hoverRow !== i ? 0.1 : op('att')}
        >
          <title>
            {masked
              ? 'Masked: a row never looks at later tokens'
              : `Row ${i + 1} → ${colTexts[from] ?? ''}: ${f.fixed(v * 100, 1)}% of its attention`}
          </title>
        </rect>
      {/each}
    {/each}
    <text x={X.att + 6} y={ATT_TOP + attH + 14} font-size="10" fill="var(--muted)">earlier tokens →</text>
  {:else if !A && capture?.state}
    {@const d = capture.state.delta_norm}
    {@const mx = Math.max(...d, 1e-9)}
    {@const g = Math.ceil(Math.sqrt(d.length))}
    {@const cw = (X.attW - 12) / g}
    {@const ch = Math.min(attH, 150) / Math.ceil(d.length / g)}
    {#each d as v, i (i)}
      <rect
        x={X.att + 6 + (i % g) * cw}
        y={ATT_TOP + Math.floor(i / g) * ch}
        width={cw - 0.6}
        height={ch - 0.6}
        fill="var(--data-other)"
        fill-opacity={0.08 + 0.9 * (v / mx)}
        stroke={i === s.head ? 'var(--data-decode-model)' : 'none'}
        stroke-width="1.4"
        opacity={op('att')}
      >
        <title>Head {i + 1}: the state changed by {f.fixed(v, 3)}</title>
      </rect>
    {/each}
    <text x={X.att + 6} y={ATT_TOP + attH + 14} font-size="10" fill="var(--muted)">
      one square per head: how much it changed
    </text>
  {:else}
    <rect x={X.att + 6} y={ATT_TOP} width={X.attW - 12} height={attH} rx="4" fill="url(#hatchM)" />
    <text
      x={X.att + X.attW / 2}
      y={ATT_TOP + attH / 2 + 4}
      font-size="11"
      text-anchor="middle"
      fill="var(--muted)"
    >
      not captured
    </text>
  {/if}

  <!-- the KV cache, or the layer's state -->
  {#if A}
    {@const shownPages = pages === null ? 0 : Math.min(pages, 9)}
    <rect
      x={X.q}
      y="500"
      width={X.att + X.attW - X.q}
      height="52"
      rx="8"
      fill="var(--white)"
      stroke="var(--data-kv-cache)"
    />
    <text x={X.q + 10} y="516" font-size="11.5" font-weight="600">
      KV cache · this layer · {f.int(tokensIn)} tokens{pages !== null ? ` in ${f.plural(pages, 'page')}` : ''}
    </text>
    {#each { length: shownPages } as _, pg (pg)}
      <rect
        x={X.q + 10 + pg * 30}
        y="524"
        width="26"
        height="18"
        rx="3"
        fill="var(--data-kv-cache)"
        opacity={op('kvw')}
      />
    {/each}
    <text x={X.q + 10 + shownPages * 30 + 6} y="537" font-size="10.5" fill="var(--muted)">
      {pages === null
        ? 'pages read are captured at full'
        : `${pages > shownPages ? `+${pages - shownPages} more · ` : ''}pages of other streams are elsewhere in the pool`}
    </text>
    {#each rows as r, i (r.row)}
      {@render band(
        X.k + X.wK / 2,
        y(i) + th / 2,
        X.q +
          23 +
          Math.min(
            Math.max(0, shownPages - 1),
            Math.floor((r.position / Math.max(1, tokensIn)) * shownPages),
          ) *
            30,
        524,
        1,
        'var(--data-kv-cache)',
        'kvw',
        i,
        0.35,
      )}
    {/each}
    {@render band(X.q + 37, 500, X.att + 4, ATT_TOP + attH - 6, 3, 'var(--data-kv-cache)', 'att', null, 0.3)}
  {:else}
    <rect
      x={X.q}
      y="500"
      width={X.att + X.attW - X.q}
      height="52"
      rx="8"
      fill="var(--white)"
      stroke="var(--data-other)"
    />
    <text x={X.q + 10} y="518" font-size="11.5" font-weight="600">
      Layer state · {shape.gdn_heads ?? '?'} heads · the same size at any context length
    </text>
    <text x={X.q + 10} y="536" font-size="10.5" fill="var(--muted)">
      No KV pages: each row folds itself into the state, and the state is all the layer keeps.
    </text>
    {#each rows as r, i (r.row)}
      {@render band(
        X.v + X.wV / 2,
        y(i) + th / 2,
        X.att + X.attW / 2,
        500,
        1.6,
        'var(--data-other)',
        'kvw',
        i,
        0.6,
      )}
    {/each}
  {/if}

  <!-- the experts, by card -->
  {#if moe}
    {@const cs = X.ffW / 16}
    {#each placement as p, c (p.card)}
      {@const y0 = expY0(c)}
      <text x={X.ff} y={y0 + 9} font-size="9.5" fill="var(--muted)">
        card {p.card + 1} · experts {p.first}–{p.last}
      </text>
      <rect
        x={X.ff - 2}
        y={y0 + 12}
        width={X.ffW + 4}
        height={rowsPer * EXH + 4}
        rx="3"
        fill="var(--white)"
        stroke="var(--line-rule)"
      />
      {#each litIn(p) as { e, by } (e)}
        {@const i = e - p.first}
        <rect
          x={X.ff + (i % 16) * cs}
          y={y0 + 14 + Math.floor(i / 16) * EXH}
          width={cs - 0.9}
          height={EXH - 0.9}
          fill={by.includes(shownRow) ? 'var(--data-weights-prompts)' : 'var(--data-weights-prompts-soft)'}
          opacity={op('ff')}
        >
          <title>Expert #{e} on card {p.card + 1}: rows {by.map((v) => v + 1).join(', ')}</title>
        </rect>
      {/each}
    {/each}
    {#if shape.shared_experts > 0}
      <text x={X.ff} y={expY0(placement.length) + 2} font-size="9.5" fill="var(--muted)">
        + {shape.shared_experts === 1 ? 'shared expert' : `${shape.shared_experts} shared experts`}, every row
      </text>
    {/if}
    {#if !picks}
      <text x={X.ff + X.ffW / 2} y={ROWB + 4} font-size="10" fill="var(--muted)" text-anchor="middle">
        router picks not captured
      </text>
    {/if}
  {/if}

  <!-- the next token -->
  <rect
    x={X.pr - 6}
    y={HY - 22}
    width={X.prW + 10}
    height="420"
    rx="8"
    fill="var(--white)"
    stroke="var(--line-rule)"
  />
  <text x={X.pr + 4} y={ptop + 4} font-size="11.5" fill="var(--muted)">
    after "{chip(rows[sel]?.text ?? '')}"{scored.length > 1
      ? `, row ${scored.indexOf(sel) + 1} of ${scored.length}`
      : ''}
  </text>
  {#if scored.length > 1}
    <g
      class="click"
      role="button"
      tabindex="0"
      aria-label="Previous scored row"
      onclick={() => nextRow(-1)}
      onkeydown={(e) => key(e, () => nextRow(-1))}
    >
      <text x={X.pr + X.prW - 30} y={ptop + 4} font-size="12">◀</text>
    </g>
    <g
      class="click"
      role="button"
      tabindex="0"
      aria-label="Next scored row"
      onclick={() => nextRow(1)}
      onkeydown={(e) => key(e, () => nextRow(1))}
    >
      <text x={X.pr + X.prW - 14} y={ptop + 4} font-size="12">▶</text>
    </g>
  {/if}
  {#if !scores}
    <text x={X.pr + 4} y={ptop + 30} font-size="11.5" fill="var(--muted)">
      {detail ? 'not scored' : 'loading…'}
    </text>
  {/if}
  {#each odds.slice(0, 10) as c, i (c.id)}
    {@const yy = ptop + 14 + i * 27}
    {@const bw = Math.max(24, X.prW - 70)}
    <g opacity={op('pr')}>
      <title>
        p = e^(z/T) ÷ Σ e^(z/T) · z = {f.fixed(c.logit, 2)}, T = {f.fixed(s.temperature, 1)}{c.kept
          ? ` → ${f.fixed(c.p * 100, 2)}%`
          : ' · cut before softmax'}
      </title>
      <text
        x={X.pr + 4}
        y={yy + 13}
        font-size="12.5"
        class="mono-t"
        fill={c.kept ? 'var(--ink)' : 'var(--muted)'}
        font-weight={c.picked ? 700 : 400}
      >
        {c.picked ? '› ' : '  '}{chip(c.text)}
      </text>
      <rect x={X.pr + 4} y={yy + 17} width={bw} height="6" rx="2" fill="var(--line-soft)" />
      <rect
        x={X.pr + 4}
        y={yy + 17}
        width={Math.max(1, bw * c.p)}
        height="6"
        rx="2"
        fill={c.kept ? 'var(--data-decode-model)' : 'var(--data-other-soft)'}
      />
      <text
        x={X.pr + X.prW - 6}
        y={yy + 13}
        font-size="12"
        text-anchor="end"
        fill={c.kept ? 'var(--ink)' : 'var(--muted)'}
      >
        {c.kept ? `${f.fixed(c.p * 100, 1)}%` : 'cut'}
      </text>
    </g>
  {/each}
  {#if scores}
    {@const yb = ptop + 14 + 10 * 27 + 10}
    <text x={X.pr + 4} y={yb + 6} font-size="11" fill="var(--muted)">
      {s.cut === 'p' ? `top-p ${f.fixed(s.cutValue, 2)}` : `top-k ${Math.round(s.cutValue * 20)}`} keeps {keptCount}
      · temperature {f.fixed(s.temperature, 1)}
    </text>
    <text x={X.pr + 4} y={yb + 24} font-size="11.5" font-weight="600" opacity={op('ver')}>
      {step.phase === 'decode'
        ? draftRow
          ? `helper guessed ${chip(draftRow[1])}: ${pick && draftRow[0] === pick[0] ? '✓ kept' : '× replaced by the pick'}`
          : 'no guess after it: the pick is a bonus'
        : `first token: ${chip(pick?.[1] ?? '')}`}
    </text>
    <text x={X.pr + 4} y={yb + 40} font-size="10.5" fill="var(--muted)">
      the pick is the engine's; sliders only redraw
    </text>
  {/if}

  <!-- the loop back -->
  <path
    d="M{X.pr + 40},560 C{X.pr + 40},592 {X.pr - 10},592 {X.pr - 60},592 H70 C40,592 40,572 40,{y(n - 1) +
      14}"
    stroke="var(--data-decode-model)"
    stroke-width="1.6"
    fill="none"
    stroke-dasharray="5 4"
    marker-end="url(#arr)"
    opacity={op('ver')}
  />
  <rect x="470" y="581" width="290" height="20" rx="4" fill="var(--white)" />
  <text x="615" y="596" font-size="11" fill="var(--muted)" text-anchor="middle">
    the new tokens join the context; the next step starts
  </text>

  <g>
    <rect x={VBW / 2 - 210} y="0" width="420" height="24" rx="12" fill="var(--ink)" />
    <text x={VBW / 2} y="16.5" font-size="12.5" fill="var(--white)" text-anchor="middle">{caption}</text>
  </g>
</svg>

<style>
  .flow {
    display: block;
    width: 100%;
    height: auto;
    font-family: var(--ui);
    transition: opacity 0.25s;
  }
  .flow.faded {
    opacity: 0.18;
    pointer-events: none;
  }
  .flow {
    fill: var(--ink);
  }
  .flow text {
    font-variant-numeric: tabular-nums;
  }
  .mono-t {
    font-family: var(--mono);
    font-variant-ligatures: none;
    white-space: pre;
  }
  .click,
  .mag,
  .rowchip {
    cursor: pointer;
  }
  .mag:hover circle:first-child {
    fill: var(--line-soft);
  }
  .mag:focus-visible,
  .click:focus-visible {
    outline: 2px solid var(--data-decode-model);
  }
  .res {
    stroke-dasharray: 4 3;
  }
  .res:hover {
    animation: dash 0.9s linear infinite;
  }
  @keyframes dash {
    to {
      stroke-dashoffset: -14;
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .res:hover {
      animation: none;
    }
    .flow {
      transition: none;
    }
  }
</style>
