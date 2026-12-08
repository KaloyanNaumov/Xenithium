<script lang="ts">
  /** The maths behind one part of the full picture, with the step's own numbers where the trace has them. */
  import * as f from '../../lib/format/format.ts';
  import { chances, chip, headAttention, kernelTime, stageKernel } from '../../lib/logic/trace.ts';
  import type { TraceState } from '../../screens/trace.svelte.ts';

  let { s }: { s: TraceState } = $props();

  const v = $derived(s.maths!);
  const step = $derived(s.step!);
  const shape = $derived(s.shape!);
  const detail = $derived(s.detail);
  const layer = $derived(s.layer);
  const A = $derived(shape.layers[layer - 1]?.kind === 'attention');
  const level = $derived(detail?.level ?? s.request?.level ?? 'light');
  const capture = $derived(detail?.layers.find((l) => l.layer === layer) ?? null);
  const headDim = $derived(shape.head_dim ?? 128);
  const bandwidth = $derived(s.devices?.[0]?.bandwidth_measured_gbps ?? null);
  const scored = $derived(detail?.scores.map((x) => x.row) ?? []);
  const sel = $derived(scored.includes(s.row) ? s.row : (scored[scored.length - 1] ?? 0));
  const heads = $derived(A ? shape.attention_heads : (shape.gdn_heads ?? 1));

  let close = $state<HTMLButtonElement | null>(null);
  $effect(() => {
    void v;
    close?.focus();
  });

  const plain = () => {
    const stop = { emb: 1, mm: 2, att: 2, exp: 2, prob: 4 }[v];
    s.toGuided(stop, v === 'exp' ? 'ask' : v === 'att' ? (A ? 'look' : 'notes') : undefined);
  };

  const kernel = (stage: string) => {
    const k = stageKernel(detail, 0, stage, layer);
    return k ? { k, t: kernelTime(k) } : null;
  };

  // matrix multiply
  const mm = $derived.by(() => {
    const which = s.mmStage;
    const q = A ? shape.attention_heads * headDim : (shape.gdn_heads ?? 1) * headDim;
    const kv = A ? shape.kv_heads * headDim : (shape.gdn_heads ?? 1) * headDim;
    if (which === 'qkv')
      return { a: 'x', b: 'W_qkv', o: 'Q · K · V', din: shape.hidden_size, dout: q + 2 * kv };
    if (which === 'o') return { a: 'attention out', b: 'W_o', o: 'out', din: q, dout: shape.hidden_size };
    return { a: 'x', b: 'W_vocab', o: 'scores', din: shape.hidden_size, dout: shape.vocab_size };
  });

  // attention for the head in view: the last positions the rows can see
  const positions = $derived(s.context.length + step.rows.filter((r) => r.kind === 'draft').length);
  const texts = $derived.by(() => {
    const t: string[] = s.context.map((x) => (x === null ? '⟨cached⟩' : chip(x)));
    for (const r of step.rows) if (r.position >= t.length) t[r.position] = chip(r.text);
    return t;
  });
  const m = $derived(Math.min(positions, 28));
  const off = $derived(positions - m);
  const grid = $derived.by(() => {
    if (!A || !capture?.attention) return null;
    return step.rows.slice(0, 10).map((r) => {
      const w = headAttention(capture, s.head, r.row, positions) ?? [];
      return w.slice(off).map((x, j) => (j + off > r.position ? null : x));
    });
  });
  const gridMax = $derived(Math.max(1e-9, ...(grid?.flat().filter((x): x is number => x !== null) ?? [0])));

  // experts
  const router = $derived(capture?.router?.[sel] ?? null);
  const cardOf = (e: number) => shape.expert_placement.find((p) => e >= p.first && e <= p.last)?.card ?? null;

  // probabilities
  const scores = $derived(detail?.scores.find((x) => x.row === sel) ?? null);
  const odds = $derived(
    scores
      ? chances(scores.top, scores.pick, s.temperature, s.cut, s.cut === 'p' ? s.cutValue : s.cutValue * 20)
      : [],
  );
  const seed = $derived(s.request?.sampling.seed ?? null);
</script>

{#snippet bar(t: string)}
  <div class="ovh">
    <b class="ttl">{t}</b>
    <span class="row">
      {#if v === 'att' && A && level === 'full'}
        <button class="btn small" type="button" onclick={() => s.nextHead(-1)}>◀ Head</button>
        <button class="btn small" type="button" onclick={() => s.nextHead(1)}>Head ▶</button>
      {/if}
      <button class="btn quiet small to" type="button" onclick={plain}>Explain in plain words →</button>
      <button
        class="btn small"
        type="button"
        bind:this={close}
        onclick={() => (s.maths = null)}
        aria-label="Close"
      >
        × Close <kbd>esc</kbd>
      </button>
    </span>
  </div>
{/snippet}

{#snippet onCards(stage: string, extra: string)}
  {@const k = kernel(stage)}
  <span class="lbl">
    {#if k}
      On the cards: <span class="mono">{k.k.name}</span> · {f.fixed(k.t.us, 1)} µs on card 1{#if k.t.ratio !== null},
        {f.fixed(k.t.ratio, 2)} × floor ({f.fixed(k.t.mib, 1)} MiB ÷ {bandwidth === null
          ? '?'
          : f.int(bandwidth)} GB/s){/if}. {extra}
    {:else}
      {detail ? 'This step has no kernel for this part on card 1.' : 'Loading this step…'}
    {/if}
  </span>
{/snippet}

<div class="ov" role="dialog" aria-label="The maths">
  <div class="ovc">
    {#if v === 'emb'}
      {@render bar('Embedding: from token to numbers')}
      <span class="lbl">
        Each token's id picks one row of the embedding table ({f.int(shape.vocab_size)} × {f.int(
          shape.hidden_size,
        )}). Hover a cell for its value.
      </span>
      <div class="scroll-x">
        <table class="t">
          <thead>
            <tr>
              <th>Token</th><th class="r">Id</th><th class="r">Position</th><th>
                Embedding (first {detail?.embedding?.[0]?.length ?? 64} of {f.int(shape.hidden_size)})
              </th>
            </tr>
          </thead>
          <tbody>
            {#each step.rows.slice(0, 8) as r (r.row)}
              {@const e = detail?.embedding?.[r.row] ?? null}
              {@const mx = e ? Math.max(...e.map(Math.abs), 1e-9) : 1}
              <tr>
                <td class="mono">{chip(r.text)}</td>
                <td class="r num">{r.token_id}</td>
                <td class="r num">{r.position}</td>
                <td>
                  {#if e}
                    <span class="hm">
                      {#each e.slice(0, 48) as x, j (j)}<span
                          title={f.fixed(x, 3)}
                          style:background={x < 0 ? 'var(--data-other)' : 'var(--data-decode-model)'}
                          style:opacity={Math.max(0.08, Math.min(1, 0.08 + (Math.abs(x) / mx) * 0.9))}
                        ></span>{/each}
                    </span>
                  {:else}<span class="lbl">captured at full</span>{/if}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      <div class="formula">x = E[id]</div>
      {@render onCards('emb', '')}
    {:else if v === 'mm'}
      {@render bar(`${mm.o} = ${mm.a} × ${mm.b}`)}
      <span class="lbl">
        One matrix multiply, condensed: each square stands for many numbers. The trace keeps the shapes and
        the time, not the values.
      </span>
      <div class="row mmrow">
        {#each [[Math.min(step.rows.length, 10), 12, 'var(--data-other)', `${step.rows.length} × ${f.int(mm.din)}`], [12, 16, 'var(--data-weights-prompts)', `${f.int(mm.din)} × ${f.int(mm.dout)}`], [Math.min(step.rows.length, 10), 16, 'var(--data-decode-model)', `${step.rows.length} × ${f.int(mm.dout)}`]] as [r, c, colour, label], gi (gi)}
          {#if gi > 0}<span class="op">{gi === 1 ? '×' : '='}</span>{/if}
          <div class="mx-col">
            <span class="mx" style:--c={c} style:--colour={colour}>
              {#each { length: Number(r) * Number(c) } as _, i (i)}<span></span>{/each}
            </span>
            <span class="lbl num">{label}</span>
          </div>
        {/each}
      </div>
      <div class="formula">out[i, j] = Σ<sub>k</sub> x[i, k] · W[k, j]</div>
      {@render onCards(
        s.mmStage,
        'Each card reads its share once, whatever the number of rows: reading weights, not maths, sets the time.',
      )}
    {:else if v === 'att' && !A}
      {@render bar(`Gated DeltaNet: a fixed-size memory, layer ${layer}`)}
      <span class="lbl">
        This layer keeps no KV cache. Each head holds a fixed-size state, updates it once per row, then reads
        it with the row's query.
      </span>
      <div class="steps3">
        <div>
          <b>1. Forget a little</b>
          <div class="formula">S ← α<sub>t</sub> S</div>
        </div>
        <div>
          <b>2. Write the new key and value</b>
          <div class="formula">
            S ← S (I − β<sub>t</sub> k<sub>t</sub>k<sub>t</sub><sup>T</sup>) + β<sub>t</sub> v<sub>
              t
            </sub>k<sub>t</sub><sup>T</sup>
          </div>
        </div>
        <div>
          <b>3. Read with the query</b>
          <div class="formula">o<sub>t</sub> = S q<sub>t</sub></div>
        </div>
      </div>
      {#if capture?.state}
        {@const d = capture.state.delta_norm}
        {@const mx = Math.max(...d, 1e-9)}
        <b>How much each head's state changed this step</b>
        <div class="deltas">
          {#each d as x, i (i)}
            <span class={['dl', i === s.head && 'on']} title="Head {i + 1}: {f.fixed(x, 3)}">
              <i style:height="{Math.max(2, (x / mx) * 40)}px"></i>
            </span>
          {/each}
        </div>
      {:else}
        <span class="lbl">
          {level === 'light'
            ? 'The state changes are captured at the full level.'
            : 'Not captured for this step.'}
        </span>
      {/if}
      <span class="lbl">
        α (forget) and β (write strength) come from the row, so the layer chooses what to keep.
      </span>
      {@render onCards('att', '')}
    {:else if v === 'att' && level === 'light'}
      {@render bar('Attention')}
      <div class="nocap">
        Attention is not captured at the light level. Switch Capture to Full to trace the request again and
        see every head.
      </div>
    {:else if v === 'att'}
      {@render bar(`Attention, layer ${layer}, head ${s.head + 1} of ${heads}`)}
      <span class="lbl">
        Rows: this step's {f.plural(step.rows.length, 'row')}. Columns: the last {m} of {positions} tokens they
        can see. Keys and values of earlier tokens come from the KV cache; only this step's rows are new. The engine
        captures the 16 keys each head weighs most; the rest show as empty.
      </span>
      {#if grid}
        <div class="scroll-x">
          <table class="mx-t">
            <thead>
              <tr>
                <th></th>
                {#each texts.slice(off, off + m) as t, j (j)}<th>
                    <span class="vert mono">{t}</span>
                  </th>{/each}
              </tr>
            </thead>
            <tbody>
              {#each grid as row, i (i)}
                <tr>
                  <th class="mono">{chip(step.rows[i]!.text)}</th>
                  {#each row as x, j (j)}
                    {#if x === null}
                      <td class="masked" title="Masked: later than row {i + 1}"></td>
                    {:else}
                      <td
                        title="Row {i + 1} → {texts[j + off]}: weight {f.fixed(x, 3)}"
                        style:background="var(--data-kv-cache)"
                        style:opacity={0.06 + (x / gridMax) * 0.94}
                      ></td>
                    {/if}
                  {/each}
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {:else}
        <span class="lbl">{detail ? 'Not captured for this layer.' : 'Loading this step…'}</span>
      {/if}
      <div class="formula">
        a<sub>ij</sub> = softmax<sub>j</sub>(q<sub>i</sub> · k<sub>j</sub> ÷ √{headDim}) &nbsp;·&nbsp; out<sub>
          i
        </sub>
        = Σ<sub>j</sub>
        a<sub>ij</sub> v<sub>j</sub> &nbsp;·&nbsp; {shape.attention_heads} query heads share {shape.kv_heads} key-value
        heads
      </div>
      {@render onCards('att', `It reads every KV page of every stream in the step.`)}
    {:else if v === 'exp'}
      {#if shape.experts === 0}
        {@render bar(`Feed-forward, layer ${layer}`)}
        <div class="formula">y = W<sub>down</sub> ( silu(W<sub>gate</sub> x) ⊙ W<sub>up</sub> x )</div>
        <span class="lbl">
          Every row widens from {f.int(shape.hidden_size)} to {f.int(shape.intermediate_size ?? 0)} numbers and
          back. All of the block's weights are read each step{(s.devices?.length ?? 1) > 1
            ? `, split across the ${s.devices?.length} cards`
            : ''}.
        </span>
        {@render onCards('ff', '')}
      {:else}
        {@render bar(`Experts, layer ${layer}, row ${sel + 1} ("${chip(step.rows[sel]?.text ?? '')}")`)}
        <div class="steps3">
          <div>
            <b>1. The router scores all {shape.experts}</b>
            <p class="lbl">
              and keeps the top {shape.experts_per_token}, with their weights after a softmax.
            </p>
          </div>
          <div>
            <b>2. The ones it kept</b>
            {#if router}
              <table class="t">
                <thead><tr><th>Expert</th><th class="r">Weight</th><th>Card</th></tr></thead>
                <tbody>
                  {#each router.experts as [e, w] (e)}
                    {@const c = cardOf(e)}
                    <tr>
                      <td class="mono">#{e}</td><td class="r num">{f.fixed(w, 2)}</td><td>
                        {c === null ? '?' : `card ${c + 1}`}
                      </td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            {:else}
              <p class="lbl">{detail ? 'The router picks were not captured.' : 'Loading this step…'}</p>
            {/if}
          </div>
          <div>
            <b>3. Run them and add</b>
            <div class="formula">
              y = Σ<sub>i</sub> w<sub>i</sub> E<sub>i</sub>(x){shape.shared_experts > 0
                ? ' + E_shared(x)'
                : ''}
            </div>
            <p class="lbl">
              Each expert is a small feed-forward block ({f.int(shape.hidden_size)} → {f.int(
                shape.intermediate_size ?? 0,
              )} → {f.int(shape.hidden_size)}). Only the {shape.experts_per_token} picked are read, about {f.percent(
                shape.experts_per_token / shape.experts,
                0,
              )} of the layer's expert weights.
            </p>
          </div>
        </div>
        {@render onCards('ff', '')}
      {/if}
    {:else}
      {@render bar('From scores to the next token')}
      <span class="lbl">
        The scores for all {f.int(shape.vocab_size)} tokens become probabilities in four steps. The engine sends
        the top
        {scores?.top.length ?? 64}; the temperature and sampling controls redraw these columns.
      </span>
      <div class="scroll-x">
        <table class="t">
          <thead>
            <tr>
              <th>Token</th><th class="r">1. Logit z</th><th class="r">
                2. z ÷ T (T = {f.fixed(s.temperature, 1)})
              </th><th>
                3. {s.cut === 'p'
                  ? `Top-p ${f.fixed(s.cutValue, 2)}`
                  : `Top-k ${Math.round(s.cutValue * 20)}`}
              </th><th class="r">4. Softmax</th>
            </tr>
          </thead>
          <tbody>
            {#each odds.slice(0, 12) as c (c.id)}
              <tr>
                <td class="mono">{c.picked ? '› ' : ''}{chip(c.text)}</td>
                <td class="r num">{f.fixed(c.logit, 2)}</td>
                <td class="r num">{f.fixed(c.logit / s.temperature, 2)}</td>
                <td>{c.kept ? 'kept' : 'cut'}</td>
                <td class="r num"><b>{c.kept ? `${f.fixed(c.p * 100, 2)}%` : '-'}</b></td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      <div class="formula">
        p<sub>i</sub> = e<sup>z<sub>i</sub>/T</sup> ÷ Σ<sub>kept</sub> e<sup>z<sub>j</sub>/T</sup>
      </div>
      <span class="lbl">
        The pick, marked ›, is what the engine sampled{seed !== null ? ` with seed ${seed}` : ''}.
      </span>
    {/if}
  </div>
</div>

<style>
  .ov {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: flex-start;
    justify-content: center;
    padding: 18px;
    overflow: auto;
  }
  .ovc {
    background: var(--white);
    border: 1px solid var(--ink);
    border-radius: 12px;
    box-shadow: 0 12px 40px rgb(18 24 38 / 0.18);
    padding: 16px 18px;
    max-width: 1080px;
    width: 100%;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .ovh {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
  }
  .ttl {
    font-size: 16px;
  }
  .to {
    color: var(--link);
  }
  .formula {
    font-family: var(--serif);
    font-size: 16px;
    background: var(--fill-inset);
    border-radius: 8px;
    padding: 8px 12px;
  }
  .steps3 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 14px;
  }
  .steps3 .formula {
    font-size: 14px;
    margin: 6px 0;
  }
  .hm {
    display: inline-flex;
    gap: 1px;
  }
  .hm span {
    width: 7px;
    height: 16px;
    border-radius: 1px;
  }
  .mmrow {
    gap: 16px;
  }
  .op {
    font-size: 22px;
  }
  .mx-col {
    display: flex;
    flex-direction: column;
    gap: 4px;
    align-items: center;
  }
  .mx {
    display: grid;
    grid-template-columns: repeat(var(--c), 14px);
    gap: 1px;
  }
  .mx span {
    height: 14px;
    background: var(--colour);
    opacity: 0.35;
  }
  .nocap {
    padding: 16px;
    border: 1px dashed var(--line-control);
    border-radius: 8px;
  }
  .mx-t {
    border-collapse: collapse;
  }
  .mx-t td {
    width: 16px;
    height: 18px;
    padding: 0;
    border: 1px solid var(--white);
  }
  .mx-t th {
    font-size: 11px;
    font-weight: 400;
    color: var(--muted);
    padding: 0 6px 0 0;
    text-align: right;
    white-space: pre;
  }
  .vert {
    writing-mode: vertical-rl;
    transform: rotate(180deg);
    display: inline-block;
    max-height: 70px;
    overflow: hidden;
    font-size: 10.5px;
  }
  .masked {
    background: repeating-linear-gradient(45deg, var(--line-soft) 0 2px, var(--white) 2px 4px);
  }
  .deltas {
    display: flex;
    align-items: flex-end;
    gap: 2px;
    height: 44px;
  }
  .dl {
    width: 10px;
    display: flex;
    align-items: flex-end;
    height: 40px;
  }
  .dl i {
    display: block;
    width: 100%;
    background: var(--data-other);
    border-radius: 1px;
  }
  .dl.on i {
    background: var(--data-decode-model);
  }
</style>
