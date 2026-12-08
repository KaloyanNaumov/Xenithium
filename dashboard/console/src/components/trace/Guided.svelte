<script lang="ts">
  /** View 1: one step of the reply in seven stops, each with a sentence, a picture and the cards beside it. */
  import * as f from '../../lib/format/format.ts';
  import { chances, prose, replyWords, stepTitle, STOPS } from '../../lib/logic/trace.ts';
  import type { TraceState } from '../../screens/trace.svelte.ts';
  import CardsPanel from './CardsPanel.svelte';
  import Seg from './Seg.svelte';
  import Term from './Term.svelte';
  import Think from './Think.svelte';

  let { s }: { s: TraceState } = $props();

  const step = $derived(s.step!);
  const decode = $derived(step.phase === 'decode');
  const shape = $derived(s.shape);
  const id = $derived(s.stop.id);
  const hid = (at: number) => s.p < at;
  const cached = $derived(s.tokens?.cached_tokens ?? 0);
  const prompt = $derived(s.tokens?.prompt ?? []);
  const last = $derived(step.rows.find((r) => r.kind === 'last') ?? step.rows[0]);
  const guesses = $derived(step.rows.filter((r) => r.kind === 'draft'));
  const kept = $derived(step.drafts.filter((d) => d.accepted).length);
  const scores = $derived(s.detail?.scores.find((x) => x.row === s.focusRow) ?? s.detail?.scores[0] ?? null);
  const top = $derived(scores?.top ?? []);
  const maxLogit = $derived(top[0]?.[2] ?? 0);
  const odds = $derived(
    scores ? chances(scores.top, scores.pick, s.temperature, 'p', s.cut === 'p' ? s.cutValue : 0.95) : [],
  );
  const picked = $derived(scores && scores.pick !== null ? (scores.top[scores.pick]?.[1] ?? null) : null);
  const sampling = $derived(s.request?.sampling ?? null);
  const drafter = $derived(s.request?.drafter ?? null);
  const reply = $derived(replyWords(s.steps, s.cur + 1));
  const nextGuesses = $derived(s.steps[s.cur + 1]?.drafts ?? null);
  const kinds = $derived.by(() => {
    if (!shape) return '';
    const a = shape.layers.some((l) => l.kind === 'attention');
    const g = shape.layers.some((l) => l.kind === 'gdn');
    return `${shape.layers.length} layers: ${a && g ? 'attention or Gated DeltaNet' : a ? 'attention' : 'Gated DeltaNet'}, then ${shape.experts > 0 ? 'experts' : 'feed-forward'}`;
  });
  const embedRows = $derived(
    decode
      ? step.rows.map((r) => ({ ...r, i: r.row }))
      : step.rows.slice(-6).map((r) => ({ ...r, i: r.row })),
  );
  const embedding = $derived(s.detail?.embedding ?? null);
  const level = $derived(s.detail?.level ?? s.request?.level ?? 'light');
  const countText = $derived(
    s.done
      ? `${s.replyCount} of ${s.steps.reduce((a, x) => a + x.out.length, 0)} reply tokens after this step`
      : `${f.plural(s.replyCount, 'reply token')} after this step`,
  );
  /** The request's sampling settings, in one line */
  const settingsLine = $derived(
    sampling
      ? [
          `temperature ${f.fixed(sampling.temperature, 1)}`,
          sampling.top_p !== null ? `top-p ${f.fixed(sampling.top_p, 2)}` : null,
          sampling.top_k !== null ? `top-k ${sampling.top_k}` : null,
          sampling.seed !== null ? `seed ${sampling.seed}` : null,
        ]
          .filter((x) => x !== null)
          .join(' · ')
      : '',
  );
  /** How many experts a layer has, asks and keeps on each card */
  const expertsLine = $derived.by(() => {
    const p = shape?.expert_placement ?? [];
    const first = p[0];
    return (
      `${shape?.experts ?? 0} per layer, ${shape?.experts_per_token ?? 0} per token` +
      (shape?.shared_experts ? ` + ${shape.shared_experts} shared` : '') +
      (p.length > 1 && first ? `, placed ${first.last - first.first + 1} per card` : '')
    );
  });
  /** Said after the drawn word: why the same prompt gives the same reply */
  const seeded = $derived(
    sampling?.seed != null ? ' with a fixed seed, so the same prompt gives the same reply' : '',
  );
</script>

<section class="card guided" aria-label="Guided steps">
  <div class="row top">
    <b class="jt">{stepTitle(step)}</b>
    <span class="lbl">{countText}</span>
    <span class="row end">
      <span class="lbl">Detail</span>
      <Seg
        label="Level of detail"
        options={[
          [false, 'Simple'],
          [true, 'Detailed'],
        ]}
        value={s.detailed}
        onpick={(v) => (s.detailed = v)}
      />
    </span>
  </div>

  <div class="rail" role="tablist" aria-label="Stops">
    {#each STOPS as stop, i (stop.id)}
      <button
        type="button"
        role="tab"
        class={['stop', i === s.si && 'on', i < s.si && 'done']}
        aria-selected={i === s.si}
        onclick={() => s.goStop(i)}
      >
        <span class="dotc">{i < s.si ? '✓' : i + 1}</span>
        <span class="l">{stop.short}</span>
      </button>
    {/each}
  </div>

  <div class="stage">
    <div class="view">
      <div class="spread">
        <h2 class="title">{s.si + 1}. {s.stop.title}</h2>
        {#if s.detailed}<span class="lbl mono tech">{id === 'think' ? kinds : s.stop.tech}</span>{/if}
      </div>

      <!-- the sentence -->
      <p class="say" aria-live="polite">
        {#if id === 'read'}
          {#if !decode}
            The model reads text in small pieces called <Term term="token" text="tokens" />. Your prompt
            became {f.plural(prompt.length, 'token')}.
            {#if cached > 0}
              The chat's opening ({cached} tokens) was seen before, so it is reused from <Term
                term="memory"
              /> instead of read again.
            {/if}
          {:else}
            The model does not reread the conversation. It reads only its newest word, “{prose(
              last?.text ?? '',
            )}”{#if guesses.length > 0}, plus {f.plural(guesses.length, 'word')} a <Term term="helper" /> guessed
              ahead{/if}. Everything earlier is kept in <Term term="memory" />.
          {/if}
        {:else if id === 'num'}
          Each token is looked up in a big table and becomes a list of {f.int(shape?.hidden_size)} numbers. From
          here on, the model works only with numbers, never with letters.
        {:else if id === 'think'}
          This is where the thinking happens. The numbers pass through {shape?.layers.length}
          <Term term="layer" text="layers" />, and each one refines them. Every layer makes the same two
          moves: it takes account of the earlier words, then {#if (shape?.experts ?? 0) > 0}asks a few <Term
              term="specialist"
              text="specialists"
            />{:else}runs its own small network{/if}.
        {:else if id === 'score'}
          After the last layer, the model gives a score to every token it knows: all {f.int(
            shape?.vocab_size,
          )} of them. A higher score means "more likely to come next". Here are the highest.
        {:else if id === 'pick'}
          Scores become chances, and one word is drawn. "Creativity" (temperature) spreads the chances out or
          sharpens them; the model also ignores long-shot words. The pick here is the one the engine actually
          drew: the sliders show what would change, they don't rewrite the reply.
        {:else if id === 'check'}
          {#if drafter === null}
            This server runs without a <Term term="helper" />, so there are no guesses to check: each step
            writes one word.
          {:else if !decode}
            There is nothing to check yet: this was the first word. From now on, a small <Term
              term="helper"
            /> guesses a few words ahead before each step, and the model checks all the guesses at once.
          {:else}
            Before this step, the <Term term="helper" /> guessed {f.plural(step.drafts.length, 'word')}. The
            model checked them all in one pass, keeping guesses only while they match what it would have
            written itself. {kept ? `It agreed with ${kept}` : 'It agreed with none'}{kept <
            step.drafts.length
              ? ' and wrote its own word where the helper was wrong'
              : ' and added one more of its own'}. So this step wrote {f.plural(step.out.length, 'word')} for the
            cost of one.
          {/if}
        {:else}
          The new {step.out.length > 1 ? 'words are' : 'word is'} turned back into text and sent to you. Then the
          journey starts again for the next words: about {f.int(step.step_ms)} ms each time on the cards.
        {/if}
      </p>

      <!-- the picture -->
      <div class="vis">
        {#if id === 'read'}
          {#if !decode}
            <div class="serif big-prompt">{s.prompt}</div>
            <div class="lbl down">↓ split into tokens</div>
            <div>
              {#if cached > 0}
                <span class={['rv', hid(0.05) && 'hid']}>
                  <span class="chip c" title="Restored from the prefix cache">+{cached} from memory</span>
                </span>
              {/if}
              {#each prompt as t, i (i)}
                <span class={['rv', hid(0.1 + (0.8 * i) / prompt.length) && 'hid']}>
                  <span class="chip" title="Token {i + 1} · id {t.id}">{prose(t.text) || '␠'}</span>
                </span>
              {/each}
            </div>
          {:else}
            {@const before = s.context.filter((t) => t !== null)}
            <div class="lbl gap6">Already in memory ({f.plural(s.context.length - 1, 'token')})</div>
            <div>
              {#if cached > 0}<span class="chip c">+{cached}</span>{/if}
              {#each before.slice(-10, -1) as t, i (i)}<span class="chip c">{prose(t)}</span>{/each}
            </div>
            <div class="lbl gap6 mt">Read in this step</div>
            <div>
              <span class={['rv', hid(0.1) && 'hid']}>
                <span class="chip now">{prose(last?.text ?? '') || '␠'}</span>
              </span>
              {#each guesses as g, i (i)}
                <span class={['rv', hid(0.35 + i * 0.2) && 'hid']}>
                  <span class="chip guess">{prose(g.text) || '␠'}</span>
                </span>
              {/each}
            </div>
            <div class={['lbl', 'rv', 'mt6', hid(0.85) && 'hid']}>
              <span class="k-now">newest word</span>
              {#if guesses.length > 0}&nbsp; <span class="k-guess">helper's guesses</span>{/if}
            </div>
          {/if}
        {:else if id === 'num'}
          {#each embedRows as r, i (r.row)}
            {@const values = embedding?.[r.i] ?? null}
            <div class="emb">
              <span class="chip c0">{prose(r.text) || '␠'}</span>
              <span class="lbl">→</span>
              <span class={['rv', 'bar', hid(0.1 + i * 0.12) && 'hid']}>
                {#if values}
                  {@const m = Math.max(...values.map(Math.abs), 1e-9)}
                  <svg
                    width="100%"
                    height="22"
                    viewBox="0 0 {values.length * 5} 22"
                    preserveAspectRatio="none"
                  >
                    {#each values as v, j (j)}
                      <rect
                        x={j * 5}
                        y="0"
                        width="4.2"
                        height="22"
                        fill={v < 0 ? 'var(--data-other)' : 'var(--data-decode-model)'}
                        fill-opacity={0.12 + 0.85 * (Math.abs(v) / m)}
                      />
                    {/each}
                  </svg>
                {:else}
                  <span class="empty-bar"></span>
                {/if}
              </span>
              <span class="lbl num nowrap">{f.int(shape?.hidden_size)} numbers</span>
            </div>
          {/each}
          {#if !decode && step.rows.length > embedRows.length}
            <div class="lbl">
              … and the same for the other {f.plural(step.rows.length - embedRows.length, 'token')}
            </div>
          {/if}
          {#if !embedding}
            <div class="lbl">
              {level === 'light'
                ? 'The numbers themselves are captured only at the full level.'
                : s.detail
                  ? 'The numbers were not captured for this step.'
                  : 'Loading this step…'}
            </div>
          {/if}
        {:else if id === 'think'}
          {#if shape}<Think {s} />{:else}<p class="lbl">
              The server does not describe the model's layers.
            </p>{/if}
        {:else if id === 'score'}
          <div class="row score">
            <div class="vocab">
              <div class="vocab-n num">{f.int(shape?.vocab_size)}</div>
              <div class="lbl">possible next tokens</div>
              <svg width="150" height="60" viewBox="0 0 150 60" aria-hidden="true">
                {#each { length: 60 } as _, i (i)}
                  <line
                    x1={i * 2.5}
                    x2={75 + (i - 30) * 0.4}
                    y1="0"
                    y2="60"
                    stroke="var(--data-other-soft)"
                    stroke-width="0.6"
                  />
                {/each}
              </svg>
            </div>
            <div class="bars">
              {#if !scores}<p class="lbl">
                  {s.detail ? 'No scores were captured for this row.' : 'Loading this step…'}
                </p>{/if}
              {#each top.slice(0, 8) as [tid, text, z], i (tid)}
                <div class={['rv', 'brow', hid(0.15 + i * 0.09) && 'hid']}>
                  <span class="mono tok">{prose(text) || '␠'}</span>
                  <div class="track">
                    <div
                      class="fill soft"
                      style:width="{Math.max(4, Math.min(100, ((z - maxLogit + 8) / 8) * 100))}%"
                    ></div>
                  </div>
                  <span class="num r">{f.fixed(z, 1)}</span>
                </div>
              {/each}
            </div>
          </div>
        {:else if id === 'pick'}
          <div class="pick">
            <div>
              {#if !scores}<p class="lbl">
                  {s.detail ? 'No scores were captured for this row.' : 'Loading this step…'}
                </p>{/if}
              {#each odds.slice(0, 8) as c (c.id)}
                <div class="brow wide">
                  <span class={['mono', 'tok', !c.kept && 't-muted', c.picked && 'picked']}>
                    {c.picked ? '› ' : '  '}{prose(c.text) || '␠'}
                  </span>
                  <div class="track tall">
                    <div
                      class="fill"
                      style:width="{s.p > 0.05 ? c.p * 100 : 0}%"
                      style:background={c.kept ? 'var(--data-decode-model)' : 'var(--data-other-soft)'}
                    ></div>
                  </div>
                  <span class="num r">{c.kept ? f.percent(c.p, c.p < 0.1 ? 1 : 0) : 'ignored'}</span>
                </div>
              {/each}
            </div>
            <div class="sliders">
              <label class="lbl slider">
                <span>Creativity (temperature) <b class="ink num">{f.fixed(s.temperature, 1)}</b></span>
                <input type="range" min="0.1" max="2" step="0.1" bind:value={s.temperature} />
                <span class="ends"><span>focused</span><span>adventurous</span></span>
              </label>
              <label class="lbl slider">
                <span>
                  Ignore long shots (top-p) <b class="ink">
                    keep the top {f.int((s.cut === 'p' ? s.cutValue : 0.95) * 100)}%
                  </b>
                </span>
                <input
                  type="range"
                  min="0.3"
                  max="1"
                  step="0.05"
                  value={s.cut === 'p' ? s.cutValue : 0.95}
                  oninput={(e) => {
                    s.cut = 'p';
                    s.cutValue = +e.currentTarget.value;
                  }}
                />
              </label>
              {#if picked !== null}
                <span class="lbl">
                  The engine drew <b class="ink mono">{prose(picked) || '␠'}</b>{seeded}.
                </span>
              {/if}
            </div>
          </div>
        {:else if id === 'check'}
          {#if drafter === null}
            <div class="row">
              <span class="chip now lg">{prose(step.out[0]?.text ?? '') || '␠'}</span>
              <span class="lbl">one word from one pass through the model</span>
            </div>
          {:else if !decode}
            <div class="row">
              <span class={['rv', hid(0.1) && 'hid']}>
                <span class="chip now lg">{prose(step.out[0]?.text ?? '') || '␠'}</span>
              </span>
              {#if nextGuesses}
                <span class={['rv', 'lbl', 'then', hid(0.4) && 'hid']}>then the helper guesses:</span>
                {#each nextGuesses as d, i (i)}
                  <span class={['rv', hid(0.55 + i * 0.12) && 'hid']}>
                    <span class="chip guess lg">{prose(d.text) || '␠'} ?</span>
                  </span>
                {/each}
              {/if}
            </div>
          {:else}
            <div class="row stretch">
              {#each step.drafts as d, i (i)}
                <div class={['rv', 'guess-card', d.accepted ? 'yes' : 'no', hid(0.1 + i * 0.22) && 'hid']}>
                  <div class="lbl">guess {i + 1}</div>
                  <div class="mono gw">{prose(d.text) || '␠'}</div>
                  <div class="verdict">
                    {#if d.accepted}✓ the model agrees{:else}× the model wrote <span class="mono">
                        {prose(step.out[i]?.text ?? '') || '␠'}
                      </span>{/if}
                  </div>
                </div>
              {/each}
              {#if kept === step.drafts.length}
                <div class={['rv', 'guess-card', 'bonus', hid(0.8) && 'hid']}>
                  <div class="lbl">bonus</div>
                  <div class="mono gw">{prose(step.out[step.out.length - 1]?.text ?? '') || '␠'}</div>
                  <div class="verdict">› the model's own next word</div>
                </div>
              {/if}
            </div>
            <div class={['rv', 'total', hid(0.9) && 'hid']}>
              <b>{f.plural(step.out.length, 'word')}</b> from one pass through the model
            </div>
          {/if}
        {:else}
          <div class="reply big">
            {#each reply as w, i (i)}<span class={[w.guessed ? 'g' : 'm', w.fresh && 'new']}>
                {w.text}
              </span>{/each}
          </div>
          <div class="row mt">
            {#if !s.finished}
              <button
                class="btn primary small"
                type="button"
                disabled={!s.canGenerate}
                onclick={() => s.generate()}
              >
                Generate the next words
              </button>
              <button class="btn small" type="button" disabled={!s.canGenerate} onclick={() => s.writeAll()}>
                Write the whole reply
              </button>
            {:else}
              <span class="badge ok">✓ The reply is complete</span>
            {/if}
          </div>
        {/if}
      </div>

      <!-- behind the scenes -->
      {#if s.detailed}
        <div class="why">
          <b>Behind the scenes</b>
          <dl>
            {#if id === 'read'}
              <dt>Tokens read</dt>
              <dd>
                {step.rows.length} (ids {step.rows
                  .slice(0, 4)
                  .map((r) => r.token_id)
                  .join(', ')}{step.rows.length > 4 ? ' …' : ''})
              </dd>
              <dt>Prefix cache</dt>
              <dd>{f.plural(cached, 'token')} restored</dd>
              <dt>Source</dt>
              <dd>engine trace: tokens, cached_tokens</dd>
            {:else if id === 'num'}
              <dt>Table</dt>
              <dd>{f.int(shape?.vocab_size)} rows × {f.int(shape?.hidden_size)} numbers</dd>
              <dt>Source</dt>
              <dd>engine trace, full capture: first 64 values per row</dd>
            {:else if id === 'think' && shape}
              {@const a = shape.layers.filter((l) => l.kind === 'attention').length}
              <dt>Layers</dt>
              <dd>
                {shape.layers.length}: {a} full attention{#if shape.layers.length > a}, {shape.layers.length -
                    a} Gated DeltaNet{/if}
              </dd>
              {#if shape.experts > 0}
                <dt>Experts</dt>
                <dd>
                  {expertsLine}
                </dd>
              {:else if shape.intermediate_size}
                <dt>Feed-forward</dt>
                <dd>
                  {f.int(shape.hidden_size)} → {f.int(shape.intermediate_size)} → {f.int(shape.hidden_size)}
                </dd>
              {/if}
              {#if (s.devices?.length ?? 1) > 1}
                <dt>Between layers</dt>
                <dd>the cards add their partial results over PCIe</dd>
              {/if}
              <dt>Source</dt>
              <dd>engine trace: attention top-16 keys, router picks, state deltas</dd>
            {:else if id === 'score'}
              <dt>Scores</dt>
              <dd>
                {f.int(shape?.vocab_size)} logits per scored row; the engine sends the top {top.length || 64}
              </dd>
              <dt>Rows scored</dt>
              <dd>
                {decode
                  ? `${s.detail?.scores.length ?? '…'}: the newest word and each guess up to the first miss`
                  : 'only the last prompt token'}
              </dd>
              <dt>Source</dt>
              <dd>engine trace: scores</dd>
            {:else if id === 'pick'}
              <dt>Formula</dt>
              <dd>p = e<sup>z/T</sup> ÷ Σ e<sup>z/T</sup>, over the tokens top-p keeps</dd>
              {#if sampling}
                <dt>Settings</dt>
                <dd>
                  {settingsLine} (this request)
                </dd>
              {/if}
              <dt>Source</dt>
              <dd>engine trace: top {top.length || 64} scores and the pick</dd>
            {:else if id === 'check'}
              <dt>Drafter</dt>
              <dd>{drafter ? `${drafter.name}, depth ${drafter.depth}` : 'none'}</dd>
              <dt>Rule</dt>
              <dd>
                a guess is kept while it equals the model's own pick, so the reply is exactly what the model
                alone would write
              </dd>
              <dt>Source</dt>
              <dd>engine trace: drafts, accepted</dd>
            {:else}
              <dt>Sent</dt>
              <dd>{f.plural(step.out.length, 'token')} in one streamed chunk</dd>
              <dt>Step</dt>
              <dd class="num">
                {f.fixed(step.step_ms, 1)} ms{#if step.decode_floor_ms}, {f.fixed(
                    step.step_ms / step.decode_floor_ms,
                    2,
                  )} × floor{/if}
              </dd>
              <dt>Source</dt>
              <dd>engine trace: step</dd>
            {/if}
          </dl>
        </div>
      {/if}

      <div class="row controls">
        <button class="btn small" type="button" disabled={s.si === 0} onclick={() => s.goStop(s.si - 1)}>
          ◀ Back
        </button>
        <button class="btn small play" type="button" onclick={() => s.togglePlay()}>
          {s.playing ? '❚❚ Pause' : '▶ Play'}
        </button>
        <button
          class="btn small"
          type="button"
          disabled={s.si === STOPS.length - 1}
          onclick={() => s.goStop(s.si + 1)}
        >
          Next ▶
        </button>
        <button class="btn quiet small to" type="button" onclick={() => s.toFull()}>
          See this in the full picture →
        </button>
        <span class="lbl keys"><kbd>←</kbd> <kbd>→</kbd> stop · <kbd>space</kbd> play</span>
      </div>
    </div>

    <CardsPanel {s} />
  </div>
</section>

<style>
  .guided {
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .top {
    gap: 6px 14px;
  }
  .jt {
    font-size: 15px;
  }
  .end {
    margin-left: auto;
  }
  .rail {
    display: grid;
    grid-template-columns: repeat(7, minmax(0, 1fr));
    position: relative;
  }
  .rail::before {
    content: '';
    position: absolute;
    left: 7%;
    right: 7%;
    top: 17px;
    height: 2px;
    background: var(--line-rule);
  }
  .stop {
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 5px;
    background: none;
    border: 0;
    font: inherit;
    color: var(--muted);
    cursor: pointer;
    padding: 0 4px;
    text-align: center;
  }
  .dotc {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    border: 2px solid var(--line-control);
    background: var(--white);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 14px;
    color: var(--muted);
    position: relative;
    z-index: 1;
    transition:
      background-color var(--base) var(--ease),
      border-color var(--base) var(--ease);
  }
  .stop.done .dotc {
    border-color: var(--ink);
    color: var(--ink);
  }
  .stop.on .dotc {
    background: var(--ink);
    border-color: var(--ink);
    color: var(--white);
  }
  .stop.on {
    color: var(--ink);
    font-weight: 650;
  }
  .l {
    font-size: 12.5px;
    line-height: 1.25;
  }
  .stage {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 370px;
    gap: 16px;
    align-items: stretch;
  }
  .view {
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
  }
  .title {
    font-size: 22px;
    font-weight: 720;
    font-stretch: 110%;
    letter-spacing: -0.01em;
  }
  .tech {
    font-size: 12px;
  }
  .say {
    font-family: var(--serif);
    font-size: 18px;
    line-height: 1.5;
    max-width: 62ch;
  }
  .vis {
    min-height: 300px;
    border: 1px solid var(--line-soft);
    border-radius: 10px;
    padding: 14px;
    background: #fafbfc;
    min-width: 0;
  }
  .big-prompt {
    font-size: 19px;
    margin-bottom: 14px;
  }
  .down {
    margin-bottom: 8px;
    font-size: 14px;
  }
  .gap6 {
    margin-bottom: 6px;
  }
  .mt {
    margin-top: 12px;
  }
  .mt6 {
    margin-top: 6px;
  }
  .k-now {
    border: 1.5px solid var(--data-decode-model);
    padding: 0 5px;
    border-radius: 4px;
  }
  .k-guess {
    border: 1.5px dashed var(--data-weights-prompts);
    padding: 0 5px;
    border-radius: 4px;
  }
  .emb {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 9px;
  }
  .c0 {
    margin: 0;
    min-width: 70px;
    text-align: center;
  }
  .bar {
    flex: 1;
    display: block;
    min-width: 0;
  }
  .bar svg {
    display: block;
  }
  .empty-bar {
    display: block;
    height: 22px;
    border-radius: 3px;
    background: repeating-linear-gradient(90deg, var(--line-soft) 0 4px, transparent 4px 5px);
  }
  .nowrap {
    white-space: nowrap;
  }
  .score {
    gap: 18px;
    align-items: center;
  }
  .vocab {
    text-align: center;
  }
  .vocab-n {
    font-size: 34px;
    font-weight: 720;
    font-stretch: 110%;
  }
  .bars {
    flex: 1;
    min-width: 260px;
  }
  .brow {
    display: grid;
    grid-template-columns: 110px 1fr 50px;
    gap: 10px;
    align-items: center;
    margin-bottom: 7px;
  }
  .brow.wide {
    grid-template-columns: 120px 1fr 58px;
    margin-bottom: 8px;
  }
  .tok {
    font-size: 14px;
    white-space: pre;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .picked {
    font-weight: 700;
  }
  .track {
    height: 12px;
    background: var(--line-soft);
    border-radius: 3px;
  }
  .track.tall,
  .track.tall .fill {
    height: 14px;
  }
  .fill {
    height: 12px;
    border-radius: 3px;
    transition: width 0.5s var(--ease);
  }
  .fill.soft {
    background: var(--data-other-soft);
  }
  .r {
    text-align: right;
  }
  .pick {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 240px;
    gap: 20px;
    align-items: start;
  }
  .sliders {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .slider {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .slider input {
    accent-color: var(--data-decode-model);
  }
  .ends {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
  }
  .ink {
    color: var(--ink);
  }
  .lg {
    font-size: 16px;
    padding: 8px 14px;
  }
  .then {
    font-size: 15px;
  }
  .stretch {
    align-items: stretch;
    gap: 12px;
  }
  .guess-card {
    border-radius: 10px;
    padding: 10px 14px;
    min-width: 120px;
    background: var(--white);
  }
  .guess-card.yes {
    border: 1.5px solid var(--data-weights-prompts);
  }
  .guess-card.no {
    border: 1.5px dashed var(--data-other-soft);
  }
  .guess-card.bonus {
    border: 1.5px solid var(--data-decode-model);
  }
  .gw {
    font-size: 17px;
    margin: 4px 0;
    white-space: pre;
  }
  .verdict {
    font-weight: 650;
  }
  .total {
    margin-top: 14px;
    font-size: 15px;
  }
  .reply.big {
    font-size: 19px;
  }
  .why {
    background: var(--fill-inset);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
  }
  dl {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 3px 12px;
    margin: 4px 0 0;
  }
  dt {
    color: var(--muted);
  }
  dd {
    margin: 0;
    font-variant-numeric: tabular-nums;
  }
  .play {
    min-width: 92px;
  }
  .to {
    color: var(--link);
  }
  .keys {
    margin-left: auto;
  }
  @media (max-width: 1100px) {
    .stage {
      grid-template-columns: 1fr;
    }
  }
  @media (max-width: 700px) {
    .l {
      font-size: 11px;
    }
    .say {
      font-size: 16px;
    }
    .pick {
      grid-template-columns: 1fr;
    }
    .keys {
      display: none;
    }
  }
</style>
