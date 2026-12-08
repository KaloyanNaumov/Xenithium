<script lang="ts">
  /** One answer: its text, optionally coloured by where each piece came from, and its footer. */
  import type { Currency } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { blocks, draftedWords, inline, tokPerSecond, type Message, type Piece } from '../lib/logic/chat.ts';
  import { cachedShare } from '../lib/logic/cost.ts';
  import { REQUEST_TRACE } from '../lib/features.ts';
  import Alert from './Alert.svelte';
  import CopyButton from './CopyButton.svelte';
  import { href } from '../lib/state/route.ts';

  interface Props {
    message: Message;
    overlay: boolean;
    writing: boolean;
    currency: Currency;
    drafter: string | null;
    last: boolean;
    onretry: () => void;
    onoverlay: (on: boolean) => void;
    /** The question this answers, to trace it again in Lab */
    prompt?: string;
  }
  let {
    message: m,
    overlay,
    writing,
    currency,
    drafter,
    last,
    onretry,
    onoverlay,
    prompt = '',
  }: Props = $props();
  /** Lab opens the answer's own trace, or sends the same prompt again with tracing on (none while it is hidden) */
  const traceHref = $derived(
    !REQUEST_TRACE
      ? null
      : m.traceId
        ? href('lab', 'trace', { request: m.traceId })
        : prompt !== ''
          ? href('lab', 'trace', { prompt })
          : null,
  );

  const traced = $derived(overlay && m.pieces.length > 0);
  const count = $derived(traced ? draftedWords(m.pieces) : null);
  const stats = $derived(m.stats);
  const usage = $derived(stats?.usage ?? null);
  const cached = $derived(
    usage ? cachedShare(usage.prompt_tokens, usage.prompt_tokens_details?.cached_tokens ?? 0) : null,
  );
  let open = $state<number | null>(null);

  /** Paragraphs of pieces: the overlay changes the background, never the text. */
  const paragraphs = $derived.by(() => {
    const out: { piece: Piece; text: string; index: number }[][] = [[]];
    m.pieces.forEach((piece, index) => {
      piece.text.split(/(\n{2,})/).forEach((part, i) => {
        if (i % 2 === 1) out.push([]);
        else if (part !== '') out.at(-1)?.push({ piece, text: part, index });
      });
    });
    return out.filter((p) => p.length > 0);
  });

  /** The arrow keys read a traced answer piece by piece; the pointer opens one by itself. */
  function key(e: KeyboardEvent): void {
    if (e.key === 'Escape' && open !== null) open = null;
    else if (e.key === 'ArrowRight') open = Math.min(m.pieces.length - 1, (open ?? -1) + 1);
    else if (e.key === 'ArrowLeft') open = Math.max(0, (open ?? 1) - 1);
    else return;
    e.preventDefault();
  }

  const SOURCE = {
    draft: 'accepted draft',
    lookup: 'accepted lookup',
    model: "the model's own token",
  } as const;

  function about(p: Piece): string {
    return [
      SOURCE[p.source],
      `step ${p.step}: ${p.accepted} of ${p.drafted} drafts accepted`,
      p.logprob === null ? null : `probability ${f.percent(Math.exp(p.logprob))}`,
      p.t_ms === null ? null : `at ${f.ms(p.t_ms, 0)}`,
    ]
      .filter(Boolean)
      .join(' · ');
  }
</script>

<article class="answer" aria-busy={writing}>
  {#if m.thinking !== ''}
    <details class="think">
      <summary>{writing && m.text === '' ? 'Thinking…' : 'Thinking'}</summary>
      <div class="serif pre">{m.thinking}</div>
    </details>
  {/if}
  <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
  <div
    class={['serif', traced && 'loose']}
    role={traced ? 'group' : undefined}
    aria-label={traced
      ? 'The answer and how it was generated. Arrow keys read it piece by piece.'
      : undefined}
    tabindex={traced ? 0 : undefined}
    onkeydown={traced ? key : undefined}
  >
    {#if traced}
      {#each paragraphs as para, i (i)}
        <p>
          {#each para as x, j (j)}<span
              class={[x.piece.source === 'model' ? 'model' : 'draft', open === x.index && 'open']}
              title={about(x.piece)}
              role="presentation"
              onclick={() => (open = open === x.index ? null : x.index)}
            >
              {x.text}
            </span>{/each}
        </p>
      {/each}
    {:else}
      {#each blocks(m.text) as b, i (i)}
        {#if b.kind === 'code'}
          <div class="code">
            <div class="spread lbl">
              <span class="mono">{b.language}</span><CopyButton text={b.text} what="code" small />
            </div>
            <pre class="mono">{b.text}</pre>
          </div>
        {:else}
          <p class="pre">
            {#each inline(b.text) as r, j (j)}{#if r.style === 'code'}<code class="mono">
                  {r.text}
                </code>{:else if r.style === 'bold'}<b>{r.text}</b>{:else}{r.text}{/if}{/each}
          </p>
        {/if}
      {/each}
    {/if}
    {#if writing && m.text === '' && m.thinking === ''}<p class="t-muted" role="status">
        Reading the prompt…
      </p>{/if}
  </div>

  {#if traced && open !== null && m.pieces[open]}
    <p class="lbl num" role="status">"{m.pieces[open]?.text.trim()}" · {about(m.pieces[open] as Piece)}</p>
  {/if}
  {#if count}
    <div class="key num">
      <span>
        <span class="draft sample">word</span> drafted{drafter ? ` by ${drafter}` : ''} and accepted
      </span>
      <span><span class="model sample">word</span> chosen by the model</span>
      <span>{count.drafted} of {count.total} words came from accepted drafts</span>
    </div>
  {:else if overlay && !writing && m.text !== ''}
    <p class="lbl">This answer was made without the trace. The next one will show how it was generated.</p>
  {/if}

  {#if m.error}
    <Alert level="error" title="The answer stopped" text={m.error}>
      {#snippet actions()}
        {#if last}<button type="button" class="btn small" onclick={onretry}>Try again</button>{/if}
      {/snippet}
    </Alert>
  {:else if m.stopped}
    <p class="lbl">
      Stopped. {#if last}<button type="button" class="link" onclick={onretry}>Answer again</button>{/if}
    </p>
  {:else if m.cut}
    <p class="lbl">
      {m.text === '' ? 'The reply ran out of tokens while thinking' : 'The reply stopped at its token limit'}:
      raise Most tokens in a reply in This chat.
      {#if last}<button type="button" class="link" onclick={onretry}>Answer again</button>{/if}
    </p>
  {/if}

  {#if stats && usage}
    <div class="lbl num foot">
      {#if stats.ttft_ms !== null}
        <span>
          first token {f.seconds(stats.ttft_ms)}<span class="wide">
            {cached !== null && cached > 0 ? `, ${f.percent(cached)} of the prompt from cache` : ''}
          </span>
        </span>
      {/if}
      <span>{f.tokPerSec(tokPerSecond(stats))}</span>
      {#if stats.tokens_per_step !== null}<span>
          {f.fixed(stats.tokens_per_step, 1)} tokens per step
        </span>{/if}
      <span class="wide">{f.plural(usage.completion_tokens, 'token')}</span>
      {#if stats.cost !== null}
        <span class="wide">
          {stats.basis === 'tokens'
            ? `${f.money(stats.cost, currency)} at your token prices`
            : `${f.estimate(f.money(stats.cost, currency))} at today's prices`}
        </span>
      {/if}
      {#if overlay && traceHref}<a href={traceHref}>Trace this reply in Lab</a>{/if}
    </div>
  {/if}
  {#if !writing && m.text !== ''}
    <div class="row phone">
      <CopyButton text={m.text} what="answer" />
      <button type="button" class="btn" aria-pressed={overlay} onclick={() => onoverlay(!overlay)}>
        How it was generated
      </button>
    </div>
  {/if}
</article>

<style>
  .answer {
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-width: 0;
  }
  .serif {
    max-width: 72ch;
    font-family: var(--serif);
    font-size: 16px;
    line-height: 1.6;
    overflow-wrap: anywhere;
  }
  .serif p {
    margin: 0 0 12px;
  }
  .serif p:last-child {
    margin-bottom: 0;
  }
  .loose p {
    line-height: 1.9;
    white-space: pre-wrap;
  }
  .pre {
    white-space: pre-wrap;
  }
  .draft {
    background: var(--data-weights-prompts-soft);
    border-bottom: 2px solid var(--data-weights-prompts);
  }
  .model {
    border-bottom: 2px dotted var(--data-decode-model);
  }
  .open {
    outline: 2px solid var(--ink);
    outline-offset: 1px;
    border-radius: 2px;
  }
  .sample {
    padding: 0 3px;
  }
  .key {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 16px;
    font-size: 12.5px;
    color: var(--ink-2);
    background: var(--fill-inset);
    border-radius: 8px;
    padding: 8px 12px;
  }
  .foot {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 14px;
  }
  .think summary {
    cursor: pointer;
    font-size: 12.5px;
    color: var(--muted);
  }
  .think .serif {
    margin-top: 6px;
    padding-left: 12px;
    border-left: 2px solid var(--line-soft);
    font-size: 14.5px;
    color: var(--ink-2);
  }
  .code {
    margin: 0 0 12px;
    border: 1px solid var(--line-soft);
    border-radius: 8px;
    overflow: hidden;
    font-family: var(--ui);
  }
  .code .spread {
    padding: 4px 6px 4px 12px;
    align-items: center;
    background: var(--fill-inset);
  }
  pre {
    margin: 0;
    padding: 10px 12px;
    overflow-x: auto;
    font-size: 12.5px;
    line-height: 1.55;
  }
  code {
    font-size: 0.85em;
    background: var(--fill-inset);
    border-radius: 4px;
    padding: 1px 4px;
  }
  .phone {
    display: none;
  }
  @media (max-width: 800px) {
    .phone {
      display: flex;
    }
    .phone :global(.btn) {
      min-height: 44px;
    }
  }
  @media (max-width: 560px) {
    .serif {
      line-height: 1.55;
    }
    .wide {
      display: none;
    }
    .foot {
      font-size: 12px;
    }
  }
</style>
