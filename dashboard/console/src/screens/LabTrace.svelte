<script lang="ts">
  /**
   * Lab › Request trace: one request from text to reply, step by step, and what the cards do at every moment.
   * Every number comes from the engine's request trace, the model's
   * shape and the cards it runs on (the devices endpoint); "~" marks what is modelled.
   */
  import { onDestroy, onMount, untrack } from 'svelte';
  import Alert from '../components/Alert.svelte';
  import LabTabs from '../components/LabTabs.svelte';
  import PageHead from '../components/PageHead.svelte';
  import FullPicture from '../components/trace/FullPicture.svelte';
  import Guided from '../components/trace/Guided.svelte';
  import Seg from '../components/trace/Seg.svelte';
  import * as f from '../lib/format/format.ts';
  import { chip, perfetto, replyWords, STOPS, type TraceFile } from '../lib/logic/trace.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';
  import { EXAMPLES, TraceState, type Maths } from './trace.svelte.ts';

  const app = getApp();
  const s = new TraceState(app);

  const route = $derived(app.router.route);
  const step = $derived(s.step);
  const cached = $derived(s.tokens?.cached_tokens ?? 0);
  const reply = $derived(replyWords(s.steps, s.cur + 1));
  const capped = $derived(s.request?.capped ?? false);
  const level = $derived(s.request?.level ?? s.level);
  const dropped = $derived(s.done?.dropped_steps ?? 0);
  const restarted = $derived(s.done?.reason === 'restarted');
  const settingHref = $derived(href('configure', app.modelId, { setting: 'XEN_TRACE' }));
  const techShown = $derived(s.detailed || s.view === 'full');

  onMount(() => {
    const q = untrack(() => route.query);
    const id = q.get('request');
    const prompt = q.get('prompt');
    if (id) void s.open(id);
    else if (prompt) {
      s.prompt = prompt;
      void s.generate();
    }
  });
  onDestroy(() => {
    s.dispose();
    document.body.classList.remove('trace-focus');
  });
  $effect(() => {
    document.body.classList.toggle('trace-focus', s.focus);
  });

  function pickExample(e: Event & { currentTarget: HTMLSelectElement }): void {
    const v = e.currentTarget.value;
    e.currentTarget.value = '';
    if (v === '') return;
    s.prompt = EXAMPLES[Number(v)] ?? s.prompt;
    void s.generate();
  }

  function download(name: string, data: unknown): void {
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportTrace(): void {
    if (!s.request || !s.tokens) return;
    const file: TraceFile = {
      format: 'xenithium.trace/1',
      exported_at_ms: app.now(),
      request: s.request,
      tokens: s.tokens,
      steps: s.steps,
      details: Object.values(s.details),
      devices: s.devices ?? [],
    };
    download(`trace-${s.request.id}.json`, file);
  }

  function exportPerfetto(): void {
    if (!s.request) return;
    download(
      `trace-${s.request.id}.perfetto.json`,
      perfetto(s.steps, Object.values(s.details), s.devices ?? []),
    );
  }

  function typing(e: KeyboardEvent): boolean {
    const t = e.target;
    return t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
  }

  function onkeydown(e: KeyboardEvent): void {
    if (e.metaKey || e.ctrlKey || e.altKey || typing(e) || document.querySelector('dialog[open]')) return;
    const k = e.key;
    if (k === 'g') {
      e.preventDefault();
      void s.generate();
      return;
    }
    if (!step) return;
    if (s.view === 'guided') {
      if (k === 'ArrowRight') s.goStop(s.si + 1);
      else if (k === 'ArrowLeft') s.goStop(s.si - 1);
      else if (k === ' ' && !(e.target instanceof HTMLButtonElement)) {
        e.preventDefault();
        s.togglePlay();
      }
      return;
    }
    const maths: Record<string, Maths> = { e: 'emb', a: 'att', x: 'exp', p: 'prob' };
    if (k === 'Escape') {
      if (s.maths) s.maths = null;
      else if (s.focus) s.focus = false;
    } else if (k === 'ArrowLeft') s.goStep(s.cur - 1);
    else if (k === 'ArrowRight') s.goStep(s.cur + 1);
    else if (k === 'ArrowUp') {
      e.preventDefault();
      s.goLayer(s.layer - 1);
    } else if (k === 'ArrowDown') {
      e.preventDefault();
      s.goLayer(s.layer + 1);
    } else if (k === 'h') s.nextHead(1);
    else if (k === 'f') s.focus = !s.focus;
    else if (maths[k]) s.maths = maths[k];
  }
</script>

<svelte:window {onkeydown} />

<PageHead
  title="Lab"
  sub="See how the model turns your prompt into a reply, and what the graphics cards do at every moment."
>
  {#snippet actions()}
    <span class="lbl">Show</span>
    <Seg
      big
      label="View"
      options={[
        ['guided', 'Guided steps'],
        ['full', 'Full picture'],
      ]}
      value={s.view}
      onpick={(v) => s.setView(v)}
    />
  {/snippet}
</PageHead>

<div class="trace stack">
  <LabTabs on="trace" />

  <!-- the prompt -->
  <section class={['card', 'prompt', s.focus && 'hide-focus']} aria-label="Your prompt">
    <form
      class="row ask"
      onsubmit={(e) => {
        e.preventDefault();
        void s.generate();
      }}
    >
      <label class="lbl grow">
        Your prompt
        <input class="pin" bind:value={s.prompt} autocomplete="off" maxlength="2000" />
      </label>
      <select class="btn ex" aria-label="Try an example" onchange={pickExample}>
        <option value="">Try an example</option>
        {#each EXAMPLES as e, i (e)}<option value={i}>
            {e.length > 34 ? `${e.slice(0, 30)}…` : e}
          </option>{/each}
      </select>
      <button class="btn primary" type="submit" disabled={!s.canGenerate && s.traced === s.prompt.trim()}>
        Generate the next words <kbd class="dark">g</kbd>
      </button>
      <button
        class="btn"
        type="button"
        disabled={!s.canGenerate && s.traced === s.prompt.trim()}
        onclick={() => s.writeAll()}
      >
        Write the whole reply
      </button>
    </form>
    {#if s.tokens}
      <div class="toks" aria-label="Tokens of the prompt and the reply">
        {#if cached > 0}<span class="tk c" title="Restored from the prefix cache">
            +{cached} from memory
          </span>{/if}
        {#each s.tokens.prompt as t, i (i)}<span class="tk" title="Token · id {t.id}">
            {chip(t.text)}
          </span>{/each}
        {#each reply as w, i (i)}<span
            class={['tk', w.guessed ? 'gd' : 'g']}
            title={w.guessed ? 'Guessed by the helper, confirmed' : 'Chosen by the model'}
          >
            {chip(w.text)}
          </span>{/each}
      </div>
    {/if}
    <div class="row lbl foot">
      <span class="row nw">
        Speed <Seg
          label="Speed"
          options={[
            [1, 'calm'],
            [0.45, 'quick'],
            [0, 'no motion'],
          ]}
          value={s.speed}
          onpick={(v) => s.setSpeed(v)}
        />
      </span>
      <span>Your words go to the real server. Watching never changes the reply.</span>
      <span class="badge ok">✓ bit-exact: the trace only reads</span>
    </div>
  </section>

  <!-- what stops a trace, or limits it -->
  {#if s.problem?.kind === 'off'}
    <Alert level="error" title="Tracing is off on this server." text="Request tracing is set to off.">
      {#snippet actions()}<a class="btn" href={settingHref}>Open Request tracing</a>{/snippet}
    </Alert>
  {:else if s.problem?.kind === 'stopped'}
    <Alert level="error" title="The server is stopped." text="Start it to trace a request.">
      {#snippet actions()}<a class="btn" href={href('serve')}>Open Serve</a>{/snippet}
    </Alert>
  {:else if s.problem?.kind === 'forbidden'}
    <Alert
      level="neutral"
      title="This trace can't be opened here."
      text="Only requests started from this console, or traced with the admin token, can be opened."
    />
  {:else if s.problem?.kind === 'missing'}
    <Alert
      level="neutral"
      title="This trace is no longer kept."
      text="The server keeps finished traces until it needs their room. Trace the request again to see it."
    />
  {:else if s.problem?.kind === 'failed'}
    <Alert level="error" title="The request was not traced." text={s.problem.text}>
      {#snippet actions()}<button class="btn" type="button" onclick={() => s.start()}>
          Try again
        </button>{/snippet}
    </Alert>
  {/if}
  {#if capped && !s.problem}
    <Alert
      level="warning"
      title="Traced at {level}: the server allows up to {level}."
      text={level === 'light' ? 'Attention and state are not captured.' : null}
    >
      {#snippet actions()}<a class="btn" href={settingHref}>Open Request tracing</a>{/snippet}
    </Alert>
  {/if}
  {#if restarted}
    <Alert
      level="error"
      title="The server restarted at step {(s.done?.steps ?? 0) + 1}."
      text="The trace stops there."
    />
  {:else if dropped > 0}
    <Alert
      level="warning"
      title="Steps 1–{dropped} were dropped from the trace to keep it in its {level === 'full'
        ? 512
        : 64} MiB."
      text="The reply is complete."
    />
  {/if}

  {#if !step}
    <section class="card empty" aria-label="Request trace">
      {#if s.starting}
        <p class="lbl" role="status">Tracing the request…</p>
      {:else if !s.problem}
        <p class="serif">Trace a request to see it from text to reply.</p>
        <p class="lbl">Write a prompt, or try an example, then press Generate the next words.</p>
      {/if}
    </section>
  {:else if s.view === 'guided'}
    <Guided {s} />
  {:else}
    <FullPicture {s} />
  {/if}

  {#if step}
    <section class={['card', 'pad', s.focus && 'hide-focus']} aria-label="The reply so far">
      <div class="row legend-row">
        <b class="h">The reply so far</b>
        <span class="lbl">
          <span class="k-g">word</span> guessed by the helper and confirmed · <span class="k-m">word</span>
          chosen by the model · <span class="k-new">new</span> this step
        </span>
      </div>
      <div class="reply">
        <span class="lbl ui">{s.prompt}</span><br />
        {#each reply as w, i (i)}<span class={[w.guessed ? 'g' : 'm', w.fresh && 'new']}>
            {w.text}
          </span>{/each}
        {#if s.finished}<span class="badge ok end">✓ The reply is complete</span>{/if}
      </div>
    </section>

    {#if techShown}
      <section class={['card', 'steps', s.focus && 'hide-focus']} aria-label="Steps">
        <div class="spread sh">
          <b class="h">Every step so far</b>
          <span class="src">engine trace · Level Zero kernel timestamps</span>
        </div>
        <div class="scroll">
          <table class="t">
            <thead>
              <tr>
                <th>Step</th><th>Read</th><th class="r">Guesses kept</th><th>Words out</th><th class="r">
                  Shared with
                </th><th class="r">Time</th><th class="r">× floor</th>
              </tr>
            </thead>
            <tbody>
              {#each s.steps.slice(0, s.shown) as x, i (x.step)}
                <tr
                  class={[i === s.cur && 'on']}
                  tabindex="0"
                  aria-current={i === s.cur ? 'true' : undefined}
                  onclick={() => s.goStep(i)}
                  onkeydown={(e) => e.key === 'Enter' && s.goStep(i)}
                >
                  <td class="num">{x.step}</td>
                  <td>
                    {x.phase === 'decode'
                      ? f.plural(x.rows.length, 'token')
                      : `${f.plural(x.rows.length, 'prompt token')}`}
                  </td>
                  <td class="r num">
                    {x.phase === 'decode' && x.drafts.length
                      ? `${x.drafts.filter((d) => d.accepted).length} of ${x.drafts.length}`
                      : '-'}
                  </td>
                  <td class="mono words">{x.out.map((o) => chip(o.text)).join(' │ ')}</td>
                  <td class="r num">{x.phase === 'decode' ? f.plural(x.streams - 1, 'stream') : '-'}</td>
                  <td class="r num">{f.fixed(x.step_ms, 1)} ms</td>
                  <td class="r num">
                    {x.decode_floor_ms ? `${f.fixed(x.step_ms / x.decode_floor_ms, 2)} ×` : '-'}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>

      <div class={['row', s.focus && 'hide-focus']}>
        <button class="btn" type="button" disabled={!s.request} onclick={exportTrace}>
          Export trace (.json)
        </button>
        <button class="btn" type="button" disabled={!s.request} onclick={exportPerfetto}>
          Export for Perfetto
        </button>
        {#if Object.keys(s.details).length < s.shown}
          <span class="lbl">
            Exports hold the step details opened so far: {Object.keys(s.details).length} of {s.shown}.
          </span>
        {/if}
      </div>
    {/if}
  {/if}
  <span class="vh" aria-live="polite">{step ? `${s.si + 1}. ${STOPS[s.si]?.title}` : ''}</span>
</div>

<style>
  .trace {
    gap: 14px;
  }
  .prompt {
    padding: 14px 18px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .ask {
    gap: 10px;
    align-items: flex-end;
  }
  .grow {
    flex: 1 1 380px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .pin {
    font: inherit;
    font-family: var(--serif);
    font-size: 17px;
    width: 100%;
    border: 1px solid var(--line-control);
    border-radius: 8px;
    padding: 9px 12px;
    min-height: 44px;
    color: var(--ink);
    background: var(--white);
  }
  .ex {
    font-weight: 500;
  }
  kbd {
    font-family: var(--mono);
    font-size: 11.5px;
    border: 1px solid var(--line-control);
    border-bottom-width: 2px;
    border-radius: 4px;
    padding: 0 5px;
    background: var(--white);
    color: var(--ink);
  }
  kbd.dark {
    background: var(--ink-2);
    color: var(--white);
    border-color: var(--muted);
  }
  .toks {
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
    min-height: 22px;
  }
  .tk {
    font-family: var(--mono);
    font-variant-ligatures: none;
    font-size: 12px;
    padding: 0 5px;
    border-radius: 4px;
    border: 1px solid var(--line-rule);
    line-height: 19px;
    white-space: pre;
    background: var(--white);
  }
  .tk.c {
    background: var(--paper);
    border-color: var(--paper);
    color: var(--muted);
  }
  .tk.g {
    box-shadow: inset 0 -2px 0 var(--data-decode-model);
    border-color: var(--data-decode-model-soft);
  }
  .tk.gd {
    box-shadow: inset 0 -2px 0 var(--data-weights-prompts);
    border-color: var(--data-weights-prompts-soft);
  }
  .foot {
    gap: 8px 20px;
  }
  .nw {
    flex-wrap: nowrap;
    gap: 6px;
  }
  .empty {
    padding: 40px 18px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    align-items: center;
    text-align: center;
  }
  .empty .serif {
    font-family: var(--serif);
    font-size: 19px;
  }
  .h {
    font-size: 15px;
  }
  .legend-row {
    gap: 6px 18px;
    align-items: baseline;
  }
  .k-g {
    border-bottom: 2px solid var(--data-weights-prompts);
  }
  .k-m {
    border-bottom: 2px dotted var(--data-decode-model);
  }
  .k-new {
    background: var(--fill-selected);
    padding: 0 3px;
    border-radius: 3px;
  }
  .ui {
    font-family: var(--ui);
  }
  .end {
    margin-left: 8px;
    vertical-align: 2px;
  }
  .steps {
    padding: 10px 6px 4px;
  }
  .sh {
    padding: 0 10px 4px;
  }
  .src {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
  }
  .scroll {
    overflow: auto;
    max-height: 240px;
  }
  .steps tr {
    cursor: pointer;
  }
  .steps tr.on td {
    background: var(--fill-selected);
  }
  .words {
    white-space: pre;
  }
  .r {
    text-align: right;
  }
  /* Shared by the views: words as chips, and parts that appear as a stop plays */
  .trace :global(.reply) {
    font-family: var(--serif);
    font-size: 17px;
    line-height: 1.9;
    white-space: pre-wrap;
  }
  .trace :global(.reply .g) {
    border-bottom: 2px solid var(--data-weights-prompts);
  }
  .trace :global(.reply .m) {
    border-bottom: 2px dotted var(--data-decode-model);
  }
  .trace :global(.reply .new) {
    background: var(--fill-selected);
    border-radius: 3px;
  }
  .trace :global(.chip) {
    display: inline-block;
    font-family: var(--mono);
    font-variant-ligatures: none;
    font-size: 14px;
    padding: 2px 7px;
    border-radius: 6px;
    border: 1px solid var(--line-control);
    background: var(--white);
    margin: 0 4px 6px 0;
    white-space: pre;
    line-height: 20px;
  }
  .trace :global(.chip.c) {
    background: var(--line-soft);
    border-color: var(--line-soft);
    color: var(--muted);
  }
  .trace :global(.chip.guess) {
    border: 1.5px dashed var(--data-weights-prompts);
  }
  .trace :global(.chip.now) {
    border: 1.5px solid var(--data-decode-model);
  }
  .trace :global(.rv) {
    display: inline-block;
    transition:
      opacity 0.35s var(--ease),
      transform 0.35s var(--ease);
  }
  .trace :global(div.rv) {
    display: block;
  }
  .trace :global(.rv.hid) {
    opacity: 0;
    transform: translateY(4px);
  }
  .trace :global(kbd) {
    font-family: var(--mono);
    font-size: 11.5px;
    border: 1px solid var(--line-control);
    border-bottom-width: 2px;
    border-radius: 4px;
    padding: 0 5px;
    background: var(--white);
    color: var(--ink);
  }
  :global(body.trace-focus nav[aria-label='Console']) {
    display: none;
  }
  :global(body.trace-focus) .hide-focus {
    display: none;
  }
  @media (prefers-reduced-motion: reduce) {
    .trace :global(*) {
      transition: none !important;
      animation: none !important;
    }
  }
</style>
