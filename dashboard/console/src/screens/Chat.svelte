<script lang="ts">
  /** An ordinary chat, with one optional layer for the curious. */
  import { tick, untrack } from 'svelte';
  import { flip } from 'svelte/animate';
  import Alert from '../components/Alert.svelte';
  import Answer from '../components/Answer.svelte';
  import Dialog from '../components/Dialog.svelte';
  import Icon from '../components/Icon.svelte';
  import * as engine from '../lib/api/engine.ts';
  import { KEYS } from '../lib/features.ts';
  import * as f from '../lib/format/format.ts';
  import { moving, rise, scrollBehavior } from '../lib/motion.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href, type Screen } from '../lib/state/route.ts';
  import { ChatState } from './chat.svelte.ts';

  const app = getApp();
  const s = new ChatState(app);

  let draft = $state('');
  let listOpen = $state(false);
  let settingsOpen = $state(false);
  let removing = $state<string | null>(null);
  let tempText = $state<string | null>(null);
  let maxText = $state<string | null>(null);
  let drafter = $state<string | null>(null);
  let box = $state.raw<HTMLElement | null>(null);
  /** The reader is at the newest message, so the view follows it. */
  let following = $state(true);
  let input = $state.raw<HTMLTextAreaElement | null>(null);

  $effect(() => {
    if (app.live)
      void engine.stats().then(
        (x) => (drafter = x.spec?.drafter ?? null),
        () => (drafter = null),
      );
  });

  // Leaving the screen ends the answer being written; what came so far is kept.
  $effect(() => () => s.stop());

  const title = $derived(s.current?.title ?? 'New chat');
  const presetLine = $derived(
    app.server?.preset
      ? `Preset ${app.server.preset.label} · ${app.server.preset.exact ? 'bit-exact' : 'output changes slightly'}`
      : 'No preset',
  );
  const why = $derived(
    !app.modelId
      ? 'No model is chosen. Pick one in Configure.'
      : app.server?.state === 'stopped'
        ? 'The server is stopped.'
        : !app.live || app.server?.state === 'draining'
          ? 'The server is starting. Chat opens when it serves.'
          : null,
  );
  const sampling = $derived(
    s.settings.temperature === 0
      ? 'Greedy: the same prompt gives the same answer, alone or under load.'
      : 'Sampled: the same prompt can give different answers. Set 0 for the same answer every time.',
  );
  const NAV: [Screen, string][] = [
    ['serve', 'Serve'],
    ['power', 'Power and cost'],
    ['logs', 'Logs'],
    ['configure', 'Configure'],
    ...(KEYS ? [['keys', 'Keys'] as [Screen, string]] : []),
    ['console', 'Console settings'],
  ];

  async function submit(e?: SubmitEvent): Promise<void> {
    e?.preventDefault();
    if (why || s.busy || draft.trim() === '') return;
    const text = draft;
    draft = '';
    following = true;
    await s.send(text);
    input?.focus();
  }

  function key(e: KeyboardEvent): void {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      void submit();
    }
  }

  /** Within a line or two of the end counts as at the end. */
  const NEAR = 64;

  function toEnd(behavior: ScrollBehavior = 'instant'): void {
    box?.scrollTo({ top: box.scrollHeight, behavior });
  }

  /** Where the last scroll left the view, to tell the reader moving up from this view's own scrolls. */
  let lastTop = 0;

  // A scroll event arrives a frame after its scroll: by then a reply may have grown (its footer appears when the
  // stream ends), so this view's own scroll to the end reads as short of it. Only moving up leaves the end; the
  // resize observer catches up with the growth while the view follows.
  function onscroll(): void {
    if (!box) return;
    if (box.scrollHeight - box.scrollTop - box.clientHeight < NEAR) following = true;
    else if (box.scrollTop < lastTop) following = false;
    lastTop = box.scrollTop;
  }

  // Whatever makes the messages or their window taller or shorter: an answer, the overlay, the keyboard.
  function watch(content: HTMLElement): () => void {
    const ro = new ResizeObserver(() => {
      if (untrack(() => following)) toEnd();
    });
    ro.observe(content);
    if (content.parentElement) ro.observe(content.parentElement);
    return () => ro.disconnect();
  }

  // A conversation opens at its newest message.
  $effect(() => {
    void s.currentId;
    following = true;
    void tick().then(() => toEnd());
  });

  function setTemperature(text: string): void {
    const n = Number(text.replace(',', '.'));
    if (text.trim() !== '' && Number.isFinite(n) && n >= 0 && n <= 2) {
      s.settings.temperature = n;
      tempText = null;
      s.saveSettings();
    } else tempText = text;
  }

  function setMax(text: string): void {
    const n = Number(text.replace(/[,\s_]/g, ''));
    if (Number.isInteger(n) && n >= 1) {
      s.settings.max_tokens = n;
      maxText = null;
      s.saveSettings();
    } else maxText = text;
  }

  function pick(id: string): void {
    s.open(id);
    listOpen = false;
    tempText = null;
    maxText = null;
  }

  function fresh(): void {
    s.start();
    listOpen = false;
    tempText = null;
    maxText = null;
    input?.focus();
  }
</script>

{#snippet conversations()}
  <nav class="convos" aria-label="Conversations">
    <button type="button" class="btn primary new" onclick={fresh}>New chat</button>
    <div class="convolist">
      {#each s.list as c (c.id)}
        <div class={['convo', c.id === s.currentId && 'on']} animate:flip={moving()} in:rise={{ y: -6 }}>
          <button type="button" class="pick" aria-current={c.id === s.currentId} onclick={() => pick(c.id)}>
            <span class="name">{c.title}</span>
            <span class="lbl">{f.when(c.updated_ms, app.now())}</span>
          </button>
          <button type="button" class="del" aria-label="Delete {c.title}" onclick={() => (removing = c.id)}>
            <Icon name="close" size={14} />
          </button>
        </div>
      {:else}
        <p class="lbl none">Conversations stay in this browser.</p>
      {/each}
    </div>
    <div class="links">
      <button
        type="button"
        class="pick"
        onclick={() => {
          listOpen = false;
          settingsOpen = true;
        }}
      >
        Chat settings
      </button>
      {#each NAV as [screen, name] (screen)}<a href={href(screen)}>{name}</a>{/each}
    </div>
  </nav>
{/snippet}

{#snippet chatSettings()}
  <div class="about">
    <span class="lbl">Model</span>
    <span class="mono">{app.modelId ?? 'none'}</span>
    <span class="lbl">{presetLine}</span>
  </div>
  <label class="field">
    Temperature
    <input
      class="inp num"
      value={tempText ?? String(s.settings.temperature)}
      aria-invalid={tempText !== null}
      onchange={(e) => setTemperature(e.currentTarget.value)}
    />
    {#if tempText !== null}<span class="t-error">× Enter a number from 0 to 2.</span>{/if}
  </label>
  <label class="field">
    Most tokens in a reply
    <input
      class="inp num"
      value={maxText ?? f.int(s.settings.max_tokens)}
      aria-invalid={maxText !== null}
      onchange={(e) => setMax(e.currentTarget.value)}
    />
    {#if maxText !== null}<span class="t-error">× Enter a whole number above 0.</span>{/if}
  </label>
  <label class="field">
    System prompt
    <textarea class="inp" rows="4" bind:value={s.settings.system} onchange={() => s.saveSettings()}
    ></textarea>
  </label>
  <label class="check">
    <input type="checkbox" bind:checked={s.settings.think} onchange={() => s.saveSettings()} />
    Think before answering
  </label>
  <span class="lbl">{sampling}</span>
  <span class="lbl">
    These apply to this chat only. Server defaults are in <a href={href('configure')}>Configure</a>.
  </span>
{/snippet}

<div class="phonehead">
  <button
    type="button"
    class="btn quiet icon"
    aria-label="Conversations"
    aria-expanded={listOpen}
    onclick={() => (listOpen = true)}
  >
    <Icon name="menu" size={20} />
  </button>
  <div class="phonetitle">
    <h1>{title}</h1>
    <span class="lbl mono">{app.modelId ?? ''}</span>
  </div>
  <button type="button" class="btn quiet icon" aria-label="New chat" onclick={fresh}>
    <Icon name="plus" size={20} />
  </button>
</div>

<div class="cols">
  <div class="card side">{@render conversations()}</div>

  <section class="card talk" aria-label={title}>
    <div class="top">
      <h1>{title}</h1>
      <div class="row">
        <label class="check">
          <input
            type="checkbox"
            checked={s.overlay}
            onchange={(e) => s.setOverlay(e.currentTarget.checked)}
          />
          Show how it was generated
        </label>
        <button type="button" class="btn tune" onclick={() => (settingsOpen = true)}>
          <Icon name="tune" />Chat settings
        </button>
      </div>
    </div>
    <div class="view">
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div
        class="scroll"
        bind:this={box}
        {onscroll}
        role="log"
        aria-label="Conversation"
        aria-busy={s.busy}
        tabindex="0"
      >
        <div class="messages" {@attach watch}>
          {#each s.messages as m, i (m.id)}
            <div class={['message', m.role]} in:rise>
              {#if m.role === 'user'}
                <div class="question"><span class="vh">You:</span>{m.text}</div>
              {:else}
                <Answer
                  message={m}
                  overlay={s.overlay}
                  writing={s.writing?.message.id === m.id}
                  currency={app.power?.currency ?? 'USD'}
                  {drafter}
                  last={i === s.messages.length - 1}
                  onretry={() => s.retry()}
                  onoverlay={(on) => s.setOverlay(on)}
                  prompt={s.messages[i - 1]?.role === 'user' ? (s.messages[i - 1]?.text ?? '') : ''}
                />
              {/if}
            </div>
          {:else}
            <p class="sub hint">
              Ask {app.modelId ?? 'the model'} anything. Each answer shows its first-token time, its speed and what
              it cost.
            </p>
          {/each}
        </div>
      </div>
      {#if !following && s.messages.length > 0}
        <button
          type="button"
          class="btn latest"
          transition:rise
          onclick={() => {
            if (s.busy) following = true;
            toEnd(s.busy ? 'instant' : scrollBehavior());
          }}
        >
          <Icon name="down" />Newest message
        </button>
      {/if}
    </div>
    {#if s.storeFull}
      <Alert
        level="warning"
        title="This browser's storage is full"
        text="Older conversations are not kept. Delete some to make room."
      />
    {/if}
    {#if why}
      <div class="stopped">
        <Alert level={app.server?.state === 'stopped' ? 'error' : 'neutral'} title={why}>
          {#snippet actions()}
            <a class="btn small" href={href(app.modelId ? 'serve' : 'configure')}>
              Open {app.modelId ? 'Serve' : 'Configure'}
            </a>
          {/snippet}
        </Alert>
      </div>
    {/if}
    <form onsubmit={submit}>
      <label class="field">
        <span class="cap">Message</span>
        <textarea
          class="inp"
          rows="2"
          placeholder="Ask anything"
          bind:this={input}
          bind:value={draft}
          onkeydown={key}
          disabled={why !== null}></textarea>
      </label>
      {#if s.busy}
        <button type="button" class="btn send" onclick={() => s.stop()}>Stop</button>
      {:else}
        <button type="submit" class="btn primary send" disabled={why !== null || draft.trim() === ''}>
          Send
        </button>
      {/if}
    </form>
  </section>

  <aside class="card settings" aria-label="Chat settings">
    <h2>This chat</h2>
    {@render chatSettings()}
  </aside>
</div>

{#if listOpen}
  <Dialog title="Chat" side="left" width={320} onclose={() => (listOpen = false)}>
    {@render conversations()}
  </Dialog>
{/if}
{#if settingsOpen}
  <Dialog title="This chat" side="right" width={340} onclose={() => (settingsOpen = false)}>
    {@render chatSettings()}
  </Dialog>
{/if}

{#if removing}
  {@const c = s.list.find((x) => x.id === removing)}
  <Dialog title={`Delete "${c?.title ?? ''}"?`} onclose={() => (removing = null)}>
    <p>The conversation is removed from this browser. It is kept nowhere else.</p>
    {#snippet actions()}
      <button type="button" class="btn" onclick={() => (removing = null)}>Cancel</button>
      <button
        type="button"
        class="btn danger"
        onclick={() => {
          if (removing) s.remove(removing);
          removing = null;
        }}
      >
        Delete
      </button>
    {/snippet}
  </Dialog>
{/if}

<style>
  .cols {
    display: grid;
    grid-template-columns: minmax(190px, 240px) minmax(0, 1fr) minmax(230px, 280px);
    grid-template-rows: minmax(0, 1fr);
    gap: 12px;
    flex: 1;
    min-height: 0;
  }
  .side {
    padding: 10px;
    min-height: 0;
    display: flex;
  }
  .convos {
    display: flex;
    flex-direction: column;
    gap: 4px;
    flex: 1;
    min-width: 0;
    min-height: 0;
  }
  .convolist {
    display: flex;
    flex-direction: column;
    gap: 4px;
    position: relative;
    overflow-y: auto;
    min-height: 0;
  }
  .new {
    justify-content: center;
    margin-bottom: 6px;
    flex: none;
  }
  .convo {
    display: flex;
    align-items: center;
    border-radius: 8px;
    flex: none;
    transition: background-color var(--fast) var(--ease);
  }
  .convo:hover {
    background: var(--fill-inset);
  }
  .convo.on {
    background: var(--data-decode-model-soft);
  }
  .pick {
    all: unset;
    box-sizing: border-box;
    cursor: pointer;
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 9px 12px;
    border-radius: 8px;
  }
  .pick:focus-visible,
  .del:focus-visible {
    outline: 2px solid var(--data-decode-model);
    outline-offset: -2px;
  }
  .name {
    font-size: 13.5px;
    overflow-wrap: anywhere;
  }
  .on .name {
    font-weight: 650;
  }
  /* Muted text does not reach 4.5:1 on the selected ground. */
  .on .lbl {
    color: var(--ink-2);
  }
  .del {
    all: unset;
    cursor: pointer;
    padding: 8px;
    min-width: 14px;
    color: var(--muted);
    opacity: 0;
    transition: opacity var(--fast) var(--ease);
  }
  .convo:hover .del,
  .del:focus-visible {
    opacity: 1;
  }
  .none {
    padding: 4px 12px;
  }
  .links {
    display: none;
  }
  .talk {
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .top {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 12px;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    border-bottom: 1px solid var(--line-soft);
  }
  .top h1 {
    font-size: 18px;
  }
  .tune {
    display: none;
  }
  .view {
    position: relative;
    flex: 1;
    min-height: 0;
    display: flex;
  }
  .scroll {
    /* Positioned, so hidden text inside scrolls with it instead of lengthening the page. */
    position: relative;
    flex: 1;
    min-width: 0;
    overflow-y: auto;
    overscroll-behavior: contain;
  }
  .scroll:focus-visible {
    outline-offset: -3px;
  }
  .messages {
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    min-height: 100%;
  }
  .message {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .question {
    align-self: flex-end;
    max-width: 70%;
    background: var(--paper);
    border-radius: 12px 12px 2px 12px;
    padding: 10px 14px;
    font-family: var(--serif);
    font-size: 16px;
    line-height: 1.6;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  .hint {
    margin: auto;
    text-align: center;
    max-width: 44ch;
  }
  .latest {
    position: absolute;
    bottom: 12px;
    left: 50%;
    margin-left: -80px;
    width: 160px;
    justify-content: center;
    border-radius: 999px;
    min-height: 36px;
    box-shadow: 0 6px 20px rgb(18 24 38 / 0.16);
  }
  .stopped {
    padding: 0 18px 12px;
  }
  form {
    border-top: 1px solid var(--line-soft);
    padding: 12px 18px;
    display: flex;
    gap: 10px;
    align-items: flex-end;
    flex: none;
  }
  form .field {
    flex: 1;
    min-width: 0;
  }
  textarea {
    width: 100%;
    font-size: 14.5px;
  }
  form textarea {
    field-sizing: content;
    min-height: 62px;
    max-height: 30dvh;
  }
  .send {
    min-height: 44px;
  }
  .settings {
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    overflow-y: auto;
    min-height: 0;
  }
  .settings > :global(*) {
    flex: none;
  }
  .about {
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-size: 13px;
  }
  .phonehead {
    display: none;
  }
  @media (hover: none) {
    .del {
      opacity: 1;
    }
  }
  /* The chat's settings move into a drawer before the conversation gets narrow. */
  @media (max-width: 1240px) {
    .cols {
      grid-template-columns: minmax(180px, 220px) minmax(0, 1fr);
    }
    .settings {
      display: none;
    }
    .tune {
      display: inline-flex;
    }
  }
  @media (max-width: 800px) {
    .phonehead {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      background: var(--white);
      border-bottom: 1px solid var(--line-rule);
      flex: none;
    }
    .icon {
      min-height: 44px;
      min-width: 44px;
      justify-content: center;
      padding: 0;
    }
    .phonetitle {
      display: flex;
      flex-direction: column;
      flex: 1;
      min-width: 0;
    }
    .phonetitle h1 {
      font-size: 15px;
      font-stretch: 100%;
      letter-spacing: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .phonetitle span {
      font-size: 11.5px;
      overflow-wrap: anywhere;
    }
    .cols {
      grid-template-columns: minmax(0, 1fr);
      gap: 0;
    }
    .side,
    .top {
      display: none;
    }
    .pick {
      min-height: 44px;
      justify-content: center;
    }
    .links {
      display: flex;
      flex-direction: column;
      border-top: 1px solid var(--line-soft);
      margin-top: 6px;
      padding-top: 6px;
    }
    .links a {
      padding: 0 12px;
      min-height: 44px;
      display: flex;
      align-items: center;
      color: var(--ink);
      text-decoration: none;
    }
    .talk {
      border: 0;
      border-radius: 0;
    }
    .messages {
      padding: 16px;
      gap: 14px;
    }
    .question {
      max-width: 82%;
      border-radius: 14px 14px 3px 14px;
      padding: 10px 13px;
      line-height: 1.55;
    }
    form {
      background: var(--white);
      border-top-color: var(--line-rule);
      padding: 10px 12px 18px;
      gap: 8px;
    }
    .cap {
      position: absolute;
      left: -9999px;
    }
    textarea {
      font-size: 16px;
    }
    form textarea {
      min-height: 47px;
      resize: none;
    }
  }
</style>
