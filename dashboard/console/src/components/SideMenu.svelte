<script lang="ts">
  import { KEYS, LAB } from '../lib/features.ts';
  import * as f from '../lib/format/format.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href, type Screen } from '../lib/state/route.ts';

  let { open }: { open: boolean } = $props();
  const app = getApp();

  const ALL_GROUPS: { group: string; items: [Screen, string][] }[] = [
    {
      group: 'Set up',
      items: [
        ['configure', 'Configure'],
        ['presets', 'Presets'],
        ['keys', 'Keys'],
      ],
    },
    {
      group: 'Run',
      items: [
        ['serve', 'Serve'],
        ['power', 'Power and cost'],
        ['logs', 'Logs'],
      ],
    },
    {
      group: 'Measure',
      items: [
        ['benchmarks', 'Benchmarks'],
        ['lab', 'Lab'],
      ],
    },
    { group: 'Use', items: [['chat', 'Chat']] },
  ];
  const MENU = ALL_GROUPS.map((m) => ({
    group: m.group,
    items: m.items.filter(([screen]) => (LAB || screen !== 'lab') && (KEYS || screen !== 'keys')),
  }));

  /** The ink pill behind the current page; it slides to the next one. */
  let pill = $state.raw<{ x: number; y: number; w: number; h: number } | null>(null);
  let nav = $state.raw<HTMLElement | null>(null);

  function place(): void {
    const a = nav?.querySelector<HTMLElement>('a[aria-current="page"]');
    pill = a?.offsetWidth ? { x: a.offsetLeft, y: a.offsetTop, w: a.offsetWidth, h: a.offsetHeight } : null;
  }

  $effect(() => {
    void app.router.route.screen;
    void app.machine;
    void open;
    place();
  });
  $effect(() => {
    if (!nav) return;
    const ro = new ResizeObserver(place);
    ro.observe(nav);
    return () => ro.disconnect();
  });

  const vram = $derived(app.machine?.cards.reduce((s, c) => s + c.vram_gib, 0) ?? 0);
</script>

<nav class={{ open, piled: pill !== null }} aria-label="Console" bind:this={nav}>
  {#if pill}
    <div
      class="pill"
      style:width="{pill.w}px"
      style:height="{pill.h}px"
      style:transform="translate({pill.x}px, {pill.y}px)"
    ></div>
  {/if}
  {#each MENU as m (m.group)}
    <div class="group" aria-hidden="true">{m.group}</div>
    {#each m.items as [screen, name] (screen)}
      {@const on = app.router.route.screen === screen}
      <a href={href(screen)} class={{ on }} aria-current={on ? 'page' : undefined}>
        <span>{name}</span>
        {#if screen === 'power' && app.power}
          <span class="num cost">{f.money(app.power.cost_today, app.power.currency)}</span>
        {/if}
      </a>
    {/each}
  {/each}
  <a
    href={href('console')}
    class={['own', app.router.route.screen === 'console' && 'on']}
    aria-current={app.router.route.screen === 'console' ? 'page' : undefined}
  >
    Console settings
  </a>
  {#if app.machine}
    <div class="machine">
      <span class="lbl">This machine</span>
      <span class="cards">{f.cardsText(app.machine.cards)}</span>
      <span class="lbl num">{f.int(vram)} GiB VRAM · {f.int(app.machine.ram_gib)} GiB RAM</span>
      <span class="lbl mono commit">engine {app.machine.engine.commit}</span>
    </div>
  {/if}
</nav>

<style>
  nav {
    position: relative;
    display: flex;
    flex-direction: column;
    gap: 2px;
    flex: 1 1 200px;
    max-width: 232px;
    padding: 12px 12px 24px;
  }
  .group {
    font-size: 11.5px;
    font-weight: 650;
    color: var(--muted);
    padding: 14px 12px 4px;
  }
  a {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    min-height: 38px;
    padding: 0 12px;
    border-radius: 8px;
    color: var(--ink-2);
    text-decoration: none;
    font-size: 14px;
    position: relative;
    transition:
      background-color var(--fast) var(--ease),
      color var(--base) var(--ease);
  }
  a:hover {
    background: var(--fill-hover);
    color: var(--ink);
  }
  a.on {
    background: var(--ink);
    color: var(--white);
    font-weight: 650;
  }
  .piled a.on {
    background: transparent;
  }
  .pill {
    position: absolute;
    top: 0;
    left: 0;
    border-radius: 8px;
    background: var(--ink);
    transition:
      transform var(--slow) var(--ease),
      width var(--slow) var(--ease),
      height var(--slow) var(--ease);
  }
  @media (forced-colors: active) {
    .pill {
      display: none;
    }
    .piled a.on {
      background: Highlight;
    }
  }
  .cost {
    font-size: 12px;
    opacity: 0.8;
  }
  .machine {
    margin-top: 18px;
    padding: 12px;
    border: 1px solid var(--line-rule);
    border-radius: 10px;
    background: var(--white);
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .own {
    margin-top: 14px;
  }
  .cards {
    font-size: 13px;
    font-weight: 600;
  }
  .commit {
    font-size: 11.5px;
  }
  @media (max-width: 800px) {
    nav {
      flex: 1 0 100%;
      max-width: none;
      flex-flow: row wrap;
      padding: 8px 16px;
      border-bottom: 1px solid var(--line-rule);
    }
    .group,
    .machine {
      display: none;
    }
    a {
      min-height: 44px;
    }
  }
  @media (max-width: 560px) {
    nav {
      display: none;
      background: var(--white);
    }
    nav.open {
      display: flex;
      flex-direction: column;
      animation: appear var(--base) var(--ease);
    }
    .own {
      margin-top: 0;
    }
  }
</style>
