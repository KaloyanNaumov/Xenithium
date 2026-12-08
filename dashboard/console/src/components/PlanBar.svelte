<script lang="ts">
  /** VRAM by part, left to right. One bar stands for every card when all are split alike. */
  import SplitBar from '../lib/charts/SplitBar.svelte';
  import type { Plan } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { cardsAlike, planSegments } from '../lib/logic/settings.ts';

  let { plan }: { plan: Plan } = $props();
  const cards = $derived(cardsAlike(plan) ? plan.cards.slice(0, 1) : plan.cards);
</script>

<div class="stack">
  {#each cards as card (card.index)}
    {#if cards.length > 1}<span class="lbl">Card {card.index}</span>{/if}
    <SplitBar
      segments={planSegments(card)}
      format={(n) => f.gib(n)}
      height={22}
      ariaLabel={cards.length > 1 ? `Card ${card.index} VRAM` : 'VRAM of each card'}
    />
  {/each}
</div>
