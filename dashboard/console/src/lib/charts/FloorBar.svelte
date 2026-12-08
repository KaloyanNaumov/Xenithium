<script lang="ts">
  /** A value against its mark: a step against its floor, the pool against its size. */
  interface Props {
    /** Shares of the track, 0 to 1 */
    value: number;
    mark?: number | null;
    colour: string;
  }
  let { value, mark = null, colour }: Props = $props();
  const clamp = (n: number) => Math.max(0, Math.min(1, n));
</script>

<span class="track" aria-hidden="true">
  <span class="fill" style:width="{clamp(value) * 100}%" style:background={colour}></span>
  {#if mark !== null}<span class="mark" style:left="{clamp(mark) * 100}%"></span>{/if}
</span>

<style>
  .track {
    display: block;
    position: relative;
    height: 8px;
    border-radius: 4px;
    background: var(--line-soft);
    margin: 6px 0 2px;
  }
  .fill {
    position: absolute;
    inset: 0 auto 0 0;
    border-radius: 4px;
    transition: width var(--slow) var(--ease);
  }
  .mark {
    position: absolute;
    top: -3px;
    width: 2px;
    height: 14px;
    margin-left: -1px;
    transition: left var(--slow) var(--ease);
    background: var(--ink);
  }
</style>
