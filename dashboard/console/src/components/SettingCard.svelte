<script lang="ts">
  /** The selected setting, full width: what it does, its values, what a value costs, and the plan of each value. */
  import type { SettingDef } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import {
    changesOutput,
    display,
    equal,
    invalid,
    normalise,
    outOfReach,
    type PriceRows,
    type Problem,
    type ValueRow,
  } from '../lib/logic/settings.ts';
  import Alert from './Alert.svelte';
  import PriceCard from './PriceCard.svelte';

  interface Props {
    def: SettingDef;
    value: string;
    savedValue: string;
    /** What the running server uses, when it differs from the file */
    runningValue: string | null;
    problem: Problem | undefined;
    rows: PriceRows;
    /** One plan per value; empty while it runs or for a setting outside the plan */
    table: ValueRow[];
    /** A new value, normalised */
    onchange: (value: string) => void;
    onfix: (key: string, value: string) => void;
  }
  let { def, value, savedValue, runningValue, problem, rows, table, onchange, onfix }: Props = $props();

  /** What is typed in the custom field, kept as typed while it is being typed */
  let custom = $state<string | null>(null);
  /** The list's last entry was chosen: the folder is typed instead of picked */
  let naming = $state(false);

  /** The list's own entry for "another folder": a position never equals it */
  const OTHER_FOLDER = 'other';
  const listedAt = $derived(def.values.findIndex((v) => equal(def, v, value)));
  const typingFolder = $derived(def.folder_list && (naming || listedAt < 0));
  const listChoice = $derived(typingFolder ? OTHER_FOLDER : String(listedAt));

  const changed = $derived(!equal(def, value, savedValue));
  // The pool's own setting already names the pool in its first column.
  const isPool = $derived(def.key === 'XEN_KV_POOL_TOKENS');
  // A MoE model's plans also say how many experts each value leaves in VRAM.
  const withExperts = $derived(table.some((r) => r.experts !== null));
  const inexactNow = $derived(changesOutput(def, value));
  const beyond = $derived(outOfReach(def));
  const isNumber = $derived(def.type === 'int' || def.type === 'float');
  // "off" and "auto" are words of a number setting: the field stays empty for a number.
  const isWord = $derived(isNumber && !Number.isFinite(Number(value)) && custom === null);

  function pick(v: string): void {
    custom = null;
    onchange(normalise(def, v));
  }

  function chooseFromList(choice: string): void {
    naming = choice === OTHER_FOLDER;
    if (!naming) pick(def.values[Number(choice)] ?? def.default);
  }

  function type(text: string): void {
    custom = text;
    onchange(normalise(def, text));
  }
</script>

<section class="card panel turn" aria-label={def.name}>
  <div class="spread">
    <div>
      <h2 class="big">{def.name}</h2>
      <span class="mono lbl keyline">
        {def.key} · saved {display(def, savedValue)} · default {display(def, def.default)}{runningValue ===
        null
          ? ''
          : ` · running ${display(def, runningValue)}`}
      </span>
    </div>
    <div class="row">
      {#if def.inexact_values.length > 0}
        <span class={['badge', inexactNow && 'warning']}>
          {inexactNow ? '! changes output' : 'bit-exact'}
        </span>
      {/if}
      {#if changed}<span class="badge changed">● changed, not saved</span>{/if}
    </div>
  </div>
  {#if !def.relevant}
    <Alert
      level="neutral"
      title="Not read by this model"
      text="{def.irrelevant_reason ?? 'This model ignores it'}. A launch passes it at its default."
    />
  {/if}
  {#if problem}
    <Alert level={problem.level} title={problem.text}>
      {#snippet actions()}
        {#each problem.fixes as fix (fix.label)}
          <button type="button" class="btn small" onclick={() => onfix(fix.key, fix.value)}>
            {fix.label}
          </button>
        {/each}
      {/snippet}
    </Alert>
  {/if}
  <div class={['body', table.length > 0 && 'with-table']}>
    <div class="stack">
      <p class="help">{def.help}</p>
      <div class="row values">
        {#if def.folder_list}
          <select
            class="inp mono wide"
            aria-label={def.name}
            value={listChoice}
            disabled={!def.relevant}
            onchange={(e) => chooseFromList(e.currentTarget.value)}
          >
            {#each def.values as v, i (v)}
              <option value={String(i)}>{display(def, v)}</option>
            {/each}
            <option value={OTHER_FOLDER}>Another folder…</option>
          </select>
          {#if value !== '' && !typingFolder}<span class="lbl mono folder">{value}</span>{/if}
        {:else}
          {#each def.values as v (v)}
            <button
              type="button"
              class="btn mono num chip"
              aria-pressed={equal(def, v, value)}
              disabled={!def.relevant || beyond.includes(v)}
              title={beyond.includes(v) ? invalid(def, v) : null}
              onclick={() => pick(v)}
            >
              {display(def, v)}
            </button>
          {/each}
        {/if}
        {#if def.custom && (!def.folder_list || typingFolder)}
          <label class="lbl row or">
            {def.values.length > 0 && !def.folder_list ? 'or' : ''}
            <input
              class={['inp mono num', def.type === 'path' || def.type === 'text' ? 'wide' : '']}
              value={custom ?? (isWord ? '' : value)}
              placeholder={isWord ? display(def, value) : ''}
              inputmode={isNumber ? 'decimal' : 'text'}
              disabled={!def.relevant}
              aria-label="Custom {def.name}{def.unit ? `, ${def.unit}` : ''}"
              aria-invalid={problem?.source === 'value'}
              oninput={(e) => type(e.currentTarget.value)}
            />
            {#if def.unit}<span aria-hidden="true">{def.unit}</span>{/if}
          </label>
        {/if}
        {#if !equal(def, value, def.default) && def.relevant}
          <button type="button" class="btn quiet" onclick={() => pick(def.default)}>
            Use default ({display(def, def.default)})
          </button>
        {/if}
      </div>
      {#if beyond.length > 0 && def.max !== null}
        <p class="lbl num">
          {beyond.map((v) => display(def, v)).join(' and ')}
          {beyond.length === 1 ? 'is' : 'are'} for models with a longer context. This model supports up to
          {f.int(def.max)}.
        </p>
      {/if}
      <PriceCard {rows} changesOutput={inexactNow} />
    </div>
    {#if table.length > 0}
      <div class="scroll-x">
        <table class="t">
          <caption class="vh">The plan of each value of {def.name}</caption>
          <thead>
            <tr>
              <th>Value</th>
              {#if !isPool}<th class="r">KV pool, tokens</th>{/if}
              <th class="r">KV per card</th>
              <th class="r">Free VRAM after</th>
              {#if withExperts}<th class="r">Experts in VRAM</th>{/if}
              <th class="r">vs saved</th>
            </tr>
          </thead>
          <tbody>
            {#each table as r (r.value)}
              <tr class={{ on: r.current }}>
                <td class="mono">
                  {#if r.current}<b>› {r.label}</b>{:else}{r.label}{/if}
                </td>
                {#if r.refused}
                  <td colspan={(isPool ? 3 : 4) + (withExperts ? 1 : 0)} class="r t-error refused">
                    × {r.refused}
                  </td>
                {:else}
                  {#if !isPool}<td class={['r', r.current && 'bold']}>{r.pool}</td>{/if}
                  <td class={['r', r.current && 'bold']}>{r.perCard}</td>
                  <td class={['r', r.current && 'bold']}>{r.free}</td>
                  {#if withExperts}<td class={['r', r.current && 'bold']}>{r.experts ?? f.DASH}</td>{/if}
                  <td class={['r', r.current ? 'bold' : 't-muted']}>{r.versus}</td>
                {/if}
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
  </div>
</section>

<style>
  .panel {
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    container-type: inline-size;
  }
  .turn > :global(*) {
    animation: appear var(--base) var(--ease);
  }
  .keyline {
    font-size: 12px;
    overflow-wrap: anywhere;
  }
  .body {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 18px;
    align-items: start;
  }
  /* A wide card puts the value table beside the words, so both are read without scrolling. */
  @container (min-width: 900px) {
    .body.with-table {
      grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr);
    }
  }
  .help {
    font-family: var(--serif);
    font-size: 15.5px;
    line-height: 1.55;
    max-width: 68ch;
  }
  .values {
    gap: 6px;
  }
  .chip {
    font-size: 12.5px;
  }
  .or {
    gap: 6px;
    margin-left: 6px;
  }
  .folder {
    overflow-wrap: anywhere;
  }
  .values .inp.wide {
    width: min(420px, 100%);
  }
  .or .inp {
    width: 110px;
  }
  .or .inp.wide {
    width: min(320px, 60vw);
  }
  .refused {
    font-size: 13px;
  }
  .bold {
    font-weight: 700;
  }
</style>
