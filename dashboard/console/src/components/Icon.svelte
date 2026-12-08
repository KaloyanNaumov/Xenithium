<script lang="ts" module>
  const PATHS = {
    bolt: ['M13 3L5 13.5h6L10 21l8-10.5h-6z'],
    bell: ['M6 16V11a6 6 0 0 1 12 0v5l1.5 2h-15z', 'M10 20.5a2 2 0 0 0 4 0'],
    restart: ['M4.5 12a7.5 7.5 0 1 0 2.2-5.3', 'M4.5 4.5v4h4'],
    chevron: ['M9 6l6 6-6 6'],
    upload: ['M12 16V4.5', 'M7.5 9 12 4.5 16.5 9', 'M4.5 15.5v4h15v-4'],
    download: ['M12 4.5V16', 'M7.5 11.5 12 16l4.5-4.5', 'M4.5 19.5h15'],
    play: ['M8 5.5v13l10.5-6.5z'],
    menu: ['M4 7h16M4 12h16M4 17h16'],
    down: ['M12 5v13', 'M6.5 12.5 12 18l5.5-5.5'],
    back: ['M15 6l-6 6 6 6'],
    key: ['M14.5 9.5a4.5 4.5 0 1 1-9 0 4.5 4.5 0 0 1 9 0', 'M13.2 12.7 20 19.5M17 16.5l-2 2'],
    tune: [
      'M4 7h9M17 7h3M4 17h3M11 17h9',
      'M17 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
      'M11 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
    ],
    calendar: ['M4.5 6.5h15v13h-15z', 'M4.5 10.5h15M8.5 4v4M15.5 4v4'],
    plus: ['M12 5v14M5 12h14'],
    close: ['M6 6l12 12M18 6L6 18'],
    table: ['M4 5.5h16v13H4z', 'M4 10h16M4 14.5h16M10 5.5v13'],
    search: ['M17.5 11a6.5 6.5 0 1 1-13 0 6.5 6.5 0 0 1 13 0', 'M16 16l4.5 4.5'],
  } as const;
  export type IconName = keyof typeof PATHS;
</script>

<script lang="ts">
  let { name, size = 16 }: { name: IconName; size?: number } = $props();
</script>

<svg
  width={size}
  height={size}
  viewBox="0 0 24 24"
  fill="none"
  stroke="currentColor"
  stroke-width="1.8"
  stroke-linecap="round"
  stroke-linejoin="round"
  aria-hidden="true"
>
  {#each PATHS[name] as d (d)}<path {d}></path>{/each}
</svg>
