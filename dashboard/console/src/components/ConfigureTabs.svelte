<script lang="ts">
  import { href } from '../lib/state/route.ts';
  import ViewTabs from './ViewTabs.svelte';

  let { on, modelId }: { on: 'configure' | 'presets'; modelId: string | null } = $props();
</script>

<ViewTabs
  label="Configure views"
  views={[
    { name: 'Settings', href: href('configure', modelId), on: on === 'configure' },
    { name: 'Presets', href: href('presets', modelId), on: on === 'presets' },
  ]}
/>
