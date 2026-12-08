<script lang="ts">
  import { href } from '../lib/state/route.ts';

  let { on, modelId }: { on: 'configure' | 'presets'; modelId: string | null } = $props();
</script>

<nav aria-label="Configure views">
  <a
    class={['btn', on === 'configure' ? 'on' : 'quiet']}
    href={href('configure', modelId)}
    aria-current={on === 'configure' ? 'page' : undefined}
  >
    Settings
  </a>
  <a
    class={['btn', on === 'presets' ? 'on' : 'quiet']}
    href={href('presets', modelId)}
    aria-current={on === 'presets' ? 'page' : undefined}
  >
    Presets
  </a>
</nav>

<style>
  nav {
    display: flex;
    gap: 4px;
    padding: 4px;
    background: var(--fill-hover);
    border-radius: 10px;
  }
  .on {
    border-color: transparent;
    animation: fade var(--base) var(--ease);
  }
</style>
