<script lang="ts">
  import { app, inputChanged } from './state.svelte'
  import type { Meta } from './types'

  // The one temperature of the app: softmax in the lens view, and the pick of the next token.
  let { meta, disabled = false, title }: { meta: Meta; disabled?: boolean; title?: string } = $props()
  const display = $derived(meta.thresholds.display)
</script>

<label class={['temp small', { off: disabled }]} {title}>
  <span>Temperature</span>
  <input
    type="range"
    min="0"
    max={display.temperature_max}
    step={display.temperature_step}
    value={app.temperature}
    {disabled}
    aria-valuetext={app.temperature === 0 ? '0, greedy' : app.temperature.toFixed(2)}
    oninput={(e) => {
      app.temperature = Number(e.currentTarget.value)
      inputChanged('sampling')
    }}
  />
  <span class="mono value">{app.temperature.toFixed(2)}</span>
</label>

<style>
  .temp { display: flex; align-items: center; gap: 8px; min-width: 0; max-width: 100%; color: var(--muted); }
  .temp input { flex: 0 1 320px; width: 320px; min-width: 60px; accent-color: var(--up); }
  .value { min-width: 36px; color: var(--text); font-weight: 600; }
  .temp.off { opacity: 0.4; }
</style>
