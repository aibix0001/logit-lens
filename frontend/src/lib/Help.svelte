<script lang="ts">
  import { app, openHelp } from './state.svelte'

  let { topic }: { topic: string } = $props()
  const concept = $derived(app.concepts.find((c) => c.id === topic))
</script>

<button type="button" class="q" aria-label={`Where the papers explain: ${concept?.term ?? topic}`} onclick={() => openHelp(topic)}>?</button>

<style>
  .q {
    flex: 0 0 auto;
    width: 22px;
    height: 22px;
    padding: 0;
    border-radius: 50%;
    border: 1px solid var(--muted);
    background: transparent;
    font-size: 12px;
    font-weight: 600;
    line-height: 1;
    vertical-align: middle;
  }
  .q:hover { background: var(--raised); }
</style>
