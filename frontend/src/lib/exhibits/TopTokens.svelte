<script lang="ts">
  import { exact, pct1, show } from '../format'
  import type { TopToken } from '../types'

  // The most probable next tokens, each with its probability.
  let { tokens, limit = 3 }: { tokens: TopToken[]; limit?: number } = $props()
</script>

<span class="top">
  {#each tokens.slice(0, limit) as t (t.token_id)}
    <span class="one"><span class="mono tokbox" title={exact(t.text)}>{show(t.text)}</span> <span class="muted">{pct1(t.probability)}</span></span>
  {/each}
</span>

<style>
  .top { display: inline-flex; flex-wrap: wrap; gap: 4px 14px; }
  .one { white-space: nowrap; }
  .tokbox { padding: 2px 6px; border: 1px solid var(--line); border-radius: 5px; background: var(--panel); font-size: 12px; }
</style>
