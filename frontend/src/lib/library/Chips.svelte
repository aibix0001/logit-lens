<script lang="ts">
  import { conceptHref } from '../router.svelte'
  import { lib } from './library.svelte'

  // Links to concepts. A concept of another wing names its wing.
  let { ids, wing = '' }: { ids: string[]; wing?: string } = $props()
  const index = $derived(lib.index)
  const items = $derived(
    index
      ? ids
          .filter((id) => index.concepts[id])
          .map((id) => {
            const c = index.concepts[id]
            return { id, c, other: c.wing !== wing ? index.wings.find((w) => w.id === c.wing)?.title : undefined }
          })
      : [],
  )
</script>

{#if items.length}
  <ul class="chips">
    {#each items as { id, c, other } (id)}
      <li>
        <a class={['chip', { stub: c.status === 'stub' }]} href={conceptHref(id)}>
          {c.title}{#if other}<span class="muted">&nbsp;· {other}</span>{/if}
        </a>
      </li>
    {/each}
  </ul>
{/if}
