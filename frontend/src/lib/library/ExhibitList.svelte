<script lang="ts">
  import { exhibitHref } from '../router.svelte'
  import { lib } from './library.svelte'
  import Chips from './Chips.svelte'

  const index = $derived(lib.index)
  // the concepts that an exhibit shows
  const shown = $derived.by(() => {
    const by: Record<string, string[]> = {}
    if (index) for (const [id, c] of Object.entries(index.concepts)) if (c.exhibit) (by[c.exhibit] ??= []).push(id)
    return by
  })
</script>

{#if index}
  <ul class="tiles">
    {#each index.exhibits as x (x.id)}
      <li class="tile">
        <a class="tile-title" href={exhibitHref(x.id)}>{x.title}</a>
        <p class="small">{x.blurb}</p>
        {#if shown[x.id]}
          <Chips ids={shown[x.id]} />
        {/if}
      </li>
    {/each}
  </ul>
{/if}
