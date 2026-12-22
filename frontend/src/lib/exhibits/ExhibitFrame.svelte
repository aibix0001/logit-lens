<script lang="ts">
  import type { Snippet } from 'svelte'
  import Chips from '../library/Chips.svelte'
  import { lib } from '../library/library.svelte'
  import { href } from '../router.svelte'

  // The head of an exhibit page: title, what it shows, and the cards it belongs to.
  let { id, children }: { id: string; children: Snippet } = $props()
  const exhibit = $derived(lib.index?.exhibits.find((x) => x.id === id))
  const shown = $derived(lib.index ? Object.keys(lib.index.concepts).filter((c) => lib.index!.concepts[c].exhibit === id) : [])
</script>

<main class="page">
  <section class="block">
    <p class="crumb small"><a href={href('x')}>Exhibits</a> / Live exhibit</p>
    <h1>{exhibit?.title ?? id}</h1>
    {#if exhibit}<p class="lead">{exhibit.blurb}</p>{/if}
    {#if shown.length}
      <div class="cards small"><span class="muted">In the library:</span> <Chips ids={shown} /></div>
    {/if}
  </section>
  {@render children()}
</main>

<style>
  .cards { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
</style>
