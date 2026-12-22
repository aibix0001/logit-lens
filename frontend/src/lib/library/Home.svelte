<script lang="ts">
  import { wingHref } from '../router.svelte'
  import ExhibitList from './ExhibitList.svelte'
  import { countLine, counts, lib, plural } from './library.svelte'

  const index = $derived(lib.index)
  const total = $derived(index ? counts(index, Object.keys(index.concepts)) : null)
  const wings = $derived(index ? index.wings.map((wing) => ({ wing, n: counts(index, wing.concepts) })) : [])
</script>

<main class="page">
  <section class="block">
    <h1>A library of how large language models work</h1>
    <p class="lead">
      Every concept has a card: what it is, what to know first, and the paper section and the code where it is shown.
      Where a real run is possible, a live exhibit shows the concept on a model.
    </p>
    {#if index && total}
      <p class="muted small">
        {plural(total.all, 'concept')} in {plural(index.wings.length, 'wing')} · {plural(total.written, 'card')} written ·
        {plural(index.exhibits.length, 'live exhibit')}
      </p>
    {/if}
  </section>

  {#if index}
    <section class="block">
      <h2>Wings</h2>
      <ul class="tiles">
        {#each wings as { wing, n } (wing.id)}
          <li class="tile">
            <a class="tile-title" href={wingHref(wing.id)}>{wing.title}</a>
            <p class="small">{wing.blurb}</p>
            <p class="muted small">{countLine(n)}</p>
          </li>
        {/each}
      </ul>
    </section>

    <section class="block">
      <h2>Live exhibits</h2>
      <ExhibitList />
    </section>
  {/if}
</main>
