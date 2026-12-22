<script lang="ts">
  import { conceptHref } from '../router.svelte'
  import Chips from './Chips.svelte'
  import { countLine, counts, lib } from './library.svelte'
  import WingMap from './WingMap.svelte'

  let { id }: { id: string } = $props()
  const index = $derived(lib.index)
  const wing = $derived(index?.wings.find((w) => w.id === id))
  const n = $derived(index && wing ? counts(index, wing.concepts) : null)
  const rows = $derived(
    index && wing
      ? wing.concepts.map((cid) => {
          const c = index.concepts[cid]
          return { id: cid, c, outside: c.needs.filter((need) => index.concepts[need]?.wing !== id) }
        })
      : [],
  )
</script>

<main class="page">
  {#if index && wing && n}
    <section class="block">
      <p class="crumb small"><a href="#/">Library</a> / Wing</p>
      <h1>{wing.title}</h1>
      <p class="lead">{wing.blurb}</p>
      <p class="muted small">{countLine(n)}</p>
    </section>

    {#if rows.length}
      <section class="block">
        <h2>Map</h2>
        <p class="muted small">
          A line runs from a concept to the concepts that need it. Left to right is the order to read in. A dashed box is
          a card that is not written yet; a blue dot marks a live exhibit.
        </p>
        <WingMap {wing} {index} />
      </section>

      <section class="block">
        <h2>Reading order</h2>
        <ol class="rows">
          {#each rows as row (row.id)}
            <li class="row">
              <a class="row-title" href={conceptHref(row.id)}>{row.c.title}</a>
              {#if row.c.status === 'stub'}<span class="badge">not written yet</span>{/if}
              {#if row.c.exhibit}<span class="badge live">live exhibit</span>{/if}
              {#if row.c.summary}<p class="small">{row.c.summary}</p>{/if}
              {#if row.outside.length}
                <div class="from small muted">From other wings: <Chips ids={row.outside} wing={id} /></div>
              {/if}
            </li>
          {/each}
        </ol>
      </section>
    {:else}
      <p class="muted">This wing has no concepts yet.</p>
    {/if}
  {:else if index}
    <p>The library has no wing with this address. <a href="#/">Back to the library</a></p>
  {/if}
</main>

<style>
  .rows { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 8px; counter-reset: row; }
  .row { counter-increment: row; padding: 10px 12px 10px 44px; position: relative; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); }
  .row::before { content: counter(row); position: absolute; left: 12px; top: 10px; color: var(--muted); font-size: 12px; font-family: var(--mono); }
  .row-title { font-weight: 600; margin-right: 8px; }
  .row p { margin-top: 4px; }
  .from { margin-top: 6px; display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
</style>
