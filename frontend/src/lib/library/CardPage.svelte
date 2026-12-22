<script lang="ts">
  import { getCard } from '../api'
  import { exhibitHref, wingHref } from '../router.svelte'
  import type { Card } from '../types'
  import Chips from './Chips.svelte'
  import { lib } from './library.svelte'
  import Rich from './Rich.svelte'

  let { id }: { id: string } = $props()

  let card = $state<Card | null>(null)
  let error = $state('')

  $effect(() => {
    const wanted = id
    card = null
    error = ''
    getCard(wanted).then(
      (found) => {
        if (wanted === id) card = found
      },
      (e) => {
        if (wanted === id) error = e instanceof Error ? e.message : String(e)
      },
    )
  })

  const wing = $derived(card ? lib.index?.wings.find((w) => w.id === card!.wing) : undefined)
  const exhibit = $derived(card?.exhibit ? lib.index?.exhibits.find((x) => x.id === card!.exhibit) : undefined)
</script>

<main class="page narrow">
  {#if error}
    <p class="notice" role="alert">{error} <a href="#/">Back to the library</a></p>
  {:else if card}
    <article class="block">
      <p class="crumb small">
        <a href="#/">Library</a> / {#if wing}<a href={wingHref(wing.id)}>{wing.title}</a>{/if}
      </p>
      <h1>{card.title}</h1>
      {#if card.aka.length}<p class="muted small">Also called: {card.aka.join(', ')}</p>{/if}

      {#if card.status === 'stub'}
        <p class="notice">
          This card is not written yet. Its place in the library is fixed: its wing, and what to know first.
        </p>
        {#if card.summary}<p class="lead">{card.summary}</p>{/if}
      {:else}
        <p class="lead">{card.summary}</p>
      {/if}

      {#if exhibit}
        <p><a class="action" href={exhibitHref(exhibit.id)}>Open the live exhibit: {exhibit.title}</a></p>
      {:else if card.status === 'card'}
        <p class="muted small">No live exhibit: this card has no numbers from a run.</p>
      {/if}

      {#if card.body}
        <div class="text"><Rich text={card.body} /></div>
      {/if}
      {#if card.formula.length}
        <pre class="formula mono">{card.formula.join('\n')}</pre>
      {/if}
      {#if card.why}
        <h2>Why it matters</h2>
        <div class="text"><Rich text={card.why} /></div>
      {/if}
    </article>

    <section class="block">
      <h2>Know first</h2>
      {#if card.needs.length}
        <Chips ids={card.needs} wing={card.wing} />
      {:else}
        <p class="muted small">Nothing from this library.</p>
      {/if}
      {#if card.leads_to.length}
        <h2>Builds on this</h2>
        <Chips ids={card.leads_to} wing={card.wing} />
      {/if}
    </section>

    {#if card.papers.length}
      <section class="block">
        <h2>Papers</h2>
        <ul class="refs">
          {#each card.papers as r, i (i)}
            <li class="ref">
              <span class="ref-title">{r.paper}</span>
              <span class="muted small">{r.authors}, {r.year}</span>
              <span class="small">Section: <span class="mono">{r.section}</span></span>
              <span class="small">{r.covers}</span>
              <a class="small" href={r.url} target="_blank" rel="noopener noreferrer">Open this section</a>
            </li>
          {/each}
        </ul>
      </section>
    {/if}

    {#if card.code.length}
      <section class="block">
        <h2>Code</h2>
        <ul class="refs">
          {#each card.code as r, i (i)}
            <li class="ref">
              <span class="ref-title mono">{r.symbol}</span>
              <span class="muted small mono">{r.repo} · {r.path} · lines {r.lines[0]}–{r.lines[1]}</span>
              <span class="small">{r.shows}</span>
              <a class="small" href={r.url} target="_blank" rel="noopener noreferrer">Open these lines</a>
            </li>
          {/each}
        </ul>
      </section>
    {/if}

    {#if card.status === 'card'}
      <p class="muted small">
        The text is a paraphrase written for this library. Every paper link and section heading, and every code location,
        was checked against its source (python -m lens verify-library). That check does not cover the explanation
        itself: each reference says what its section shows, so that a statement can be traced.
      </p>
    {/if}
  {:else}
    <p class="muted">Loading the card…</p>
  {/if}
</main>

<style>
  .text { display: flex; flex-direction: column; gap: 10px; font-size: 15px; line-height: 1.6; }
  .formula { margin: 0; padding: 12px 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); font-size: 13px; overflow-x: auto; }
  .action { display: inline-block; padding: 10px 16px; border-radius: 6px; background: var(--text); color: var(--bg); font-weight: 600; text-decoration: none; }
</style>
