<script lang="ts">
  import { conceptHref, go } from '../router.svelte'
  import { lib } from './library.svelte'

  let q = $state('')
  let open = $state(false)
  let box: HTMLDivElement

  // title first, then other names, then the summary
  const results = $derived.by(() => {
    const s = q.trim().toLowerCase()
    if (s.length < 2 || !lib.index) return []
    const found: { id: string; title: string; wing: string; rank: number }[] = []
    for (const [id, c] of Object.entries(lib.index.concepts)) {
      const title = c.title.toLowerCase()
      const rank = title.startsWith(s)
        ? 0
        : title.includes(s)
          ? 1
          : c.aka.some((a) => a.toLowerCase().includes(s))
            ? 2
            : c.summary.toLowerCase().includes(s)
              ? 3
              : -1
      if (rank >= 0) found.push({ id, title: c.title, wing: lib.index.wings.find((w) => w.id === c.wing)?.title ?? '', rank })
    }
    return found.sort((a, b) => a.rank - b.rank || a.title.localeCompare(b.title)).slice(0, 8)
  })

  function close() {
    open = false
    q = ''
  }

  function submit(event: SubmitEvent) {
    event.preventDefault()
    if (results.length) {
      go(conceptHref(results[0].id))
      close()
    }
  }
</script>

<div
  class="search"
  bind:this={box}
  onfocusout={(e) => {
    if (!box.contains(e.relatedTarget as Node | null)) open = false
  }}
>
  <form role="search" onsubmit={submit}>
    <input
      type="search"
      aria-label="Search the library"
      placeholder="Search concepts"
      autocomplete="off"
      bind:value={q}
      onfocus={() => (open = true)}
      oninput={() => (open = true)}
      onkeydown={(e) => {
        if (e.key === 'Escape') close()
      }}
    />
  </form>
  {#if open && q.trim().length >= 2}
    <ul class="results">
      {#each results as r (r.id)}
        <li><a href={conceptHref(r.id)} onclick={close}>{r.title}<span class="muted small">&nbsp;· {r.wing}</span></a></li>
      {:else}
        <li class="none muted small">No concept matches “{q.trim()}”.</li>
      {/each}
    </ul>
  {/if}
</div>

<style>
  .search { position: relative; flex: 0 1 280px; min-width: 140px; }
  input { width: 100%; height: 36px; padding: 0 12px; background: var(--panel); border: 1px solid var(--line); border-radius: 6px; font-size: 13px; }
  .results { position: absolute; z-index: 20; top: 40px; left: 0; right: 0; margin: 0; padding: 4px; list-style: none; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; box-shadow: 0 12px 30px rgba(0, 0, 0, 0.5); }
  .results a { display: block; padding: 8px 10px; border-radius: 6px; text-decoration: none; }
  .results a:hover, .results a:focus-visible { background: var(--raised); }
  .none { padding: 8px 10px; }
</style>
