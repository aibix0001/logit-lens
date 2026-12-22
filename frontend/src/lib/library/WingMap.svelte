<script lang="ts">
  import { conceptHref } from '../router.svelte'
  import type { LibraryIndex, Wing } from '../types'

  // The concepts of one wing as a map: a column per depth, an edge from every
  // prerequisite inside the wing to the concept that needs it.
  let { wing, index }: { wing: Wing; index: LibraryIndex } = $props()

  const W = 190
  const H = 34
  const GX = 56
  const GY = 10

  const layout = $derived.by(() => {
    const columns: string[][] = []
    for (const id of wing.concepts) (columns[index.concepts[id].depth] ??= []).push(id)
    const rows = Math.max(...columns.map((c) => c.length))
    const height = rows * (H + GY) - GY
    const at: Record<string, { x: number; y: number }> = {}
    const inside = (id: string) => index.concepts[id].needs.filter((n) => at[n])
    columns.forEach((column, depth) => {
      // a concept sits near the prerequisites it has in the columns before
      const mean = (id: string) => {
        const from = inside(id)
        return from.length ? from.reduce((sum, n) => sum + at[n].y, 0) / from.length : 0
      }
      const sorted = depth === 0 ? column : [...column].sort((a, b) => mean(a) - mean(b))
      const top = (height - (sorted.length * (H + GY) - GY)) / 2
      sorted.forEach((id, row) => (at[id] = { x: depth * (W + GX), y: top + row * (H + GY) }))
    })
    const edges = wing.concepts.flatMap((to) =>
      index.concepts[to].needs
        .filter((from) => at[from])
        .map((from) => {
          const a = at[from]
          const b = at[to]
          const x1 = a.x + W
          const y1 = a.y + H / 2
          const y2 = b.y + H / 2
          return { from, to, d: `M${x1} ${y1} C${x1 + GX / 2} ${y1} ${b.x - GX / 2} ${y2} ${b.x} ${y2}` }
        }),
    )
    return { at, edges, width: columns.length * (W + GX) - GX, height }
  })

  let hot = $state('')
</script>

<div class="scroll">
  <div class="map" style:width="{layout.width}px" style:height="{layout.height}px">
    <svg width={layout.width} height={layout.height} aria-hidden="true">
      {#each layout.edges as e (e.from + '>' + e.to)}
        <path d={e.d} class={{ hot: hot === e.from || hot === e.to }} />
      {/each}
    </svg>
    {#each wing.concepts as id (id)}
      <a
        class={['node', { stub: index.concepts[id].status === 'stub', hot: hot === id }]}
        href={conceptHref(id)}
        title={index.concepts[id].title}
        style:left="{layout.at[id].x}px"
        style:top="{layout.at[id].y}px"
        onmouseenter={() => (hot = id)}
        onmouseleave={() => (hot = '')}
        onfocus={() => (hot = id)}
        onblur={() => (hot = '')}
      >
        <span class="name">{index.concepts[id].title}</span>{#if index.concepts[id].exhibit}<span class="live" title="Has a live exhibit"></span>{/if}
      </a>
    {/each}
  </div>
</div>

<style>
  .map { position: relative; }
  svg { position: absolute; inset: 0; }
  path { fill: none; stroke: var(--line); stroke-width: 1.5; }
  path.hot { stroke: var(--up); stroke-width: 2; }
  .node {
    position: absolute;
    width: 190px;
    height: 34px;
    padding: 0 10px;
    display: flex;
    align-items: center;
    gap: 6px;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--panel);
    font-size: 12px;
    text-decoration: none;
  }
  .node.stub { border-style: dashed; color: var(--muted); }
  .node.hot, .node:hover { border-color: var(--up); color: var(--text); }
  .name { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .live { flex: none; width: 8px; height: 8px; border-radius: 50%; background: var(--up); }
</style>
