<script lang="ts">
  // A line chart with shared x values: one 2px line per series, a legend, the series named
  // at the line ends, and a crosshair whose readout lists every series. The values are also
  // in a table next to the chart (the caller's), so nothing depends on the hover.
  interface Series {
    name: string
    color: string
    values: number[]
  }
  let {
    x,
    series,
    xLabel,
    yLabel,
    label,
    format = (v: number) => v.toFixed(1),
    xFormat = (v: number) => String(v),
  }: {
    x: number[]
    series: Series[]
    xLabel: string
    yLabel: string
    /** what the chart shows, for screen readers */
    label: string
    format?: (v: number) => string
    xFormat?: (v: number) => string
  } = $props()

  let width = $state(640)
  const height = 260
  const pad = { l: 52, r: 132, t: 26, b: 40 }

  function niceMax(v: number): number {
    if (v <= 0) return 1
    const power = 10 ** Math.floor(Math.log10(v))
    // every candidate divides into four clean steps
    return [1, 2, 4, 6, 8, 10].map((m) => m * power).find((m) => m >= v)!
  }
  const yMax = $derived(niceMax(Math.max(0, ...series.flatMap((s) => s.values))))
  const xMin = $derived(x[0] ?? 0)
  const xMax = $derived(x[x.length - 1] ?? 1)
  const sx = (v: number) => pad.l + (xMax === xMin ? 0.5 : (v - xMin) / (xMax - xMin)) * (width - pad.l - pad.r)
  const sy = (v: number) => height - pad.b - (v / yMax) * (height - pad.t - pad.b)
  const yTicks = $derived([0, 0.25, 0.5, 0.75, 1].map((t) => t * yMax))
  const xTicks = $derived.by(() => {
    const wanted = Math.max(2, Math.min(6, Math.floor((width - pad.l - pad.r) / 80)))
    const step = Math.max(1, Math.ceil((x.length - 1) / wanted))
    const picked = x.filter((_, i) => i % step === 0)
    return picked
  })
  const path = (values: number[]) => values.map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(x[i]).toFixed(1)},${sy(v).toFixed(1)}`).join('')
  const tick = (v: number) => String(Number(v.toPrecision(6)))

  // the name of each series at the end of its line; names that would collide are moved apart
  const ends = $derived.by(() => {
    if (series.length < 2) return [] // one line needs no name
    const items = series
      .filter((s) => s.values.length)
      .map((s) => ({ name: s.name, y: sy(s.values[s.values.length - 1]) }))
      .sort((a, b) => a.y - b.y)
    for (let i = 1; i < items.length; i++) if (items[i].y - items[i - 1].y < 14) items[i].y = items[i - 1].y + 14
    return items
  })

  let at = $state<number | null>(null) // index of the x value under the crosshair
  function nearest(clientX: number, box: DOMRect) {
    const px = clientX - box.left
    let best = 0
    for (let i = 1; i < x.length; i++) if (Math.abs(sx(x[i]) - px) < Math.abs(sx(x[best]) - px)) best = i
    at = best
  }
  function key(event: KeyboardEvent) {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
    event.preventDefault()
    const from = at ?? x.length - 1
    at = Math.max(0, Math.min(x.length - 1, from + (event.key === 'ArrowLeft' ? -1 : 1)))
  }
  // a new set of values can be shorter than the one the crosshair was on
  $effect(() => {
    if (at !== null && at >= x.length) at = null
  })
  const flip = $derived(at !== null && sx(x[at]) > width - pad.r - 190)
</script>

<figure>
  {#if series.length > 1}
    <ul class="legend small" aria-hidden="true">
      {#each series as s (s.name)}
        <li><span class="stroke" style:background={s.color}></span>{s.name}</li>
      {/each}
    </ul>
  {/if}
  <div class="plot" bind:clientWidth={width}>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
    <svg
      {width}
      {height}
      role="img"
      aria-label="{label}. Use the left and right arrow keys to read the values."
      tabindex="0"
      onpointermove={(e) => nearest(e.clientX, e.currentTarget.getBoundingClientRect())}
      onpointerleave={() => (at = null)}
      onfocus={() => (at = at ?? x.length - 1)}
      onblur={() => (at = null)}
      onkeydown={key}
    >
      {#each yTicks as t (t)}
        <line x1={pad.l} x2={width - pad.r} y1={sy(t)} y2={sy(t)} class={t === 0 ? 'axis' : 'grid'} />
        <text x={pad.l - 8} y={sy(t)} class="ytick">{tick(t)}</text>
      {/each}
      {#each xTicks as t (t)}
        <text x={sx(t)} y={height - pad.b + 16} class="xtick">{xFormat(t)}</text>
      {/each}
      <text x={(pad.l + width - pad.r) / 2} y={height - 4} class="title">{xLabel}</text>
      <text x={0} y={pad.t - 12} class="ytick ylabel">{yLabel}</text>
      {#each ends as e (e.name)}
        <text x={width - pad.r + 10} y={e.y} class="end">{e.name}</text>
      {/each}
      {#if at !== null}
        <line x1={sx(x[at])} x2={sx(x[at])} y1={pad.t} y2={height - pad.b} class="cross" />
      {/if}
      {#each series as s (s.name)}
        <path d={path(s.values)} stroke={s.color} class="line" />
        {#if at !== null}
          <circle cx={sx(x[at])} cy={sy(s.values[at])} r="4" fill={s.color} class="dot" />
        {/if}
      {/each}
    </svg>
    {#if at !== null}
      <div class="tip small" style:left={flip ? undefined : `${sx(x[at]) + 12}px`} style:right={flip ? `${width - sx(x[at]) + 12}px` : undefined}>
        <div class="muted">{xLabel}: {xFormat(x[at])}</div>
        {#each series as s (s.name)}
          <div><span class="stroke" style:background={s.color}></span><strong>{format(s.values[at])}</strong> <span class="muted">{s.name}</span></div>
        {/each}
      </div>
    {/if}
  </div>
</figure>

<style>
  figure { margin: 0; display: flex; flex-direction: column; gap: 6px; min-width: 0; }
  .legend { margin: 0; padding: 0; list-style: none; display: flex; flex-wrap: wrap; gap: 4px 16px; color: var(--muted); }
  .stroke { display: inline-block; width: 14px; height: 2px; margin-right: 6px; vertical-align: middle; border-radius: 1px; }
  .plot { position: relative; min-width: 0; }
  svg { display: block; max-width: 100%; }
  .grid { stroke: var(--line); stroke-width: 1; }
  .axis { stroke: var(--muted); stroke-width: 1; }
  .cross { stroke: var(--muted); stroke-width: 1; }
  .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .dot { stroke: var(--bg); stroke-width: 2; }
  text { fill: var(--muted); font-size: 11px; }
  .ytick { text-anchor: end; dominant-baseline: middle; font-variant-numeric: tabular-nums; }
  .ylabel { text-anchor: start; }
  .xtick, .title { text-anchor: middle; }
  .end { dominant-baseline: middle; }
  .tip { position: absolute; top: 8px; padding: 8px 10px; border: 1px solid var(--line); border-radius: 8px; background: var(--raised); pointer-events: none; white-space: nowrap; }
  .tip strong { font-variant-numeric: tabular-nums; }
</style>
