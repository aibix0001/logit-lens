<script lang="ts">
  import { exact, pct1, reveal, show, tok } from './format'
  import { beat, beatLabel, builtLayers, filterNames, inForce, lastColumn, prediction } from './gen'
  import Help from './Help.svelte'
  import { app, sampling } from './state.svelte'
  import type { Meta, Payload } from './types'

  // The same sub-steps as the Generation page, drawn as towers of layer blocks for people who
  // do not know the model. Every block shows the lens readout that the grid pages show.
  let { p, meta }: { p: Payload; meta: Meta } = $props()

  // scene geometry, px: block front W x BH, depth DEP drawn at 45 degrees
  const X0 = 40
  const PITCH = 58
  const W = 42
  const DEP = 12
  const BH = 22
  const TOP = 200 // room above the towers for the boxes and the arrows
  const LENS_LABEL: Record<string, string> = { logit: 'logit lens', tuned: 'tuned lens' }

  const L = $derived(p.attention.length)
  const T = $derived(p.token_ids.length)
  const last = $derived(T - 1)
  const prefill = $derived(T === p.n_prompt)
  const b = $derived(beat(app.sub, L))
  const built = $derived(builtLayers(app.sub, L))
  const col = $derived(lastColumn(p, app.lens))
  const block = $derived(p.lenses[app.lens])
  const pick = $derived(app.picks.at(app.step))
  const picked = $derived(pick && (b.phase === 'pick' || b.phase === 'append') ? pick : undefined)
  const name = (id: number) => show(tok(p, id))

  const floor = $derived(TOP + L * BH)
  const xOf = (i: number) => X0 + i * PITCH
  const xNew = $derived(xOf(last))
  const width = $derived(Math.max(900, xNew + PITCH + 260))
  const height = $derived(floor + 84)
  const busy = $derived(b.phase === 'attn' || b.phase === 'mlp')
  const done = $derived(b.phase === 'append') // the column is finished: it counts as memory

  // One tower per token. In the prompt pass all towers rise together; later only the last one.
  const towers = $derived(
    p.token_ids.map((id, i) => {
      const fresh = i === last || prefill
      const layers = fresh ? built : L
      return { i, id, x: xOf(i), layers, h: layers * BH, fresh: fresh && !done, made: i >= p.n_prompt }
    }),
  )
  // Block texts, keyed by tower and layer so that a new block fades in once.
  const labels = $derived(
    towers.flatMap((t) =>
      Array.from({ length: t.layers }, (_, l) => ({
        key: `${t.i}:${l}`,
        x: t.x,
        y: floor - (l + 1) * BH,
        id: block.up_ids[l][t.i][0],
        fresh: t.fresh,
      })),
    ),
  )

  const actY = $derived(floor - (Math.max(b.layer, 0) + 1) * BH)
  const sources = $derived(
    b.phase !== 'attn'
      ? []
      : col[b.layer].attention
          .map((w, i) => ({ w, i }))
          .filter((s) => s.i < last)
          .sort((x, y) => y.w - x.w)
          .slice(0, 3),
  )
  const r1 = (v: number) => Math.round(v * 10) / 10
  /** Arrow head at (ex, ey), pointing along the line from (cx, cy). */
  function head(cx: number, cy: number, ex: number, ey: number, size: number) {
    const n = Math.hypot(ex - cx, ey - cy) || 1
    const ux = (ex - cx) / n
    const uy = (ey - cy) / n
    const bx = ex - ux * size
    const by = ey - uy * size
    return `M${r1(ex)} ${r1(ey)} L${r1(bx - (uy * size) / 2)} ${r1(by + (ux * size) / 2)} L${r1(bx + (uy * size) / 2)} ${r1(by - (ux * size) / 2)} Z`
  }
  const arrows = $derived(
    sources.map((s) => {
      const y = actY + BH / 2
      const sx = xOf(s.i) + W / 2
      const ex = xNew - 5
      const cx = (sx + ex) / 2
      const cy = Math.max(14, y - 30 - 0.22 * (ex - sx))
      return {
        i: s.i,
        d: `M${sx} ${y} Q${r1(cx)} ${r1(cy)} ${ex} ${y}`,
        head: head(cx, cy, ex, y, 10),
        width: r1(1.5 + 6 * s.w),
        lx: Math.round(cx - 40),
        ly: Math.round((y + cy) / 2 - 12),
        label: `“${name(p.token_ids[s.i])}” ${pct1(s.w)}`,
      }
    }),
  )

  // the picked token: it appears above the tower and moves to the next input place
  const flyX = $derived(b.phase === 'append' ? xNew + PITCH : xNew)
  const flyY = $derived(b.phase === 'append' ? floor + 12 : TOP - DEP - 40)
  const loop = $derived.by(() => {
    const s = [xNew + W + DEP + 4, TOP - DEP - 28]
    const e = [xNew + PITCH + 27, floor + 8]
    const c = [xNew + PITCH + 130, (TOP + floor) / 2]
    return { d: `M${s[0]} ${s[1]} Q${c[0]} ${c[1]} ${e[0]} ${e[1]}`, head: head(c[0], c[1], e[0], e[1], 12), lx: xNew + PITCH + 62, ly: (TOP + floor) / 2 - 12 }
  })

  // shown while the column is being built; after that the box with the probabilities takes over
  const guessLayer = $derived(b.phase === 'attn' ? b.layer - 1 : b.phase === 'mlp' ? b.layer : -1)
  const force = $derived(inForce(p, pick, sampling()))
  const filters = $derived(filterNames(force))
  const filtered = $derived(force.kept < meta.model.d_vocab) // the settings cut at least one token
  const pred = $derived(prediction(p, app.lens, force.temperature, filtered ? force : undefined))
  const greedy = $derived(force.temperature === 0)
  const bars = $derived(pred.tokens.slice(0, 5))
  const listed = $derived(picked !== undefined && bars.some((t) => t.id === picked.token_id))
  const showBars = $derived(b.phase === 'decode' || b.phase === 'pick')
  const barsX = $derived(Math.max(270, xNew - 300))

  const count = (n: number) => n.toLocaleString('en-US')
  const perToken = $derived(L * 2 * meta.model.n_heads * meta.model.d_head)
  const memory = $derived(done ? T : prefill ? 0 : last) // columns that count as kept
  const quote = (id: number) => `“${name(id)}”`
  const sourceList = $derived(sources.map((s) => `${quote(p.token_ids[s.i])} (${pct1(s.w)})`).join(', '))

  let scroller = $state<HTMLElement>()
  $effect(() => {
    void [p, b.phase]
    const el = scroller?.querySelector<HTMLElement>(b.phase === 'append' ? '.fly' : '.tile.tail')
    if (scroller && el) reveal(scroller, el)
  })
</script>

<section class="panel scene-panel">
  <div class="heading">
    <h2>How the model gets to the next token</h2>
    <Help topic="autoregressive_generation" />
  </div>
  <div class="scroll" bind:this={scroller}>
    <div class="scene" style={`width:${width}px;height:${height}px`}>
      <div class="ground" style={`top:${floor}px;width:${width - 40}px`}></div>

      {#each towers as t (t.i)}
        <div class={['front', { fresh: t.fresh }]} style={`left:${t.x}px;top:${floor - t.h}px;height:${t.h}px`}></div>
        <div class={['lid', { fresh: t.fresh }]} style={`left:${t.x}px;top:${floor - t.h - DEP}px`}></div>
        <div class={['flank', { fresh: t.fresh }]} style={`left:${t.x + W}px;top:${floor - t.h}px;height:${t.h}px`}></div>
        <div
          class={['tile mono', { made: t.made, tail: t.i === last, active: b.phase === 'input' && t.fresh }]}
          style={`left:${t.x}px;top:${floor + 12}px`}
          title={exact(tok(p, t.id))}
        >
          {name(t.id)}
        </div>
      {/each}

      {#each labels as c (c.key)}
        <div class={['word mono', { fresh: c.fresh }]} style={`left:${c.x}px;top:${c.y}px`} title={exact(tok(p, c.id))}>{name(c.id)}</div>
      {/each}

      {#if !prefill && !done}
        <div class="ghost" style={`left:${xNew}px;top:${TOP}px;height:${L * BH}px`}></div>
      {/if}
      <div class={['act', { on: busy, reading: b.phase === 'attn' }]} style={`left:${xNew}px;top:${actY}px`}></div>
      {#if busy}
        <div class="tag small" style={`left:${xNew + W + DEP + 10}px;top:${actY}px`}>
          Layer {b.layer + 1} of {L}: {b.phase === 'attn' ? 'look back' : 'process'}
        </div>
      {/if}

      <svg aria-hidden="true" {width} {height}>
        {#each arrows as a (a.i)}
          <path d={a.d} fill="none" stroke="var(--up)" stroke-width={a.width} stroke-linecap="round" />
          <path d={a.head} fill="var(--up)" />
        {/each}
        {#if b.phase === 'append'}
          <path d={loop.d} fill="none" stroke="var(--down)" stroke-width="3" stroke-linecap="round" stroke-dasharray="2 8" />
          <path d={loop.head} fill="var(--down)" />
        {/if}
      </svg>
      {#each arrows as a (a.i)}
        <div class="note small" style={`left:${a.lx}px;top:${a.ly}px`}>{a.label}</div>
      {/each}
      {#if b.phase === 'append'}
        <div class="note small orange" style={`left:${loop.lx}px;top:${loop.ly}px`}>next input</div>
      {/if}

      <div class={['fly mono', { on: !!picked }]} style={`left:${flyX}px;top:${flyY}px`}>
        {picked ? name(picked.token_id) : ''}
      </div>

      {#if guessLayer >= 0}
        <div class="box guess">
          <div class="muted small">Best guess after layer {guessLayer + 1} of {L}</div>
          <div class="big">{quote(col[guessLayer].resid.id)} {pct1(col[guessLayer].resid.value)}</div>
        </div>
      {/if}

      {#if showBars}
        <div class="box bars" style={`left:${barsX}px`}>
          <div class="muted small">What comes next? The five most likely tokens</div>
          {#each bars as t (t.id)}
            <div class={['item small', { chosen: picked?.token_id === t.id, cut: t.cut }]}>
              <span class="mono name" title={exact(tok(p, t.id))}>{name(t.id)}</span>
              <span class="track"><span class="fill" style={`width:${(t.value * 100).toFixed(1)}%`}></span></span>
              <span class="mono w" title={filtered ? `${pct1(t.raw)} before the cut` : undefined}>{t.cut ? 'cut' : pct1(t.value)}</span>
            </div>
          {/each}
          {#if picked && !listed}
            <div class="item small chosen">
              <span class="mono name">{name(picked.token_id)}</span>
              <span class="track"><span class="fill" style={`width:${(picked.probability * 100).toFixed(1)}%`}></span></span>
              <span class="mono w">{pct1(picked.probability)}</span>
            </div>
          {/if}
        </div>
      {/if}

      {#if memory > 0}
        <div class="memory small muted" style={`left:${X0}px;top:${floor + 48}px;width:${memory * PITCH - 8}px`}>
          In memory (KV cache): {memory} columns · {((memory * perToken * 4) / 1048576).toFixed(2)} MiB
        </div>
      {/if}
    </div>
  </div>

  <div class="caption">
    {#if b.phase === 'input'}
      {#if prefill}
        <h3>The prompt goes in</h3>
        <p>
          All {T} tokens of the prompt enter together. A token is a word or a piece of a word. The model turns each
          one into a list of {meta.model.d_model} numbers. Every token gets its own column.
        </p>
      {:else}
        <h3>The new token goes in</h3>
        <p>
          {quote(p.token_ids[last])} was picked in the last round. Now it enters as a new column. The {last} columns
          before it are finished and stay in memory.
        </p>
      {/if}
    {:else if b.phase === 'attn'}
      <h3>Layer {b.layer + 1} of {L}: look back</h3>
      <p>
        {#if prefill}
          Each column collects information from the columns before it. All columns do this at the same time. The
          arrows show the last column.
        {:else}
          The new column collects information from the finished columns. It does not compute them again; it reads
          what is in memory.
        {/if}
        {#if sources.length}It takes most from {sourceList}.{/if}
      </p>
    {:else if b.phase === 'mlp'}
      <h3>Layer {b.layer + 1} of {L}: process</h3>
      <p>
        The layer works on what the column has collected and adds its result. If the model had to answer now, its
        best guess would be {quote(col[b.layer].resid.id)} ({pct1(col[b.layer].resid.value)}).
      </p>
    {:else if b.phase === 'decode'}
      <h3>A probability for every token</h3>
      <p>
        After the last layer the model gives each of the {count(meta.model.d_vocab)} tokens it knows a probability.
        The box shows the five most likely.
        {#if filtered}
          The sampling settings then cut the unlikely ones: only the {force.kept === 1 ? 'most likely token stays' : `${count(force.kept)} most likely tokens stay`}.
        {/if}
        {#if !pick}Press “Generate next token” to take one.{/if}
      </p>
    {:else if b.phase === 'pick' && picked}
      <h3>Pick one</h3>
      <p>
        {#if picked.temperature === 0}
          The app takes the most likely token: {quote(picked.token_id)}. With a temperature above 0 it would sometimes
          take a less likely one.
        {:else}
          The app draws one token at random{#if filtered}{' '}from the {count(force.kept)} that are left{/if}; likely
          tokens are drawn more often. At temperature
          {picked.temperature.toFixed(2)} it drew {quote(picked.token_id)} ({pct1(picked.probability)}).
        {/if}
      </p>
    {:else if picked}
      <h3>Around again</h3>
      <p>
        {quote(picked.token_id)} goes back in at the bottom as the next input.
        {#if prefill}
          All {T} columns are now in memory. From here on the model builds one column for each new token.
        {:else}
          The finished column joins the memory, so it is not computed again. This loop runs once for every token the
          model writes.
        {/if}
      </p>
    {/if}
    <p class="muted small">
      Generation page: sub-step {app.sub + 1} · {beatLabel(b)}. Each block shows the model’s best guess at that layer,
      the same readout as the cells of the Logit lens page ({LENS_LABEL[app.lens]}).
      {#if b.phase === 'attn'}Shares are the mean over the {meta.model.n_heads} attention heads of the layer.{/if}
      {#if showBars}
        Probabilities at temperature {pred.temperature}{#if greedy}, the model’s own{/if}{#if filters.length > 0}, after
          {filters.join(', ')} ({filtered ? `${count(force.kept)} of ${count(meta.model.d_vocab)} tokens kept` : 'nothing cut'}){/if}.
      {/if}
      {#if b.phase === 'append'}One column in memory: {count(perToken)} numbers ({(perToken * 4) / 1024} KiB).{/if}
      Memory sizes are what a KV cache would hold; this app keeps none and runs the whole sequence again.
    </p>
  </div>
</section>

<style>
  .scene-panel { margin: 16px 24px 24px; }
  .scene { position: relative; }
  .ground { position: absolute; left: 20px; height: 2px; background: var(--line); }
  svg { position: absolute; left: 0; top: 0; pointer-events: none; }
  /* a tower: front face, lid and flank of one box, with a seam at every layer */
  .front, .flank { position: absolute; background-color: #34465f; background-image: repeating-linear-gradient(to top, transparent 0, transparent 21px, var(--bg) 21px, var(--bg) 22px); transition: top 0.45s ease, height 0.45s ease, background-color 0.3s; }
  .front { width: 42px; }
  .flank { width: 12px; background-color: #27364b; transform: skewY(-45deg); transform-origin: 0 0; }
  .lid { position: absolute; width: 42px; height: 12px; background-color: #4a5f7e; transform: skewX(-45deg); transform-origin: 0 100%; transition: top 0.45s ease, background-color 0.3s; }
  .front.fresh { background-color: var(--up); }
  .flank.fresh { background-color: #4f86e0; }
  .lid.fresh { background-color: #a4c7ff; }
  .word { position: absolute; width: 42px; height: 22px; padding: 0 2px; color: #d5dce6; font-size: 11px; line-height: 21px; text-align: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; animation: word-in 0.4s ease 0.25s backwards; }
  .word.fresh { color: var(--bg); }
  @keyframes word-in { from { opacity: 0; } }
  .ghost { position: absolute; width: 42px; border: 1px dashed #5b6675; }
  .act { position: absolute; width: 42px; height: 22px; border: 2px solid #fff; opacity: 0; transition: top 0.45s ease, opacity 0.3s; }
  .act.on { opacity: 1; }
  .act.reading { background: rgba(116, 169, 255, 0.25); }
  .tag { position: absolute; height: 22px; line-height: 20px; padding: 0 8px; border: 1px solid var(--line); border-radius: 4px; background: var(--raised); white-space: nowrap; }
  .tile, .fly { position: absolute; width: 54px; height: 26px; padding: 0 2px; border: 1px solid var(--line); border-radius: 4px; background: var(--raised); font-size: 11px; line-height: 24px; text-align: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .tile.made { border-color: var(--down); }
  .tile.tail { font-weight: 600; }
  .tile.active { border-color: var(--up); background: rgba(116, 169, 255, 0.18); }
  .fly { border: 2px solid var(--down); background: #3a2a17; font-weight: 600; line-height: 22px; opacity: 0; transition: left 0.6s ease-in-out, top 0.6s ease-in-out, opacity 0.25s; }
  .fly.on { opacity: 1; }
  .note { position: absolute; padding: 1px 6px; border: 1px solid var(--up); border-radius: 4px; background: var(--bg); white-space: nowrap; }
  .note.orange { border-color: var(--down); }
  .box { position: absolute; top: 8px; padding: 8px 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); }
  .guess { left: 10px; width: 250px; }
  .big { font-size: 16px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bars { width: 270px; display: flex; flex-direction: column; gap: 5px; }
  .item { display: flex; align-items: center; gap: 8px; }
  .name { flex: 0 0 70px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .track { flex: 1; height: 10px; background: var(--raised); border-radius: 4px; overflow: hidden; }
  .fill { display: block; height: 100%; background: var(--up); }
  .chosen .name { font-weight: 600; color: var(--down); }
  .chosen .fill { background: var(--down); }
  .cut .name { color: var(--muted); text-decoration: line-through; }
  .cut .w { color: var(--muted); }
  .w { flex: 0 0 46px; text-align: right; }
  .memory { position: absolute; border-top: 2px solid #7f8ea3; padding-top: 4px; white-space: nowrap; }
  .caption { display: flex; flex-direction: column; gap: 6px; min-height: 130px; }
  .caption h3 { font-size: 20px; }
  .caption p:not(.small) { font-size: 16px; max-width: 900px; }
  @media (prefers-reduced-motion: reduce) {
    .front, .flank, .lid, .act, .fly { transition: none; }
    .word { animation: none; }
  }
</style>
