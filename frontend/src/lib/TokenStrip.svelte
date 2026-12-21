<script lang="ts">
  import { exact, headPush, pct, reveal, shade, show, signed, sourcePush, tok } from './format'
  import { app, selectDst } from './state.svelte'
  import Term from './Term.svelte'
  import type { Meta, Payload } from './types'

  let { p, meta }: { p: Payload; meta: Meta } = $props()

  const n = $derived(p.token_ids.length)
  const row = $derived(p.attention[app.layer][app.head][app.dst])
  const minArc = $derived(meta.thresholds.display.min_arc_attention)

  // One arc per earlier token that gets enough attention from the looking position.
  const arcs = $derived(
    row
      .map((w, j) => ({ w, j, d: app.dst - j }))
      .filter((a) => a.j < app.dst && a.w >= minArc)
      .map((a) => ({
        ...a,
        style:
          `left:${(((a.j + 0.5) / n) * 100).toFixed(3)}%;width:${((a.d / n) * 100).toFixed(3)}%;` +
          `height:${Math.round(14 + 46 * Math.sqrt(a.d / Math.max(1, n - 1)))}px;` +
          `border-width:${(1 + a.w * 4).toFixed(1)}px;opacity:${(0.4 + a.w * 0.6).toFixed(2)}`,
      })),
  )

  const tags = $derived(
    p.token_ids.map((_, j) => {
      if (j === app.dst) {
        const total = headPush(p, app.layer, app.head, app.dst)
        return { kind: 'total', up: total.up[0], down: total.down[0] }
      }
      if (j > app.dst || row[j] < minArc) return null
      const push = sourcePush(p, app.layer, app.head, app.dst, j)
      return { kind: 'source', up: push.up[0], down: push.down[0] }
    }),
  )

  // Keep the looking position in view when the strip is wider than the panel.
  let scroller = $state<HTMLElement>()
  $effect(() => {
    void [p, app.dst]
    const el = scroller?.querySelector<HTMLElement>('.token[aria-pressed="true"]')
    if (scroller && el) reveal(scroller, el)
  })

  function tokenStyle(j: number) {
    const later = j > app.dst
    const s = shade(later ? 0 : row[j] * 0.92)
    return (
      `background:${s.background};color:${s.dark ? '#0e1116' : later ? 'var(--muted)' : 'var(--text)'};` +
      `box-shadow:${j === app.dst ? '0 0 0 2px var(--text)' : 'none'};` +
      `outline:${j === app.src && j !== app.dst ? '2px dashed var(--text)' : 'none'};outline-offset:2px`
    )
  }
</script>

<section class="panel">
  <div class="heading">
    <h2>
      Where does L{app.layer} · H{app.head} look from “{show(tok(p, p.token_ids[app.dst]))}”?
    </h2>
    <span class="small"><Term id="attention_pattern">attention pattern</Term></span>
    <p class="muted small note">
      Click a token to move the position. Brightness and arc weight = attention. Dashed ring = the source shown in
      the OV panel. Tags under the arcs = what each source pushes up and down here.
    </p>
    <button
      type="button"
      class="switch"
      role="switch"
      aria-checked={app.showPush}
      onclick={() => (app.showPush = !app.showPush)}
    >
      <span>Push on arcs</span>
      <span class={['track', { on: app.showPush }]} aria-hidden="true"><span class="knob"></span></span>
      <span class="mono small word">{app.showPush ? 'on' : 'off'}</span>
    </button>
  </div>

  <div class="scroll" bind:this={scroller}>
    <div style={`min-width:${n * 78}px`}>
      <div class="arcs">
        {#each arcs as a (a.j)}
          <div class="arc" style={a.style} aria-hidden="true"></div>
        {/each}
      </div>
      {#if app.showPush}
        <div class="grid" style={`grid-template-columns:repeat(${n},minmax(0,1fr))`}>
          {#each tags as tag, j (j)}
            {#if tag}
              <div class={['tag mono', { total: tag.kind === 'total' }]}>
                {#if tag.kind === 'total'}<span class="muted">total</span>{/if}
                <span class="up" title={`pushed up: ${exact(tag.up.raw)}`}>↑{tag.up.text} {signed(tag.up.value)}</span>
                <span class="down" title={`pushed down: ${exact(tag.down.raw)}`}>↓{tag.down.text} {signed(tag.down.value)}</span>
              </div>
            {:else}
              <div></div>
            {/if}
          {/each}
        </div>
      {/if}
      <div class="grid" style={`grid-template-columns:repeat(${n},minmax(0,1fr))`}>
        {#each p.token_ids as id, j (j)}
          <button
            type="button"
            class={['token mono', { made: j >= p.n_prompt }]}
            style={tokenStyle(j)}
            aria-pressed={j === app.dst}
            title={j >= p.n_prompt ? `${exact(tok(p, id))} · generated` : exact(tok(p, id))}
            onclick={() => selectDst(j)}
          >
            <span class="pos">{j}</span>
            <span class="text">{show(tok(p, id))}</span>
            <span class="pos">{j > app.dst ? 'later' : j === app.dst ? `from · ${pct(row[j])}` : pct(row[j])}</span>
          </button>
        {/each}
      </div>
    </div>
  </div>
</section>

<style>
  .note { flex: 1 1 320px; min-width: 0; }
  .switch {
    min-height: 40px;
    padding: 0 12px;
    background: transparent;
    border: 1px solid var(--line);
    border-radius: 8px;
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13px;
  }
  .track {
    width: 36px;
    height: 20px;
    padding: 2px;
    border-radius: 999px;
    display: flex;
    background: var(--line);
    justify-content: flex-start;
  }
  .track.on { background: var(--text); justify-content: flex-end; }
  .knob { width: 16px; height: 16px; border-radius: 50%; background: var(--muted); }
  .track.on .knob { background: var(--bg); }
  .word { min-width: 24px; text-align: left; }
  .arcs { position: relative; height: 62px; }
  .arc {
    position: absolute;
    bottom: 0;
    border-style: solid;
    border-color: var(--text);
    border-bottom-style: none;
    border-radius: 50% 50% 0 0 / 100% 100% 0 0;
  }
  .grid { display: grid; gap: 4px; align-items: start; margin-bottom: 4px; }
  .tag {
    min-height: 36px;
    padding: 2px 0;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: var(--bg);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-size: 10px;
    line-height: 1.3;
    white-space: nowrap;
    overflow: hidden;
  }
  .tag.total { border-color: var(--text); }
  .token {
    min-height: 60px;
    padding: 4px 2px;
    border: 1px solid var(--line);
    border-radius: 6px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 1px;
    overflow: hidden;
  }
  .token.made { border-bottom: 3px solid var(--down); }
  .pos { font-size: 10px; white-space: nowrap; }
  .text { font-size: 13px; font-weight: 600; white-space: nowrap; max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
</style>
