<script lang="ts">
  import { exact, labels, pct, show, tok } from './format'
  import Help from './Help.svelte'
  import { app } from './state.svelte'
  import Term from './Term.svelte'
  import type { Meta, Payload } from './types'

  let { p, meta }: { p: Payload; meta: Meta } = $props()

  const LENS_LABEL: Record<string, string> = { logit: 'Logit lens', tuned: 'Tuned lens' }
  const LENS_CONCEPT: Record<string, string> = { logit: 'logit_lens', tuned: 'tuned_lens' }
  const LENS_NOTE: Record<string, string> = {
    logit: 'Logit lens: the residual stream after each layer goes straight through the final norm and the unembedding.',
    tuned: 'Tuned lens: one learned affine map per layer first, then the final norm and the unembedding. The last layer has no map.',
  }

  const lens = $derived(p.lenses[app.lens])
  const n = $derived(p.token_ids.length)
  const layers = $derived(lens.top_ids.map((_, l) => l).reverse()) // top row = last layer
  const cols = $derived(`44px repeat(${n},minmax(64px,1fr))`)
  const answer = $derived(tok(p, p.answer_ids[app.cellPos]))

  const cellProbs = $derived(lens.top_probs[app.cellLayer][app.cellPos])
  const cellLabels = $derived(labels(lens.top_ids[app.cellLayer][app.cellPos].map((id) => tok(p, id))))
  const width = (prob: number) => `${Math.max(1, Math.round(prob * 100))}%`

  function cellStyle(prob: number, selected: boolean) {
    const a = Math.min(1, 0.05 + 0.95 * prob)
    return (
      `background:rgba(230,237,243,${a.toFixed(3)});color:${a >= 0.5 ? '#0e1116' : 'var(--text)'};` +
      `font-weight:${a >= 0.5 ? 600 : 400};box-shadow:${selected ? '0 0 0 2px var(--panel), 0 0 0 4px var(--up)' : 'none'}`
    )
  }
</script>

<div class="bar">
  <div class="toggle">
    {#each meta.lenses as name (name)}
      <button class={{ on: app.lens === name }} type="button" aria-pressed={app.lens === name} onclick={() => (app.lens = name)}>
        {LENS_LABEL[name] ?? name}
      </button>
    {/each}
  </div>
  <span class="small"><Term id={LENS_CONCEPT[app.lens]}>{LENS_LABEL[app.lens]}</Term></span>
  <p class="muted small note">{LENS_NOTE[app.lens]}</p>
</div>

<div class="main">
  <section class="panel grow">
    <div>
      <div class="heading">
        <h2>What the model would say next, read off at every layer</h2>
        <Help topic={LENS_CONCEPT[app.lens]} />
      </div>
      <p class="muted small">
        Each cell shows the top next-token prediction decoded from the
        <Term id="residual_stream">residual stream</Term> after that layer, at that position. Brightness = its probability.
        Top row is the last layer. Click a cell.
      </p>
    </div>
    <div class="scroll">
      <div class="rows" style={`min-width:${44 + n * 67}px`}>
        {#each layers as l (l)}
          <div class="row" style={`grid-template-columns:${cols}`}>
            <span class="label mono">L{l}</span>
            {#each lens.top_ids[l] as ids, pos (pos)}
              <button
                type="button"
                class="cell mono"
                style={cellStyle(lens.top_probs[l][pos][0], l === app.cellLayer && pos === app.cellPos)}
                aria-label={`Layer ${l}, position ${pos}, top prediction ${exact(tok(p, ids[0]))}, ${pct(lens.top_probs[l][pos][0])}`}
                title={`${exact(tok(p, ids[0]))} ${(lens.top_probs[l][pos][0] * 100).toFixed(1)}%`}
                onclick={() => {
                  app.cellLayer = l
                  app.cellPos = pos
                }}>{show(tok(p, ids[0]))}</button>
            {/each}
          </div>
        {/each}
        <div class="row inputs" style={`grid-template-columns:${cols}`}>
          <span class="label">input</span>
          {#each p.token_ids as id, pos (pos)}
            <span class={['input mono', { on: pos === app.cellPos }]} title={exact(tok(p, id))}>{show(tok(p, id))}</span>
          {/each}
        </div>
      </div>
    </div>
  </section>

  <section class="panel side">
    <div>
      <div class="heading">
        <h2>L{app.cellLayer} · position {app.cellPos}</h2>
        <Help topic={LENS_CONCEPT[app.lens]} />
      </div>
      <p class="muted small">
        Top predictions for the token after “{show(tok(p, p.token_ids[app.cellPos]))}” at this layer.
      </p>
    </div>
    <div class="list">
      {#each lens.top_ids[app.cellLayer][app.cellPos] as id, k (id)}
        <div class="item">
          <span class="name mono" title={exact(tok(p, id))}>{cellLabels[k]}</span>
          <span class="track"><span class="fill" style={`width:${width(cellProbs[k])}`}></span></span>
          <span class="mono small w">{(cellProbs[k] * 100).toFixed(1)}%</span>
        </div>
      {/each}
    </div>
    <div class="traj">
      <div>
        <h3>Final answer “{show(answer)}” across layers</h3>
        <p class="muted small">
          Probability, layer by layer, of the token the model finally predicts at this position.
        </p>
      </div>
      <div class="list tight">
        {#each layers as l (l)}
          <div class="item">
            <span class={['mono lay', { on: l === app.cellLayer }]}>L{l}</span>
            <span class="track tall"><span class="fill blue" style={`width:${width(lens.answer_prob[l][app.cellPos])}`}></span></span>
            <span class="mono small w muted">{(lens.answer_prob[l][app.cellPos] * 100).toFixed(1)}%</span>
          </div>
        {/each}
      </div>
    </div>
  </section>
</div>

<style>
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; padding: 16px 24px 0; }
  .note { flex: 1 1 320px; min-width: 0; }
  .toggle { display: flex; gap: 4px; padding: 4px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
  .toggle button { height: 36px; padding: 0 14px; border: none; border-radius: 6px; background: transparent; font-weight: 600; }
  .toggle button.on { background: var(--text); color: var(--bg); }
  .main { display: flex; flex-wrap: wrap; gap: 16px; padding: 16px 24px 24px; align-items: flex-start; }
  .grow { flex: 999 1 640px; }
  .side { flex: 1 1 320px; gap: 14px; }
  .rows { display: flex; flex-direction: column; gap: 3px; }
  .row { display: grid; gap: 3px; align-items: center; }
  .row.inputs { padding-top: 6px; border-top: 1px solid var(--line); }
  .label { color: var(--muted); font-size: 11px; }
  .cell { height: 40px; padding: 0 2px; border: none; border-radius: 4px; font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .input { text-align: center; font-size: 12px; font-weight: 600; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .input.on { color: var(--text); }
  .list { display: flex; flex-direction: column; gap: 8px; }
  .list.tight { gap: 4px; }
  .item { display: flex; align-items: center; gap: 10px; }
  .name { flex: 0 0 96px; font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .track { flex: 1; height: 8px; background: var(--bg); border-radius: 4px; overflow: hidden; }
  .track.tall { height: 10px; border-radius: 3px; }
  .fill { display: block; height: 100%; background: var(--text); border-radius: 4px; }
  .fill.blue { background: var(--up); border-radius: 3px; }
  .w { flex: 0 0 48px; text-align: right; }
  .lay { flex: 0 0 28px; font-size: 11px; color: var(--muted); }
  .lay.on { color: var(--text); font-weight: 600; }
  .traj { border-top: 1px solid var(--line); padding-top: 12px; display: flex; flex-direction: column; gap: 8px; }
</style>
