<script lang="ts">
  import { exact, labels, show, signed, tok } from './format'
  import Help from './Help.svelte'
  import { app } from './state.svelte'
  import Term from './Term.svelte'
  import type { Decode, Meta, Payload } from './types'

  let { p, meta }: { p: Payload; meta: Meta } = $props()

  const LENS_LABEL: Record<string, string> = { logit: 'Logit lens', tuned: 'Tuned lens' }
  const LENS_CONCEPT: Record<string, string> = { logit: 'logit_lens', tuned: 'tuned_lens' }
  const LENS_NOTE: Record<string, string> = {
    logit: 'Logit lens: the residual stream after each layer goes straight through the final norm and the unembedding.',
    tuned: 'Tuned lens: one learned affine map per layer first, then the final norm and the unembedding. The last layer has no map.',
  }
  const DECODE: { id: Decode; label: string }[] = [
    { id: 'resid', label: 'Residual stream' },
    { id: 'attn', label: 'Attention output' },
    { id: 'mlp', label: 'MLP output' },
  ]
  // A layer output is one component of the residual stream, not the whole stream.
  const PART: Record<string, string> = { attn: 'attention output', mlp: 'MLP output' }
  const PART_NOTE: Record<string, string> = {
    attn: 'Attention output: the sum of the layer’s heads plus the layer bias.',
    mlp: 'MLP output: what the layer’s MLP adds to the residual stream.',
  }

  const lens = $derived(p.lenses[app.lens])
  // null while the residual stream is decoded (probabilities); otherwise logit pushes
  const part = $derived(app.decode === 'resid' ? null : p.components[app.decode])
  const topIds = $derived(part ? part.up_ids : lens.top_ids)
  const topVals = $derived(part ? part.up : lens.top_probs)
  const answerVals = $derived(part ? part.answer : lens.answer_prob)
  const topic = $derived(part ? 'direct_logit_effect' : LENS_CONCEPT[app.lens])

  const n = $derived(p.token_ids.length)
  const layers = $derived(topIds.map((_, l) => l).reverse()) // top row = last layer
  const cols = $derived(`44px repeat(${n},minmax(64px,1fr))`)
  const answer = $derived(tok(p, p.answer_ids[app.cellPos]))
  const small = $derived(meta.thresholds.display.small_direct_effect)

  const largest = (values: number[]) => Math.max(1e-9, ...values.map(Math.abs))
  // A probability is its own fraction of 1. A push is shown relative to the largest push in view.
  const gridMax = $derived(part ? largest(part.up.flatMap((row) => row.map((top) => top[0]))) : 1)
  const answerMax = $derived(part ? largest(part.answer.map((row) => row[app.cellPos])) : 1)

  const cellIds = $derived(topIds[app.cellLayer][app.cellPos])
  const cellVals = $derived(topVals[app.cellLayer][app.cellPos])
  const cellLabels = $derived(labels(cellIds.map((id) => tok(p, id))))
  const downIds = $derived(part ? part.down_ids[app.cellLayer][app.cellPos] : [])
  const downVals = $derived(part ? part.down[app.cellLayer][app.cellPos] : [])
  const downLabels = $derived(labels(downIds.map((id) => tok(p, id))))
  const cellMax = $derived(part ? largest([cellVals[0], downVals[0]]) : 1)

  const number = (value: number) => (part ? signed(value) : `${(value * 100).toFixed(1)}%`)
  const width = (fraction: number) => `${Math.max(1, Math.round(Math.min(1, Math.abs(fraction)) * 100))}%`

  function cellStyle(fraction: number, selected: boolean) {
    const a = Math.min(1, 0.05 + 0.95 * fraction)
    return (
      `background:rgba(230,237,243,${a.toFixed(3)});color:${a >= 0.5 ? '#0e1116' : 'var(--text)'};` +
      `font-weight:${a >= 0.5 ? 600 : 400};box-shadow:${selected ? '0 0 0 2px var(--panel), 0 0 0 4px var(--up)' : 'none'}`
    )
  }
</script>

<div class="bar">
  <div class="toggle" role="group" aria-label="What to decode">
    {#each DECODE as d (d.id)}
      <button class={{ on: app.decode === d.id }} type="button" aria-pressed={app.decode === d.id} onclick={() => (app.decode = d.id)}>
        {d.label}
      </button>
    {/each}
  </div>
  <div class="toggle" role="group" aria-label="Lens">
    {#each meta.lenses as name (name)}
      <button
        class={{ on: !part && app.lens === name }}
        type="button"
        disabled={!!part}
        aria-pressed={!part && app.lens === name}
        onclick={() => (app.lens = name)}
      >
        {LENS_LABEL[name] ?? name}
      </button>
    {/each}
  </div>
  {#if part}
    <span class="small"><Term id="direct_logit_effect">Direct logit effect</Term></span>
    <p class="muted small note">
      {PART_NOTE[app.decode]} It is one part of the residual stream, so it is decoded as a push on the final prediction:
      through the final norm, with the scale taken from the real pass, and the unembedding. Values are logit changes
      relative to the average token, not probabilities. The lens switch does not apply: both lenses read the whole
      residual stream.
    </p>
  {:else}
    <span class="small"><Term id={LENS_CONCEPT[app.lens]}>{LENS_LABEL[app.lens]}</Term></span>
    <p class="muted small note">{LENS_NOTE[app.lens]}</p>
  {/if}
</div>

<div class="main">
  <section class="panel grow">
    <div>
      <div class="heading">
        {#if part}
          <h2>What each layer’s {PART[app.decode]} pushes towards</h2>
        {:else}
          <h2>What the model would say next, read off at every layer</h2>
        {/if}
        <Help {topic} />
      </div>
      <p class="muted small">
        {#if part}
          Each cell shows the token that the layer’s {PART[app.decode]} pushes up most at that position, by its
          <Term id="direct_logit_effect">direct logit effect</Term>. Brightness = size of that push, relative to the
          largest in the grid ({signed(gridMax)} logits).
        {:else}
          Each cell shows the top next-token prediction decoded from the
          <Term id="residual_stream">residual stream</Term> after that layer, at that position. Brightness = its probability.
        {/if}
        Top row is the last layer. Click a cell.
      </p>
    </div>
    <div class="scroll">
      <div class="rows" style={`min-width:${44 + n * 67}px`}>
        {#each layers as l (l)}
          <div class="row" style={`grid-template-columns:${cols}`}>
            <span class="label mono">L{l}</span>
            {#each topIds[l] as ids, pos (pos)}
              <button
                type="button"
                class="cell mono"
                style={cellStyle(topVals[l][pos][0] / gridMax, l === app.cellLayer && pos === app.cellPos)}
                aria-label={`Layer ${l}, position ${pos}, ${part ? 'most pushed up' : 'top prediction'} ${exact(tok(p, ids[0]))}, ${number(topVals[l][pos][0])}`}
                title={`${exact(tok(p, ids[0]))} ${number(topVals[l][pos][0])}`}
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
        <Help {topic} />
      </div>
      <p class="muted small">
        {#if part}
          What this layer’s {PART[app.decode]} pushes, in logits, for the token after “{show(tok(p, p.token_ids[app.cellPos]))}”.
        {:else}
          Top predictions for the token after “{show(tok(p, p.token_ids[app.cellPos]))}” at this layer.
        {/if}
      </p>
    </div>
    {#if part}<h3 class="up">Pushed up</h3>{/if}
    <div class="list">
      {#each cellIds as id, k (id)}
        <div class="item">
          <span class="name mono" title={`${exact(tok(p, id))} · token ${id}`}>{cellLabels[k]}</span>
          <span class="track"><span class={['fill', { blue: !!part }]} style={`width:${width(cellVals[k] / cellMax)}`}></span></span>
          <span class="mono small w">{number(cellVals[k])}</span>
        </div>
      {/each}
    </div>
    {#if part}
      <h3 class="down">Pushed down</h3>
      <div class="list">
        {#each downIds as id, k (id)}
          <div class="item">
            <span class="name mono" title={`${exact(tok(p, id))} · token ${id}`}>{downLabels[k]}</span>
            <span class="track"><span class="fill orange" style={`width:${width(downVals[k] / cellMax)}`}></span></span>
            <span class="mono small w">{number(downVals[k])}</span>
          </div>
        {/each}
      </div>
      {#if cellMax < small}
        <p class="notice small">
          Small direct effect: this layer’s {PART[app.decode]} moves no token by more than {small} logits here (largest
          change {cellMax.toFixed(2)}).
        </p>
      {/if}
    {/if}
    <div class="traj">
      <div>
        {#if part}
          <h3>Push on the final answer “{show(answer)}” across layers</h3>
          <p class="muted small">
            Logit change, layer by layer, that the {PART[app.decode]} adds to the token the model finally predicts at
            this position.
          </p>
        {:else}
          <h3>Final answer “{show(answer)}” across layers</h3>
          <p class="muted small">
            Probability, layer by layer, of the token the model finally predicts at this position.
          </p>
        {/if}
      </div>
      <div class="list tight">
        {#each layers as l (l)}
          <div class="item">
            <span class={['mono lay', { on: l === app.cellLayer }]}>L{l}</span>
            <span class="track tall"
              ><span
                class={['fill', answerVals[l][app.cellPos] < 0 ? 'orange' : 'blue']}
                style={`width:${width(answerVals[l][app.cellPos] / answerMax)}`}
              ></span></span
            >
            <span class="mono small w muted">{number(answerVals[l][app.cellPos])}</span>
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
  .toggle button:disabled { opacity: 0.4; cursor: not-allowed; }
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
  .fill.orange { background: var(--down); border-radius: 3px; }
  .w { flex: 0 0 48px; text-align: right; }
  .lay { flex: 0 0 28px; font-size: 11px; color: var(--muted); }
  .lay.on { color: var(--text); font-weight: 600; }
  .notice { padding: 8px 10px; border: 1px solid var(--line); border-radius: 6px; }
  .traj { border-top: 1px solid var(--line); padding-top: 12px; display: flex; flex-direction: column; gap: 8px; }
</style>
