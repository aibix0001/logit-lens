<script lang="ts">
  import { exact, labels, pct1, reveal, show, signed, tok } from './format'
  import { tempIndex } from './gen'
  import Help from './Help.svelte'
  import { app } from './state.svelte'
  import TempSlider from './TempSlider.svelte'
  import Term from './Term.svelte'
  import type { Decode, Fn, Meta, Payload } from './types'

  let { p, meta }: { p: Payload; meta: Meta } = $props()

  const LENS_LABEL: Record<string, string> = { logit: 'Logit lens', tuned: 'Tuned lens' }
  const LENS_CONCEPT: Record<string, string> = { logit: 'logit_lens', tuned: 'tuned_lens' }
  const LENS_NOTE: Record<string, string> = {
    logit:
      'Logit lens: the residual stream after each layer goes straight through the final norm and the unembedding. ' +
      'The final norm divides each row by that row’s own scale, so a drop from one row to the next does not mean ' +
      'that a layer pushed the token down; the two “adds” views show the pushes on one common scale.',
    tuned: 'Tuned lens: one learned affine map per layer first, then the final norm and the unembedding. The last layer has no map.',
  }
  // In the order of the computation inside a block. The first two are what one layer adds,
  // the third is the sum of everything up to and including that layer.
  const DECODE: { id: Decode; label: string }[] = [
    { id: 'attn', label: 'Attention adds' },
    { id: 'mlp', label: 'MLP adds' },
    { id: 'resid', label: 'Residual stream (running sum)' },
  ]
  // A layer output is one component of the residual stream, not the whole stream.
  const PART: Record<string, string> = { attn: 'attention output', mlp: 'MLP output' }
  const PART_NOTE: Record<string, string> = {
    attn: 'Attention output: the sum of the layer’s heads plus the layer bias.',
    mlp: 'MLP output: what the layer’s MLP adds to the residual stream.',
  }
  // The function applied to the decoded logits. `bright` completes "Brightness = ...".
  const FN: { id: Fn; label: string; unit: string; note: string; bright: string }[] = [
    {
      id: 'prob',
      label: 'Softmax',
      unit: 'Probability',
      note: 'Softmax: exp(logit / temperature), divided by the sum over the whole vocabulary. The values are probabilities and sum to 1.',
      bright: 'the probability',
    },
    {
      id: 'logprob',
      label: 'Log-softmax',
      unit: 'Log probability',
      note: 'Log-softmax: the natural log of the softmax probability. 0 is certain, more negative is less likely.',
      bright: 'the place between the smallest and the largest value in the grid',
    },
    {
      id: 'logit',
      label: 'Logits',
      unit: 'Logit',
      note:
        'Logits: the output of the unembedding as it is, before softmax. Each layer’s raw logits have their own ' +
        'mean, so they cannot be compared between rows; use Centred logits for that.',
      bright: 'the place between the smallest and the largest value in the grid',
    },
    {
      id: 'centered',
      label: 'Centred logits',
      unit: 'Centred logit',
      note: 'Centred logits: logit minus the mean logit over the vocabulary. Softmax ignores that mean, so 0 is an average token.',
      bright: 'the size, relative to the largest in the grid',
    },
  ]

  // Why a function is switched off while one layer output is decoded.
  const NO_PROBABILITY = 'Not available here: a probability exists only for the complete residual stream, not for one part of it.'
  const FN_OFF: Partial<Record<Fn, string>> = {
    prob: NO_PROBABILITY,
    logprob: NO_PROBABILITY,
    logit:
      'Not available here: the raw logit of one part includes that part’s mean over the vocabulary, which moves ' +
      'every token by the same amount. Centred logits leave it out.',
  }
  const NO_TEMPERATURE = 'Temperature is the divisor inside softmax. Logits are shown here, so it has no effect.'
  const LABEL_WIDTH = 52 // px, the sticky column with the layer names

  const lens = $derived(p.lenses[app.lens])
  // null while the residual stream is decoded
  const part = $derived(app.decode === 'resid' ? null : p.components[app.decode])
  const block = $derived(part ?? lens)
  const topic = $derived(part ? 'direct_logit_effect' : LENS_CONCEPT[app.lens])

  const fn = $derived<Fn>(part ? 'centered' : app.fnResid)
  const info = $derived(FN.find((f) => f.id === fn)!)
  const normalised = $derived(fn === 'prob' || fn === 'logprob') // softmax family: temperature applies
  const ti = $derived(tempIndex(p, app.temperature))
  // Temperature 0 is the limit of softmax: all probability on the top token of the cell.
  const greedy = $derived(normalised && app.temperature === 0)

  /** The chosen function of a centred logit x in the cell (layer, position). */
  function value(x: number, l: number, pos: number): number {
    if (fn === 'centered') return x
    if (fn === 'logit') return x + block.mean[l][pos]
    if (greedy) {
      const top = x >= block.up[l][pos][0]
      return fn === 'logprob' ? (top ? 0 : -Infinity) : top ? 1 : 0
    }
    const logProb = x / p.temperatures[ti] - block.log_z![l][pos][ti]
    return fn === 'logprob' ? logProb : Math.exp(logProb)
  }

  const largest = (values: number[]) => Math.max(1e-9, ...values.map(Math.abs))

  /** Bar length and brightness as a fraction of 1. A probability is its own fraction, a centred logit is
   *  measured from zero, logits and log probabilities between the smallest and largest value in view. */
  function scaler(values: number[]): (v: number) => number {
    if (fn === 'prob') return (v) => v
    if (fn === 'centered') {
      const hi = largest(values)
      return (v) => Math.abs(v) / hi
    }
    const finite = values.filter(Number.isFinite) // a log probability at temperature 0 can be minus infinity
    const lo = Math.min(...finite)
    const hi = Math.max(...finite)
    return (v) => (v === -Infinity ? 0 : hi > lo ? (v - lo) / (hi - lo) : 1)
  }

  const n = $derived(p.token_ids.length)
  const layers = $derived(block.up.map((_, l) => l).reverse()) // top row = last layer
  const last = $derived(block.up.length - 1) // in the residual stream view this row is the model's own output
  const cols = $derived(`${LABEL_WIDTH}px repeat(${n},minmax(64px,1fr))`)
  const answer = $derived(tok(p, p.answer_ids[app.cellPos]))
  const small = $derived(meta.thresholds.display.small_direct_effect)

  // value of the top token of every cell, [layer][position]
  const grid = $derived(block.up.map((row, l) => row.map((top, pos) => value(top[0], l, pos))))
  const gridScale = $derived(scaler(grid.flat()))

  const upIds = $derived(block.up_ids[app.cellLayer][app.cellPos])
  const upVals = $derived(block.up[app.cellLayer][app.cellPos].map((x) => value(x, app.cellLayer, app.cellPos)))
  const upLabels = $derived(labels(upIds.map((id) => tok(p, id))))
  const downIds = $derived(block.down_ids?.[app.cellLayer][app.cellPos] ?? [])
  const downVals = $derived((block.down?.[app.cellLayer][app.cellPos] ?? []).map((x) => value(x, app.cellLayer, app.cellPos)))
  const downLabels = $derived(labels(downIds.map((id) => tok(p, id))))
  const cellScale = $derived(scaler([...upVals, ...downVals]))
  // largest centred-logit change of a layer output in this cell
  const change = $derived(
    part ? largest([part.up[app.cellLayer][app.cellPos][0], part.down?.[app.cellLayer][app.cellPos][0] ?? 0]) : 0,
  )

  // Softmax of the residual stream is a full prediction: the listed tokens and all others sum to 1.
  const full = $derived(!part && fn === 'prob')
  const rest = $derived(Math.max(0, 1 - upVals.reduce((sum, v) => sum + v, 0)))
  const restCount = $derived(meta.model.d_vocab - upIds.length)

  // The token that follows in the prompt, and what this layer's readout gives it. None after the last position.
  const nextId = $derived(app.cellPos < n - 1 ? p.token_ids[app.cellPos + 1] : null)
  const nextMade = $derived(app.cellPos + 1 >= p.n_prompt) // that token was generated, not typed
  const nextVal = $derived(
    !part && nextId !== null && lens.next ? value(lens.next[app.cellLayer][app.cellPos], app.cellLayer, app.cellPos) : null,
  )

  const answers = $derived(block.answer.map((row, l) => value(row[app.cellPos], l, app.cellPos))) // [layer]
  const answerScale = $derived(scaler(answers))
  // Raw logits of different layers are not on one scale: numbers only, no bars.
  const answerBars = $derived(fn !== 'logit')

  function number(v: number): string {
    if (fn === 'prob') return greedy ? `${v * 100}%` : pct1(v) // exactly 0 or 1 at temperature 0
    if (v === -Infinity) return '−∞'
    return fn === 'centered' ? signed(v) : v.toFixed(2).replace(/^-0\.00$/, '0.00').replace('-', '−')
  }
  const width = (fraction: number) => `${Math.max(1, Math.round(Math.min(1, fraction) * 100))}%`

  // The selected cell stays in view when the grid is wider than the panel. After an arrow key
  // the focus follows the selection, so the grid is a single tab stop.
  let scroller = $state<HTMLElement>()
  let follow = false
  $effect(() => {
    void [p, block, app.cellLayer, app.cellPos]
    const el = scroller?.querySelector<HTMLElement>('.cell[aria-pressed="true"]')
    if (!scroller || !el) return
    if (follow) el.focus({ preventScroll: true })
    follow = false
    reveal(scroller, el, LABEL_WIDTH + 8)
  })

  const STEP: Record<string, [number, number]> = {
    ArrowUp: [1, 0], // the row above is the next layer
    ArrowDown: [-1, 0],
    ArrowLeft: [0, -1],
    ArrowRight: [0, 1],
  }
  function onKey(event: KeyboardEvent) {
    const step = STEP[event.key]
    if (!step) return
    event.preventDefault()
    const layer = Math.min(last, Math.max(0, app.cellLayer + step[0]))
    const pos = Math.min(n - 1, Math.max(0, app.cellPos + step[1]))
    if (layer === app.cellLayer && pos === app.cellPos) return // at the edge: nothing moves, no focus to hand on
    app.cellLayer = layer
    app.cellPos = pos
    follow = true
  }

  function cellStyle(fraction: number, selected: boolean) {
    const a = Math.min(1, 0.05 + 0.95 * fraction)
    return (
      `background:rgba(230,237,243,${a.toFixed(3)});color:${a >= 0.5 ? '#0e1116' : 'var(--text)'};` +
      `font-weight:${a >= 0.5 ? 600 : 400};box-shadow:${selected ? '0 0 0 2px var(--panel), 0 0 0 4px var(--up)' : 'none'}`
    )
  }
</script>

<div class="bar">
  <div class="pair">
    <div class="toggle" role="group" aria-label="What to decode">
      {#each DECODE as d (d.id)}
        <button class={{ on: app.decode === d.id }} type="button" aria-pressed={app.decode === d.id} onclick={() => (app.decode = d.id)}>
          {d.label}
        </button>
      {/each}
    </div>
    <div class="toggle" role="group" aria-label="Lens for the residual stream">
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
  </div>
  <div class="toggle" role="group" aria-label="Function applied to the logits">
    {#each FN as f (f.id)}
      <!-- aria-disabled, not disabled: the button keeps its tooltip with the reason -->
      <button
        class={{ on: fn === f.id, off: !!part && f.id in FN_OFF }}
        type="button"
        aria-pressed={fn === f.id}
        aria-disabled={!!part && f.id in FN_OFF}
        title={part ? FN_OFF[f.id] : undefined}
        onclick={() => {
          if (!part) app.fnResid = f.id
        }}
      >
        {f.label}
      </button>
    {/each}
  </div>
  <TempSlider {meta} disabled={!normalised} title={normalised ? undefined : NO_TEMPERATURE} />
  <p class="muted small note">
    {#if part}
      <Term id="direct_logit_effect">Direct logit effect</Term>. {PART_NOTE[app.decode]} It is one part of the residual
      stream, so its logits are its own push on the final prediction: through the final norm, with the scale taken from
      the real pass, and the unembedding. The lens switch does not apply: both lenses read the whole residual stream.
      Softmax, log-softmax and raw logits do not apply either: a probability exists only for the complete residual
      stream, and the raw logit of one part includes that part’s mean, which moves every token by the same amount.
    {:else}
      <Term id="residual_stream">Residual stream</Term>: the running sum of the embeddings and of everything that the
      attention layers and MLPs have added, up to and including the layer of the row.
      <Term id={LENS_CONCEPT[app.lens]}>{LENS_LABEL[app.lens]}</Term>. {LENS_NOTE[app.lens]}
    {/if}
    {info.note}
    {#if normalised}
      Temperature below 1 sharpens the distribution, above 1 flattens it; 1 is the model’s own. 0 is the limit:
      all probability on the top token (greedy). One setting for all pages: it also sets how the next token is picked
      on the Generation page and the Visual view.
    {:else}
      Temperature is the divisor inside softmax, so it does not apply to logits. It is one setting for all pages: it
      still sets how the next token is picked on the Generation page and the Visual view.
    {/if}
  </p>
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
          Each cell shows the token that the layer’s {PART[app.decode]} pushes up most at that position.
        {:else}
          Each cell shows the top next-token prediction decoded from the
          <Term id="residual_stream">residual stream</Term> after that layer, at that position.
        {/if}
        Value: {info.unit.toLowerCase()}. Brightness = {info.bright}. Top row is the last layer.
        {#if !part}
          Only that row is the model’s own output. The rows below are read off with the lens; the model itself
          only decodes after the last layer.
        {/if}
        Click a cell, or move with the arrow keys.
      </p>
    </div>
    <div class="scroll" bind:this={scroller}>
      <div class="rows" style={`min-width:${LABEL_WIDTH + n * 67}px`}>
        {#each layers as l (l)}
          <div class={['row', { out: !part && l === last }]} style={`grid-template-columns:${cols}`}>
            <span class="label mono">L{l}{#if !part && l === last}<span class="mark">model output</span>{/if}</span>
            {#each block.up_ids[l] as ids, pos (pos)}
              <button
                type="button"
                class="cell mono"
                style={cellStyle(gridScale(grid[l][pos]), l === app.cellLayer && pos === app.cellPos)}
                aria-pressed={l === app.cellLayer && pos === app.cellPos}
                tabindex={l === app.cellLayer && pos === app.cellPos ? 0 : -1}
                onkeydown={onKey}
                aria-label={`Layer ${l}, position ${pos}, ${part ? 'most pushed up' : 'top prediction'} ${exact(tok(p, ids[0]))}, ${info.unit.toLowerCase()} ${number(grid[l][pos])}`}
                title={`${exact(tok(p, ids[0]))} ${number(grid[l][pos])}`}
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
            <span
              class={['input mono', { on: pos === app.cellPos, made: pos >= p.n_prompt }]}
              title={pos >= p.n_prompt ? `${exact(tok(p, id))} · generated` : exact(tok(p, id))}>{show(tok(p, id))}</span
            >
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
          What this layer’s {PART[app.decode]} pushes for the token after “{show(tok(p, p.token_ids[app.cellPos]))}”.
        {:else}
          Top predictions for the token after “{show(tok(p, p.token_ids[app.cellPos]))}” at this layer.
        {/if}
        Value: {info.unit.toLowerCase()}.
      </p>
    </div>
    {#if part}<h3 class="up">Pushed up</h3>{/if}
    <div class="list">
      {#each upIds as id, k (id)}
        <div class="item">
          <span class="name mono" title={`${exact(tok(p, id))} · token ${id}`}>{upLabels[k]}</span>
          <span class="track"><span class={['fill', { blue: !!part }]} style={`width:${width(cellScale(upVals[k]))}`}></span></span>
          <span class="mono small w">{number(upVals[k])}</span>
        </div>
      {/each}
      {#if full}
        <div class="item rest" title={`1 minus the sum of the ${upIds.length} probabilities above`}>
          <span class="name">all other tokens<span class="muted count">{restCount.toLocaleString('en-US')} tokens</span></span>
          <span class="track"><span class="fill hatched" style={`width:${width(rest)}`}></span></span>
          <span class="mono small w">{greedy ? '0%' : pct1(rest)}</span>
        </div>
      {/if}
    </div>
    {#if nextVal !== null && nextId !== null}
      <div class="next">
        <h3>{nextMade ? 'Next token, as generated' : 'Actual next token in the prompt'}</h3>
        <div class="item">
          <span class="name mono" title={`${exact(tok(p, nextId))} · token ${nextId}`}>{show(tok(p, nextId))}</span>
          <span class="track"
            ><span
              class={['fill', { orange: fn === 'centered' && nextVal < 0 }]}
              style={`width:${width(cellScale(nextVal))}`}
            ></span></span
          >
          <span class="mono small w">{number(nextVal)}</span>
        </div>
        <p class="muted small">
          {info.unit} that this layer’s readout gives to the token that follows
          “{show(tok(p, p.token_ids[app.cellPos]))}” {nextMade ? 'in the generated sequence' : 'in the prompt'}. Same bar
          scale as the list above.
        </p>
      </div>
    {/if}
    {#if part}
      <h3 class="down">Pushed down</h3>
      <div class="list">
        {#each downIds as id, k (id)}
          <div class="item">
            <span class="name mono" title={`${exact(tok(p, id))} · token ${id}`}>{downLabels[k]}</span>
            <span class="track"><span class="fill orange" style={`width:${width(cellScale(downVals[k]))}`}></span></span>
            <span class="mono small w">{number(downVals[k])}</span>
          </div>
        {/each}
      </div>
      {#if change < small}
        <p class="notice small">
          Small direct effect: this layer’s {PART[app.decode]} moves no token by more than {small} logits here (largest
          change {change.toFixed(2)}).
        </p>
      {/if}
    {/if}
    <div class="traj">
      <div>
        {#if part}
          <h3>Push on the final answer “{show(answer)}” across layers</h3>
          <p class="muted small">
            {info.unit} that the {PART[app.decode]} gives, layer by layer, to the token the model finally predicts at
            this position.
          </p>
        {:else}
          <h3>Final answer “{show(answer)}” across layers</h3>
          <p class="muted small">
            {info.unit}, layer by layer, of the token the model finally predicts at this position.
            {#if !answerBars}
              No bars: each layer’s raw logits have their own mean, so the numbers are not on one scale.
            {/if}
          </p>
        {/if}
      </div>
      <div class="list tight">
        {#each layers as l (l)}
          <div class="item">
            <span class={['mono lay', { on: l === app.cellLayer }]}>L{l}</span>
            {#if answerBars}
              <span class="track tall"
                ><span
                  class={['fill', fn === 'centered' && answers[l] < 0 ? 'orange' : 'blue']}
                  style={`width:${width(answerScale(answers[l]))}`}
                ></span></span
              >
            {/if}
            <span class="mono small w muted">{number(answers[l])}</span>
          </div>
        {/each}
      </div>
    </div>
  </section>
</div>

<style>
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; padding: 16px 24px 0; }
  .note { flex: 1 1 100%; min-width: 0; }
  .toggle { display: flex; gap: 4px; padding: 4px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
  .toggle button { height: 36px; padding: 0 14px; border: none; border-radius: 6px; background: transparent; font-weight: 600; }
  .toggle button.on { background: var(--text); color: var(--bg); }
  .toggle button:disabled, .toggle button.off { opacity: 0.4; cursor: not-allowed; }
  /* the lens switch belongs to the residual stream tab: keep the two groups together */
  .pair { display: flex; flex-wrap: wrap; gap: 4px; }
  .main { display: flex; flex-wrap: wrap; gap: 16px; padding: 16px 24px 24px; align-items: flex-start; }
  .grow { flex: 999 1 640px; }
  .side { flex: 1 1 320px; gap: 14px; }
  .rows { display: flex; flex-direction: column; gap: 3px; }
  .row { display: grid; gap: 3px; align-items: center; }
  .row.inputs { padding-top: 6px; border-top: 1px solid var(--line); }
  .row.out { padding-bottom: 6px; margin-bottom: 3px; border-bottom: 1px solid var(--muted); }
  /* stays in place while the grid scrolls sideways; the shadow covers the scroller's padding */
  .label { position: sticky; left: 0; z-index: 1; align-self: stretch; display: flex; flex-direction: column; justify-content: center; background: var(--panel); box-shadow: -4px 0 0 var(--panel); color: var(--muted); font-size: 11px; }
  .mark { font-family: Inter, system-ui, sans-serif; font-size: 9px; line-height: 1.15; color: var(--text); }
  .cell { height: 40px; padding: 0 2px; border: none; border-radius: 4px; font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .input { text-align: center; font-size: 12px; font-weight: 600; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .input.on { color: var(--text); }
  .input.made { border-bottom: 2px solid var(--down); }
  .list { display: flex; flex-direction: column; gap: 8px; }
  .list.tight { gap: 4px; }
  .item { display: flex; align-items: center; gap: 10px; }
  .name { flex: 0 0 96px; font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .track { flex: 1; height: 8px; background: var(--bg); border-radius: 4px; overflow: hidden; }
  .track.tall { height: 10px; border-radius: 3px; }
  .fill { display: block; height: 100%; background: var(--text); border-radius: 4px; }
  .fill.blue { background: var(--up); border-radius: 3px; }
  .fill.orange { background: var(--down); border-radius: 3px; }
  /* not a token: the rest of the distribution */
  .fill.hatched { background: repeating-linear-gradient(135deg, var(--muted) 0 3px, transparent 3px 6px); }
  .rest .name { font-size: 11px; font-weight: 400; white-space: normal; line-height: 1.25; }
  .count { display: block; }
  .next { border-top: 1px solid var(--line); padding-top: 12px; display: flex; flex-direction: column; gap: 8px; }
  .w { flex: 0 0 60px; margin-left: auto; text-align: right; }
  .lay { flex: 0 0 28px; font-size: 11px; color: var(--muted); }
  .lay.on { color: var(--text); font-weight: 600; }
  .notice { padding: 8px 10px; border: 1px solid var(--line); border-radius: 6px; }
  .traj { border-top: 1px solid var(--line); padding-top: 12px; display: flex; flex-direction: column; gap: 8px; }
</style>
