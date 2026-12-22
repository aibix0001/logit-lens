<script lang="ts">
  import { getMeta, xAttention } from '../api'
  import { exact, pct1, show } from '../format'
  import type { AttentionResult, Meta } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'

  let prompt = $state('When Mary and John went to the store, John gave a drink to')
  let layer = $state(9)
  let head = $state(9)
  let meta = $state<Meta | null>(null)
  let result = $state<AttentionResult | null>(null)
  let shownPrompt = $state('')
  let error = $state('')
  let loading = $state(false)
  let source = $state(0) // the row whose dot product is taken apart
  let pointed = $state<number | null>(null)
  let serial = 0

  /** position null: the last token of the prompt */
  async function run(position: number | null) {
    const mine = ++serial
    const sent = prompt
    loading = true
    try {
      const answer = await xAttention(sent, layer, head, position)
      if (mine !== serial) return
      result = answer
      shownPrompt = sent
      // open the token that gets the most attention
      source = answer.rows.reduce((best, r) => (r.weight > answer.rows[best].weight ? r.position : best), 0)
      pointed = null
      error = ''
    } catch (e) {
      if (mine === serial) error = (e as Error).message
    } finally {
      if (mine === serial) loading = false
    }
  }

  getMeta()
    .then((m) => (meta = m))
    .catch((e) => (error = (e as Error).message))
  run(null)

  function submit(event: SubmitEvent) {
    event.preventDefault()
    run(null)
  }
  // a new head keeps the looking token while the prompt is the one on screen
  const again = () => run(result && shownPrompt === prompt ? result.position : null)

  const stale = $derived(result !== null && shownPrompt !== prompt)
  const looking = $derived(result ? result.tokens[result.position] : '')
  const row = $derived(result?.rows[source])
  const top = $derived(result ? Math.max(...result.rows.map((r) => r.weight)) : 1)
  const f = (v: number) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2)

  // the 64 summands of one dot product as bars around a zero line
  const BAR = { w: 640, h: 120, pad: 4 }
  const bars = $derived.by(() => {
    if (!row || row.products.length === 0) return []
    const peak = Math.max(...row.products.map(Math.abs), 1e-9)
    const slot = (BAR.w - 2 * BAR.pad) / row.products.length
    const half = BAR.h / 2 - BAR.pad
    return row.products.map((v, i) => {
      const len = (Math.abs(v) / peak) * half
      return { i, v, x: BAR.pad + i * slot + 1, w: Math.max(slot - 2, 1), y: v >= 0 ? BAR.h / 2 - len : BAR.h / 2, h: len }
    })
  })
</script>

<ExhibitFrame id="attention">
  <section class="block">
    <form class="row" onsubmit={submit}>
      <label class="field grow">
        <span>Prompt</span>
        <input class="input mono" bind:value={prompt} autocomplete="off" spellcheck="false" />
      </label>
      {#if meta}
        <label class="field">
          <span>Layer</span>
          <select class="input" bind:value={layer} onchange={again}>
            {#each { length: meta.model.n_layers } as _, i (i)}<option value={i}>{i}</option>{/each}
          </select>
        </label>
        <label class="field">
          <span>Head</span>
          <select class="input" bind:value={head} onchange={again}>
            {#each { length: meta.model.n_heads } as _, i (i)}<option value={i}>{i}</option>{/each}
          </select>
        </label>
      {/if}
      <button class="btn" type="submit" disabled={loading || !prompt}>{loading ? 'Running…' : 'Run'}</button>
    </form>
    {#if error}<p class="error" role="alert">{error}</p>{/if}
    {#if stale}
      <p class="notice small" role="status">The numbers below are for an earlier prompt: <span class="mono">{shownPrompt}</span></p>
    {/if}
  </section>

  {#if result}
    <section class="block">
      <h2>The token that looks</h2>
      <p class="muted small">
        Attention is computed for every token separately. Choose the token whose attention to follow. It can look at itself and at
        the tokens before it.
      </p>
      <div class="tokens">
        {#each result.tokens as t, i (i)}
          <button type="button" class={['tok mono', { on: i === result.position }]} aria-pressed={i === result.position} title={exact(t)} onclick={() => run(i)}>
            {show(t)}
          </button>
        {/each}
      </div>
    </section>

    <section class="block">
      <h2>Layer {result.layer}, head {result.head}: where <span class="mono">{show(looking)}</span> looks</h2>
      <p class="text">
        The head turns the looking token into a query and every token into a key, each a list of {result.d_head} numbers. Four steps
        make the attention weights from them. The last column is what the model itself produced in the same run.
      </p>
      <div class="scroll">
        <table class="data">
          <thead>
            <tr>
              <th>Token looked at</th>
              <th class="num">1 · dot product</th>
              <th class="num">2 · ÷ √{result.d_head} = {result.divisor}</th>
              <th>3 · mask</th>
              <th>4 · softmax</th>
              <th class="num">Model</th>
            </tr>
          </thead>
          <tbody>
            {#each result.rows as r (r.position)}
              <tr class={{ hidden: !r.visible, on: r.position === source }}>
                <td>
                  {#if r.visible}
                    <button type="button" class="pick mono" aria-pressed={r.position === source} title={exact(result.tokens[r.position])} onclick={() => (source = r.position)}>
                      {show(result.tokens[r.position])}
                    </button>
                  {:else}
                    <span class="mono" title={exact(result.tokens[r.position])}>{show(result.tokens[r.position])}</span>
                  {/if}
                </td>
                <td class="num">{f(r.dot)}</td>
                <td class="num">{f(r.score)}</td>
                <td class="small">{r.visible ? 'kept' : 'removed: comes later'}</td>
                <td>
                  {#if r.visible}
                    <span class="share"><span class="fill" style:width="{(r.weight / top) * 100}%"></span></span>
                    <span class="mono">{pct1(r.weight)}</span>
                  {:else}
                    <span class="mono">0</span>
                  {/if}
                </td>
                <td class="num">{r.visible ? pct1(r.model_weight) : '0'}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      <p class="muted small">
        Check: the largest difference between column 4 and the weights of the model is {result.max_diff.toExponential(1)}. Softmax
        makes the kept scores positive and scales them to a sum of 100%; a score that is higher by 1 gives a weight about 2.7 times
        as large.
      </p>
    </section>

    {#if row && bars.length}
      <section class="block">
        <h2>Step 1 for <span class="mono">{show(result.tokens[source])}</span>: one dot product</h2>
        <p class="text">
          The dot product multiplies the query and the key number by number and adds the {result.d_head} products. A bar above the
          line is a dimension in which query and key agree, a bar below one in which they disagree. Together they add up to
          <span class="mono">{f(row.dot)}</span>. Select another token in the table to see its products.
        </p>
        <svg viewBox="0 0 {BAR.w} {BAR.h}" role="img" aria-label="The {result.d_head} products of the query and the key, one bar per dimension">
          <line x1="0" x2={BAR.w} y1={BAR.h / 2} y2={BAR.h / 2} class="zero" />
          {#each bars as b (b.i)}
            <rect
              x={b.x}
              y={b.y}
              width={b.w}
              height={b.h}
              rx="1.5"
              class={[b.v >= 0 ? 'plus' : 'minus', { lit: pointed === b.i }]}
            />
            <rect
              x={b.x - 1}
              y="0"
              width={b.w + 2}
              height={BAR.h}
              class="hit"
              role="presentation"
              onpointerenter={() => (pointed = b.i)}
              onpointerleave={() => (pointed = null)}
            />
          {/each}
        </svg>
        <p class="muted small" aria-live="polite">
          {#if pointed !== null}
            Dimension {pointed}: query × key = <span class="mono">{f(row.products[pointed])}</span>
          {:else}
            <span class="key plus"></span> query and key agree&nbsp;&nbsp;<span class="key minus"></span> they disagree. Point at a bar for its value.
          {/if}
        </p>
      </section>
    {/if}
  {/if}
</ExhibitFrame>

<style>
  .grow { flex: 1 1 320px; }
  .tokens { display: flex; flex-wrap: wrap; gap: 4px; }
  .tok { padding: 6px 9px; border: 1px solid var(--line); border-radius: 6px; background: var(--panel); font-size: 13px; }
  .tok.on { background: var(--text); color: var(--bg); border-color: var(--text); font-weight: 600; }
  tr.hidden td { color: var(--muted); }
  tr.on td { background: var(--panel); }
  .pick { padding: 3px 7px; border: 1px solid var(--line); border-radius: 5px; background: transparent; font-size: 13px; }
  .pick[aria-pressed='true'] { border-color: var(--up); }
  .share { display: inline-block; width: 120px; height: 10px; margin-right: 8px; vertical-align: middle; background: var(--raised); border-radius: 0 4px 4px 0; }
  .fill { display: block; height: 100%; background: var(--series-1); border-radius: 0 4px 4px 0; }
  svg { width: 100%; max-width: 760px; height: auto; }
  .zero { stroke: var(--muted); stroke-width: 1; }
  .plus { fill: var(--series-1); background: var(--series-1); }
  .minus { fill: var(--series-2); background: var(--series-2); }
  .lit { filter: brightness(1.35); }
  .hit { fill: transparent; }
  .key { display: inline-block; width: 10px; height: 10px; border-radius: 2px; vertical-align: baseline; }
</style>
