<script lang="ts">
  import { exact, pct, pct1, reveal, show, signed, tok } from './format'
  import { beat, beatLabel, builtLayers, filterNames, inForce, lastColumn, prediction } from './gen'
  import Help from './Help.svelte'
  import { app, limitReached, previewSampling } from './state.svelte'
  import Term from './Term.svelte'
  import type { Meta, Payload } from './types'

  // The pass for the last column of the sequence in view, one sub-step at a time.
  // Everything here is read from the cached payload: stepping causes no backend call.
  let { p, meta }: { p: Payload; meta: Meta } = $props()

  const LENS_LABEL: Record<string, string> = { logit: 'logit lens', tuned: 'tuned lens' }
  const LENS_CONCEPT: Record<string, string> = { logit: 'logit_lens', tuned: 'tuned_lens' }
  const LABEL_WIDTH = 52

  const L = $derived(p.attention.length)
  const T = $derived(p.token_ids.length)
  const last = $derived(T - 1)
  const prefill = $derived(T === p.n_prompt) // the prompt pass: all columns are computed together
  const who = $derived(prefill ? 'last position' : 'new position')
  const b = $derived(beat(app.sub, L))
  const built = $derived(builtLayers(app.sub, L))
  const col = $derived(lastColumn(p, app.lens))
  const block = $derived(p.lenses[app.lens])
  const pick = $derived(app.picks.at(app.step)) // the token chosen after this step; none at the newest step
  const picked = $derived(pick && (b.phase === 'pick' || b.phase === 'append') ? pick : undefined)
  const layers = $derived(col.map((_, l) => l).reverse())
  const columns = $derived(T + (b.phase === 'append' ? 1 : 0))
  const name = (id: number) => show(tok(p, id))

  interface Cell {
    text: string
    title?: string
    kind: string
    style?: string
  }
  const BLANK: Cell = { text: '', kind: 'blank' }
  const EMPTY: Cell = { text: '', kind: 'empty' }

  function layerCell(l: number, i: number): Cell {
    if (i > last) return BLANK
    if (b.phase === 'attn' && b.layer === l) {
      const w = col[l].attention[i]
      return {
        text: pct(w),
        title: `${exact(tok(p, p.token_ids[i]))}: ${pct1(w)} of the attention of the ${who} in L${l}`,
        kind: i === last ? 'read active' : 'read',
        style: `background-color:rgba(116,169,255,${(0.08 + 0.5 * w).toFixed(3)})`,
      }
    }
    const working = b.phase === 'mlp' && b.layer === l
    // in the prompt pass every column is at the same layer; later only the last column is computed
    if (l >= built && (i === last || prefill)) return EMPTY
    const id = block.up_ids[l][i][0]
    const active = working && (i === last || prefill)
    return { text: name(id), title: exact(tok(p, id)), kind: `${i === last ? 'cur' : 'old'}${active ? ' active' : ''}` }
  }

  function nextCell(i: number): Cell {
    if (i !== last) return BLANK
    if (b.phase === 'decode') return { text: '?', title: 'not chosen yet', kind: 'cur active' }
    if (picked) return { text: name(picked.token_id), title: exact(tok(p, picked.token_id)), kind: 'made' }
    return EMPTY
  }

  function tokenCell(i: number): Cell {
    if (i > last) {
      const id = picked!.token_id
      return { text: name(id), title: `${exact(tok(p, id))}, the next input`, kind: 'made coming' }
    }
    const active = b.phase === 'input' && (prefill || i === last)
    return {
      text: name(p.token_ids[i]),
      title: exact(tok(p, p.token_ids[i])),
      kind: `tok${i >= p.n_prompt ? ' made' : ''}${active ? ' active' : ''}${i === last ? ' tail' : ''}`,
    }
  }

  const span = $derived(Array.from({ length: columns }, (_, i) => i))
  // top to bottom: the token that comes next, the layers from last to first, the input tokens
  const rows = $derived([
    { label: 'next', layer: false, cells: span.map(nextCell) },
    ...layers.map((l) => ({ label: `L${l}`, layer: true, cells: span.map((i) => layerCell(l, i)) })),
    { label: 'token', layer: false, cells: span.map(tokenCell) },
  ])

  const sources = $derived(
    b.layer < 0
      ? []
      : col[b.layer].attention
          .map((w, i) => ({ w, i }))
          .sort((x, y) => y.w - x.w)
          .slice(0, 5),
  )

  // The distribution the next token is taken from: with the settings of the recorded pick,
  // or for the newest step with the settings chosen now.
  const force = $derived(inForce(p, pick, previewSampling()))
  const filters = $derived(filterNames(force))
  const filtered = $derived(force.kept < meta.model.d_vocab) // the filters cut at least one token
  const pred = $derived(prediction(p, app.lens, force.temperature, filtered ? force : undefined))
  const greedy = $derived(force.temperature === 0)
  const listed = $derived(picked !== undefined && pred.tokens.some((t) => t.id === picked.token_id))

  const count = (n: number) => n.toLocaleString('en-US')
  const perToken = $derived(L * 2 * meta.model.n_heads * meta.model.d_head)
  const cacheMiB = $derived(((T * perToken * 4) / 1048576).toFixed(2))
  const drift = $derived(app.step > 0 ? app.picks[app.step - 1].drift : 0)

  const topic = $derived(b.phase === 'attn' ? 'attention_pattern' : b.phase === 'mlp' ? 'direct_logit_effect' : 'autoregressive_generation')

  // keep the column that is being computed in view
  let scroller = $state<HTMLElement>()
  $effect(() => {
    void [p, columns]
    const el = scroller?.querySelector<HTMLElement>('.row.tokens .cell:last-child')
    if (scroller && el) reveal(scroller, el, LABEL_WIDTH + 8)
  })
</script>

<div class="main">
  <section class="panel grow">
    <div>
      <div class="heading">
        <h2>Sequence and layers</h2>
        <Help topic={LENS_CONCEPT[app.lens]} />
      </div>
      <p class="muted small">
        {#if prefill}
          Prompt pass: all {T} columns are computed together, in one pass.
        {:else}
          Generation: a system with a KV cache computes 1 new column and reuses the {last} before it.
        {/if}
        Layers stack from bottom to top. Each cell: the top token of the
        <Term id={LENS_CONCEPT[app.lens]}>{LENS_LABEL[app.lens]}</Term> at that layer and position (switch the lens on
        the Logit lens page). Blue outline: the active sub-step. Orange: generated tokens. During an attention
        sub-step the cells of the active layer show how much the {who} reads from each position, as the mean over
        the layer’s {meta.model.n_heads} heads.
      </p>
    </div>
    <div class="scroll" bind:this={scroller}>
      <div class="rows" style={`min-width:${LABEL_WIDTH + columns * 49}px`}>
        {#each rows as row (row.label)}
          <div class={['row', { tokens: row.label === 'token' }]}>
            <span class={['label', { mono: row.layer }]}>{row.label}</span>
            {#each row.cells as c, i (i)}
              <span class={['cell mono', c.kind]} title={c.title} style={c.style}>{c.text}</span>
            {/each}
          </div>
        {/each}
        <div class="row">
          <span class="label">position</span>
          {#each span as i (i)}
            <span class="cell mono blank">{i}</span>
          {/each}
        </div>
      </div>
    </div>
  </section>

  <div class="side">
    <section class="panel now">
      <div class="heading">
        <h2>{beatLabel(b)}</h2>
        <Help {topic} />
      </div>
      {#if b.phase === 'input'}
        {#if prefill}
          <p>
            The prompt pass. The whole prompt ({T} tokens with the start token) enters at once. Each token becomes a
            vector: token embedding plus position embedding. All columns are computed together, in one parallel pass.
          </p>
        {:else}
          <p>
            The picked token “{name(p.token_ids[last])}” enters as a new column at position {last}: token embedding
            plus position embedding. A system with a KV cache computes only this column. The {last} earlier columns
            stay as they are; their keys and values are in the cache.
          </p>
        {/if}
      {:else if b.phase === 'attn'}
        <p>
          The only sub-step that looks at other columns. The {who} reads the keys and values of all positions up to
          itself and copies from them.
          {#if !prefill}For the earlier positions these are the entries of a KV cache.{/if}
        </p>
        <div class="list">
          {#each sources as s (s.i)}
            <div class="item">
              <span class="mono muted pos">{s.i}</span>
              <span class="mono name" title={exact(tok(p, p.token_ids[s.i]))}>{name(p.token_ids[s.i])}</span>
              <span class="track"><span class="fill blue" style={`width:${(s.w * 100).toFixed(1)}%`}></span></span>
              <span class="mono small w">{pct1(s.w)}</span>
            </div>
          {/each}
        </div>
        <p class="muted small">
          <Term id="attention_pattern">Attention</Term> of the {who} in L{b.layer}, mean over {meta.model.n_heads}
          heads. Top {sources.length} of {T} positions.
        </p>
        <p class="muted small">
          What the attention layer adds here pushes “{name(col[b.layer].attnAdds.id)}” up most:
          {signed(col[b.layer].attnAdds.value)} (centred logit,
          <Term id="direct_logit_effect">direct logit effect</Term>).
        </p>
      {:else if b.phase === 'mlp'}
        <p>The MLP works on each column alone. No other column is read, so nothing from a KV cache is needed.</p>
        <p class="muted small">
          What the MLP adds here pushes “{name(col[b.layer].mlpAdds.id)}” up most:
          {signed(col[b.layer].mlpAdds.value)} (centred logit,
          <Term id="direct_logit_effect">direct logit effect</Term>).
        </p>
        <p class="muted small">
          <Term id="residual_stream">Residual stream</Term> of the {who} after L{b.layer}, read with the
          {LENS_LABEL[app.lens]} at temperature 1: “{name(col[b.layer].resid.id)}” {pct1(col[b.layer].resid.value)}.
        </p>
      {:else}
        {#if b.phase === 'decode'}
          <p>
            The final norm and the unembedding turn the top state of the column into one score for each of the
            {count(meta.model.d_vocab)} vocabulary tokens. Softmax turns the scores into probabilities.
            {#if !pick}{limitReached(T) || 'Press “Generate next token” to take one.'}{/if}
          </p>
        {:else if b.phase === 'pick' && picked}
          <p>
            {#if picked.temperature === 0}
              Greedy (temperature 0): the most probable token is taken, “{name(picked.token_id)}”.
            {:else}
              Sampling at temperature {picked.temperature.toFixed(2)}{#if filtered}, from the {count(force.kept)}
                {force.kept === 1 ? 'token' : 'tokens'} the filters left{/if}: one token is drawn at random with these
              probabilities. Drawn: “{name(picked.token_id)}” ({pct1(picked.probability)}).
            {/if}
          </p>
        {:else if picked}
          <p>
            “{name(picked.token_id)}” becomes the input of the next column.
            {#if prefill}
              The keys and values of all {T} prompt columns would now be the KV cache. From here on, each new token
              costs one column.
            {:else}
              The keys and values of the finished column would join the KV cache. Then the loop starts again.
            {/if}
          </p>
        {/if}
        <div class="list">
          {#each pred.tokens as t (t.id)}
            <div class={['item', { chosen: picked?.token_id === t.id, cut: t.cut }]}>
              <span class="mono name" title={`${exact(tok(p, t.id))} · token ${t.id}`}>{name(t.id)}</span>
              <span class="track"><span class="fill blue" style={`width:${(t.value * 100).toFixed(1)}%`}></span></span>
              <span class="mono small w" title={filtered ? `${pct1(t.raw)} before the filters` : undefined}>{t.cut ? 'cut' : pct1(t.value)}</span>
            </div>
          {/each}
          <div class="item rest">
            <span class="name">all other tokens</span>
            <span class="track"><span class="fill hatched" style={`width:${(pred.rest * 100).toFixed(1)}%`}></span></span>
            <span class="mono small w">{pred.rest === 0 ? '0%' : pct1(pred.rest)}</span>
          </div>
          {#if picked && !listed}
            <div class="item chosen">
              <span class="mono name" title={`token ${picked.token_id}`}>{name(picked.token_id)}</span>
              <span class="track"><span class="fill blue" style={`width:${(picked.probability * 100).toFixed(1)}%`}></span></span>
              <span class="mono small w">{pct1(picked.probability)}</span>
            </div>
          {/if}
        </div>
        <p class="muted small">
          Top {pred.tokens.length} of {count(meta.model.d_vocab)} tokens, softmax at temperature {pred.temperature}.
          {#if greedy}Greedy has no distribution of its own: these are the model’s own probabilities.{/if}
          {#if filtered}
            Then {filters.join(', ')}: <span class="mono">{count(force.kept)}</span>
            {#if force.kept === 1}
              token stays. Before the cut it held {pct1(force.mass)} of the probability; alone, it has 100%.
            {:else}
              tokens stay. Before the cut they held {pct1(force.mass)} of the probability; the bars show them rescaled
              to sum to 100%.
            {/if}
            Hover a value for the probability before the filters.
          {:else if filters.length > 0}
            {filters.join(', ')} cut nothing here.
          {/if}
          {#if picked && !listed}The drawn token is not among the top {pred.tokens.length}; it is part of “all other tokens”.{/if}
        </p>
        {#if b.phase === 'append'}
          <p class="muted small">
            One column adds {L} layers × 2 × {meta.model.n_heads} heads × {meta.model.d_head} = {count(perToken)} numbers
            to a KV cache ({(perToken * 4) / 1024} KiB as 32-bit floats).
          </p>
        {/if}
      {/if}
    </section>

    <section class="panel">
      <div class="heading">
        <h2>Cost of this step</h2>
        <Help topic="autoregressive_generation" />
      </div>
      <dl>
        <dt>Sequence</dt>
        <dd>{T} tokens: {p.n_prompt} prompt + {T - p.n_prompt} generated</dd>
        <dt>Size of a KV cache for this sequence</dt>
        <dd>{T} × {count(perToken)} = {count(T * perToken)} numbers · {cacheMiB} MiB as 32-bit floats</dd>
        <dt>Columns to compute for this token</dt>
        <dd>
          {#if prefill}{T} (the prompt pass: all columns in one pass){:else}1 with a KV cache · {T} without{/if}
        </dd>
        <dt>This app</dt>
        <dd>
          {#if prefill}
            one pass over the prompt
          {:else}
            keeps no KV cache: it runs all {T} columns again. Largest change at the earlier positions against the
            pass before: {drift.toFixed(4)} (values are stored with 4 digits)
          {/if}
        </dd>
      </dl>
    </section>
  </div>
</div>

<style>
  .main { display: flex; flex-wrap: wrap; gap: 16px; padding: 16px 24px 24px; align-items: flex-start; }
  .grow { flex: 999 1 560px; }
  .side { flex: 1 1 340px; min-width: 0; display: flex; flex-direction: column; gap: 16px; }
  .now { min-height: 360px; }
  .rows { display: flex; flex-direction: column; gap: 3px; }
  .row { display: flex; gap: 3px; }
  .row.tokens { padding-top: 6px; border-top: 1px solid var(--line); }
  .label { position: sticky; left: 0; z-index: 1; flex: 0 0 52px; display: flex; align-items: center; background: var(--panel); box-shadow: -4px 0 0 var(--panel); color: var(--muted); font-size: 11px; }
  .cell { flex: 0 0 46px; width: 46px; height: 26px; padding: 0 2px; border: 1px solid transparent; border-radius: 4px; font-size: 11px; line-height: 24px; text-align: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; transition: background-color 0.25s, border-color 0.25s; }
  .blank { color: var(--muted); }
  .empty { border: 1px dashed var(--line); }
  .old { border-color: var(--line); color: var(--muted); }
  .cur, .tok { border-color: var(--line); background: var(--raised); }
  .read { border-color: var(--line); }
  .made { border-color: var(--down); }
  .made:not(.tok) { background: rgba(255, 146, 43, 0.16); font-weight: 600; }
  .coming { border-style: dashed; }
  .tail { font-weight: 600; }
  .active { border-color: var(--up); background-color: rgba(116, 169, 255, 0.18); font-weight: 600; }
  .read.active { background-color: unset; }
  .list { display: flex; flex-direction: column; gap: 6px; }
  .item { display: flex; align-items: center; gap: 8px; }
  .item.chosen .name { color: var(--down); }
  .item.chosen .fill { background: var(--down); }
  .item.cut .name { color: var(--muted); font-weight: 400; text-decoration: line-through; }
  .item.cut .w { color: var(--muted); }
  .pos { flex: 0 0 22px; font-size: 11px; }
  .name { flex: 0 0 96px; font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rest .name { font-size: 11px; font-weight: 400; }
  .track { flex: 1; height: 8px; background: var(--bg); border-radius: 4px; overflow: hidden; }
  .fill { display: block; height: 100%; border-radius: 4px; }
  .fill.blue { background: var(--up); }
  .fill.hatched { background: repeating-linear-gradient(135deg, var(--muted) 0 3px, transparent 3px 6px); }
  .w { flex: 0 0 52px; text-align: right; }
  dl { margin: 0; display: flex; flex-direction: column; gap: 2px; }
  dt { font-size: 12px; color: var(--muted); margin-top: 6px; }
  dd { margin: 0; font-family: var(--mono); font-size: 12px; }
  @media (prefers-reduced-motion: reduce) { .cell { transition: none; } }
</style>
