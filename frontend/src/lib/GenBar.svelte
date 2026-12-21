<script lang="ts">
  import { beat, beatLabel, filterNames, keptBy, lastSub } from './gen'
  import {
    app,
    atEnd,
    atStart,
    backToPrompt,
    generate,
    inputChanged,
    limitProblem,
    limitReached,
    nextSub,
    prevSub,
    sampling,
    setStep,
    setSub,
    setTopKText,
    togglePlay,
    tokenLimit,
    topKProblem,
  } from './state.svelte'

  import TempSlider from './TempSlider.svelte'
  import Term from './Term.svelte'
  import type { Meta, Payload } from './types'

  // Controls shared by the Generation page and the Visual view. They move through recorded
  // steps; only "Generate next token" asks the backend.
  let { p, meta }: { p: Payload; meta: Meta } = $props()

  const L = $derived(p.attention.length)
  const end = $derived(lastSub(L, app.step < app.picks.length))
  const length = $derived(app.full?.token_ids.length ?? 0)
  const limit = $derived(tokenLimit())
  const atLimit = $derived(limitReached(length))
  const badLimit = $derived(limitProblem())
  const badTopK = $derived(topKProblem())
  const greedy = $derived(app.temperature === 0)
  // why Generate is off, if it is; greedy uses no filter, so a bad top-k value does not stop it
  const blocked = $derived(atLimit || badLimit || (greedy ? '' : badTopK))
  const off = $derived(app.stepping || app.loading || !!blocked)

  // what the filters would leave of the model's newest output: the next pick starts from it
  const next = $derived(sampling())
  const filters = $derived(filterNames(next))
  const tail = $derived(app.full?.last_sorted)
  const left = $derived(tail ? keptBy(tail, next) : undefined)
  const GREEDY_TITLE = 'Temperature 0 takes the most probable token. No filter can remove that token, so the filters change nothing.'
  const count = (n: number) => n.toLocaleString('en-US')
</script>

<section class="panel bar">
  <div class="line">
    <button
      type="button"
      class="go"
      aria-disabled={off}
      title={blocked || undefined}
      onclick={() => {
        if (!off) generate()
      }}
    >
      {app.stepping ? 'Generating…' : 'Generate next token'}
    </button>
    <button
      type="button"
      disabled={app.picks.length === 0}
      title="Back to the prompt alone. The generated tokens are discarded; sampled ones cannot be drawn again."
      onclick={backToPrompt}>Discard generated tokens</button
    >
    <span class="sep" aria-hidden="true"></span>
    <div class="group" role="group" aria-label="Generated tokens in view">
      <button type="button" aria-label="One generated token fewer" disabled={app.step === 0} onclick={() => setStep(app.step - 1)}>−</button>
      <span class="small count">prompt + <span class="mono">{app.step}</span> of <span class="mono">{app.picks.length}</span> generated</span>
      <button type="button" aria-label="One generated token more" disabled={app.step >= app.picks.length} onclick={() => setStep(app.step + 1)}>+</button>
    </div>
    <span class="sep" aria-hidden="true"></span>
    <button type="button" disabled={atStart()} onclick={prevSub}>Previous</button>
    <button type="button" class="play" onclick={togglePlay}>{app.playing ? 'Pause' : 'Play'}</button>
    <button type="button" disabled={atEnd()} onclick={nextSub}>Next</button>
    <span class="muted small">
      {#if length > limit}
        {length} tokens used, more than the token limit of {limit}: no more tokens can be generated
      {:else}
        {length} of {limit} tokens used
      {/if}
    </span>
  </div>
  <label class="line small muted">
    <span class="name">Sub-step</span>
    <input class="wide" type="range" min="0" max={end} step="1" value={app.sub} oninput={(e) => setSub(Number(e.currentTarget.value))} />
    <span class="mono now">{app.sub + 1} of {end + 1} · {beatLabel(beat(app.sub, L))}</span>
  </label>
  <div class="line small">
    <TempSlider {meta} />
    <span class="muted">
      {#if app.temperature === 0}
        0 is greedy: the next token is the most probable one.
      {:else}
        The next token is drawn at random from softmax at this temperature. 0 is greedy.
      {/if}
      Used for the next “Generate next token”; recorded tokens keep theirs. One setting for all pages: it also sets
      the softmax on the Logit lens page.
    </span>
  </div>
  <div class={['line small filters', { off: greedy }]} title={greedy ? GREEDY_TITLE : undefined}>
    <span class="name muted"><Term id="sampling_filters">Filters</Term></span>
    <label title="Top-k keeps the k most probable tokens. 0 switches it off.">
      <span class="muted">Top-k</span>
      <input
        class={['k mono', { invalid: badTopK }]}
        type="number"
        min="0"
        max={meta.model.d_vocab}
        step="1"
        disabled={greedy}
        value={app.topKText}
        aria-invalid={badTopK ? 'true' : undefined}
        aria-describedby="filters-note"
        oninput={(e) => setTopKText(e.currentTarget.value)}
      />
    </label>
    <label title="Top-p keeps the most probable tokens until their probabilities sum to p. 1 switches it off.">
      <span class="muted">Top-p</span>
      <input type="range" min="0.01" max="1" step="0.01" disabled={greedy} bind:value={app.topP} oninput={() => inputChanged('sampling')} />
      <span class="mono value">{app.topP.toFixed(2)}</span>
    </label>
    <label title="Min-p drops every token whose probability is below p times that of the most probable token. 0 switches it off.">
      <span class="muted">Min-p</span>
      <input type="range" min="0" max="1" step="0.01" disabled={greedy} bind:value={app.minP} oninput={() => inputChanged('sampling')} />
      <span class="mono value">{app.minP.toFixed(2)}</span>
    </label>
    <span class="muted note" id="filters-note">
      {#if greedy}
        Not used at temperature 0.
      {:else if badTopK}
        <span class="bad">{badTopK} Generate is off until it is corrected.</span>
      {:else if filters.length === 0}
        All off (top-k 0, top-p 1, min-p 0): every token can be drawn.
      {:else if left}
        Applied after the temperature, in this order. Each filter works on the tokens the one before left, rescaled to
        100%. They leave <span class="mono kept">{count(left.kept)}</span> of {count(meta.model.d_vocab)} tokens for the
        next pick.
      {/if}
    </span>
  </div>
</section>

<style>
  .bar { margin: 16px 24px 0; }
  .line { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; min-width: 0; }
  button { min-height: 40px; padding: 0 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--raised); }
  button:disabled, button[aria-disabled='true'] { opacity: 0.45; cursor: not-allowed; }
  .go { background: var(--up); border-color: var(--up); color: var(--bg); font-weight: 600; min-width: 170px; }
  .play { min-width: 76px; }
  .sep { width: 1px; height: 28px; background: var(--line); margin: 0 6px; }
  .group { display: flex; align-items: center; gap: 8px; }
  .group button { min-width: 40px; padding: 0; font-weight: 600; }
  .count { white-space: nowrap; }
  .name { flex: 0 0 76px; }
  .wide { flex: 1 1 320px; min-width: 0; accent-color: var(--up); }
  .now { flex: 0 1 220px; color: var(--text); }
  .filters { gap: 8px 18px; }
  .filters label { display: flex; align-items: center; gap: 8px; min-width: 0; }
  .filters input[type='range'] { flex: 0 1 150px; width: 150px; min-width: 60px; accent-color: var(--up); }
  .filters .k { width: 84px; min-height: 32px; padding: 0 8px; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); color: var(--text); }
  .filters .value { min-width: 32px; color: var(--text); font-weight: 600; }
  .filters .kept { color: var(--text); font-weight: 600; }
  .filters.off label { opacity: 0.4; }
  .filters .k.invalid { border: 2px solid var(--down); }
  .bad { color: var(--text); }
  .filters .note { flex: 1 1 260px; }
</style>
