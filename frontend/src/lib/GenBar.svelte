<script lang="ts">
  import { beat, beatLabel, lastSub } from './gen'
  import { app, backToPrompt, generate, setStep, setSub, togglePlay, tokenLimit } from './state.svelte'
  import TempSlider from './TempSlider.svelte'
  import type { Meta, Payload } from './types'

  // Controls shared by the Generation page and the Visual view. They move through recorded
  // steps; only "Generate next token" asks the backend.
  let { p, meta }: { p: Payload; meta: Meta } = $props()

  const L = $derived(p.attention.length)
  const end = $derived(lastSub(L, app.step < app.picks.length))
  const length = $derived(app.full?.token_ids.length ?? 0)
  const limit = $derived(tokenLimit())
  const full = $derived(length >= limit)
  const off = $derived(app.stepping || app.loading || full)
</script>

<section class="panel bar">
  <div class="line">
    <button
      type="button"
      class="go"
      aria-disabled={off}
      title={full ? `The sequence has reached the token limit of ${limit}.` : undefined}
      onclick={() => {
        if (!off) generate()
      }}
    >
      {app.stepping ? 'Generating…' : 'Generate next token'}
    </button>
    <button type="button" disabled={app.picks.length === 0} onclick={backToPrompt}>Back to the prompt</button>
    <span class="sep" aria-hidden="true"></span>
    <div class="group" role="group" aria-label="Generated tokens in view">
      <button type="button" aria-label="One generated token fewer" disabled={app.step === 0} onclick={() => setStep(app.step - 1)}>−</button>
      <span class="small count">prompt + <span class="mono">{app.step}</span> of <span class="mono">{app.picks.length}</span> generated</span>
      <button type="button" aria-label="One generated token more" disabled={app.step >= app.picks.length} onclick={() => setStep(app.step + 1)}>+</button>
    </div>
    <span class="sep" aria-hidden="true"></span>
    <button type="button" disabled={app.sub === 0} onclick={() => setSub(app.sub - 1)}>Previous</button>
    <button type="button" class="play" onclick={togglePlay}>{app.playing ? 'Pause' : 'Play'}</button>
    <button type="button" disabled={app.sub >= end} onclick={() => setSub(app.sub + 1)}>Next</button>
    <span class="muted small">{length} of {limit} tokens used</span>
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
      Used for the next “Generate next token”; recorded tokens keep theirs.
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
</style>
