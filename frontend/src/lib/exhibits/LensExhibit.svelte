<script lang="ts">
  import GenBar from '../GenBar.svelte'
  import Generation from '../Generation.svelte'
  import HeadGrid from '../HeadGrid.svelte'
  import Heatmap from '../Heatmap.svelte'
  import LensView from '../LensView.svelte'
  import OVPanel from '../OVPanel.svelte'
  import Papers from '../Papers.svelte'
  import { onDestroy } from 'svelte'
  import Chips from '../library/Chips.svelte'
  import { lib } from '../library/library.svelte'
  import { href } from '../router.svelte'
  import { app, inputChanged, limitProblem, pause, run, setLimitText, start } from '../state.svelte'
  import TokenStrip from '../TokenStrip.svelte'
  import Visual from '../Visual.svelte'

  // The four pages of the GPT-2 small experiment. The address names the page.
  let { view }: { view: string } = $props()

  const pages = [
    { id: 'heads', label: 'Heads' },
    { id: 'lens', label: 'Logit lens' },
    { id: 'gen', label: 'Generation' },
    { id: 'visual', label: 'Visual view' },
  ] as const
  const known = $derived(pages.some((p) => p.id === view))

  $effect(() => {
    if (known) app.view = view as (typeof pages)[number]['id']
  })

  // the model runs only when one of these pages is opened, and once
  start()
  onDestroy(pause)

  const exhibit = $derived(lib.index?.exhibits.find((x) => x.id === `lens/${app.view}`))
  // the cards that this page shows live
  const shown = $derived(lib.index ? Object.keys(lib.index.concepts).filter((id) => lib.index!.concepts[id].exhibit === `lens/${app.view}`) : [])

  // The results on screen belong to the last prompt that ran. After an error, during a run
  // and while the field is edited, that is not the text in the prompt field.
  const stale = $derived(app.payload !== null && app.payload.prompt !== app.prompt)

  const badLimit = $derived(limitProblem())
  // Run starts again from the prompt: generated tokens are gone afterwards
  const runTitle = $derived(
    badLimit ||
      (app.picks.length > 0
        ? `Run starts again from the prompt and discards the ${app.picks.length} generated ${app.picks.length === 1 ? 'token' : 'tokens'}.`
        : undefined),
  )

  function submit(event: SubmitEvent) {
    event.preventDefault()
    run()
  }
</script>

{#if !known}
  <main class="page"><p>This experiment has no page with this address. <a href={href('x', 'lens', 'heads')}>Open its first page</a></p></main>
{:else}
<section class="lensbar" aria-label="Controls of this experiment">
  <h1>{exhibit?.title ?? 'GPT-2 small'}</h1>
  <nav aria-label="Pages of this experiment">
    {#each pages as p (p.id)}
      <a class={{ on: app.view === p.id }} href={href('x', 'lens', p.id)} aria-current={app.view === p.id ? 'page' : undefined}>{p.label}</a>
    {/each}
  </nav>
  <button type="button" class={['papers', { on: app.helpOpen }]} aria-pressed={app.helpOpen} onclick={() => (app.helpOpen = !app.helpOpen)}>Papers</button>
  <form onsubmit={submit}>
    <label for="prompt" class="muted small">Prompt</label>
    <input
      id="prompt"
      class="mono"
      bind:value={app.prompt}
      oninput={(e) => {
        if (e.currentTarget.value) inputChanged('prompt')
      }}
      autocomplete="off"
      spellcheck="false"
    />
    <button type="submit" class="run" disabled={app.loading || !app.prompt || !!badLimit} title={runTitle}>
      {app.loading ? 'Running…' : 'Run'}
    </button>
    {#if app.meta}
      <label class="muted small limit" title="Prompt plus generated tokens, start token included. Applies to the next Run and to Generate next token.">
        Token limit
        <input
          class={['mono', { invalid: badLimit }]}
          type="number"
          min={app.meta.min_tokens}
          max={app.meta.max_tokens_cap}
          step="1"
          value={app.limitText}
          aria-invalid={badLimit ? 'true' : undefined}
          aria-describedby="limit-note"
          oninput={(e) => setLimitText(e.currentTarget.value)}
        />
        {#if badLimit}
          <span id="limit-note" class="bad">{badLimit} Run and Generate are off until it is corrected.</span>
        {:else}
          <span id="limit-note">of at most {app.meta.max_tokens_cap}, start token included</span>
        {/if}
      </label>
    {/if}
  </form>
  {#if app.meta}
    <span class="muted small">
      {app.meta.model.name} · {app.meta.model.n_layers} layers × {app.meta.model.n_heads} heads · width {app.meta.model.d_model}
    </span>
  {/if}
</section>

{#if shown.length}
  <div class="cards small"><span class="muted">In the library:</span> <Chips ids={shown} /></div>
{/if}

{#if app.error}
  <p class="error" role="alert">{app.error}</p>
{/if}

{#if app.meta && app.payload}
  {#if stale}
    <p class="stale small" role="status">
      The results below are for an earlier prompt, not for the text in the prompt field:
      <span class="mono shown">{app.payload.prompt}</span>
    </p>
  {/if}
  {#if app.picks.length > 0 && (app.view === 'heads' || app.view === 'lens')}
    <p class="stale small" role="status">
      Sequence shown: the prompt plus {app.step} of {app.picks.length} generated tokens, marked in orange. Change it on
      the Generation page.
    </p>
  {/if}
  <div class={{ dim: stale }}>
    {#if app.view === 'gen'}
      <GenBar p={app.payload} meta={app.meta} />
      <Generation p={app.payload} meta={app.meta} />
    {:else if app.view === 'visual'}
      <GenBar p={app.payload} meta={app.meta} />
      <Visual p={app.payload} meta={app.meta} />
    {:else if app.view === 'heads'}
      <div class="strip"><TokenStrip p={app.payload} meta={app.meta} /></div>
      <main>
        <div class="a"><HeadGrid meta={app.meta} /></div>
        <div class="b"><Heatmap p={app.payload} meta={app.meta} /></div>
        <div class="c"><OVPanel p={app.payload} meta={app.meta} /></div>
      </main>
    {:else}
      <LensView p={app.payload} meta={app.meta} />
    {/if}
  </div>
{:else if !app.error}
  <p class="muted loading">Loading the model's answer…</p>
{/if}

{#if app.helpOpen}
  <Papers />
{/if}
{/if}

<style>
  .lensbar { display: flex; flex-wrap: wrap; align-items: center; gap: 16px; padding: 12px 24px; border-bottom: 1px solid var(--line); }
  h1 { font-size: 16px; font-weight: 600; }
  nav { display: flex; gap: 4px; }
  nav a { padding: 10px 14px; border-radius: 6px; color: var(--muted); text-decoration: none; }
  nav a.on { background: var(--raised); color: var(--text); font-weight: 600; }
  .cards { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 12px 24px 0; }
  .papers { height: 40px; padding: 0 14px; border: 1px solid var(--line); border-radius: 6px; background: transparent; font-weight: 600; }
  .papers.on { background: var(--text); color: var(--bg); }
  form { flex: 1 1 360px; min-width: 0; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .limit { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; min-width: 0; }
  .limit input { flex: 0 0 64px; width: 64px; padding: 0 8px; }
  input.invalid { border: 2px solid var(--down); }
  .bad { color: var(--text); }
  input { flex: 1 1 200px; min-width: 0; height: 40px; padding: 0 12px; background: var(--panel); border: 1px solid var(--line); border-radius: 6px; font-size: 13px; }
  .run { height: 40px; padding: 0 18px; background: var(--text); color: var(--bg); border: none; border-radius: 6px; font-weight: 600; }
  .run:disabled { opacity: 0.6; cursor: default; }
  .error { margin: 16px 24px 0; padding: 10px 12px; border: 1px solid var(--down); border-radius: 8px; }
  .loading { padding: 24px; }
  .stale { margin: 16px 24px 0; padding: 10px 12px; border: 1px dashed var(--muted); border-radius: 8px; }
  .shown { white-space: pre-wrap; overflow-wrap: anywhere; font-weight: 600; }
  .dim { opacity: 0.45; }
  .strip { padding: 16px 24px 0; }
  main { display: flex; flex-wrap: wrap; gap: 16px; padding: 16px 24px 24px; align-items: flex-start; }
  .a { flex: 1 1 360px; min-width: 0; }
  .b { flex: 1.3 1 420px; min-width: 0; }
  .c { flex: 1 1 320px; min-width: 0; }
</style>
