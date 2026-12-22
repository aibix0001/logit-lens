<script lang="ts">
  import { getMeta, xSae, xSaeFeature, xSaeStart, xSaeStop } from '../api'
  import { count, exact, pct1, show, signed, visible } from '../format'
  import { href } from '../router.svelte'
  import type { Meta, SaeConfig, SaeFeature, SaeFeatureRow, SaeState } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'
  import LineChart from './LineChart.svelte'

  const SIZES = [256, 512, 1024, 2048, 4096, 8192]
  const LISTED = 60 // features shown in the list at once
  let config = $state<SaeConfig>({ layer: 6, features: 2048, steps: 3000, penalty: 2 })
  let meta = $state<Meta | null>(null)
  let info = $state<SaeState | null>(null)
  let error = $state('')
  let busy = $state(false)

  getMeta()
    .then((m) => (meta = m))
    .catch(() => {})
  const limits = $derived(meta?.exhibits.sae ?? null)

  const run = $derived(info?.run ?? null)
  const running = $derived(run?.status === 'running')
  const result = $derived(run?.result ?? null)

  async function refresh() {
    try {
      info = await xSae()
    } catch (e) {
      error = (e as Error).message
    }
  }
  refresh()
  // while a run is in progress, ask for its state twice a second
  $effect(() => {
    if (!running) return
    const timer = setInterval(refresh, 500)
    return () => clearInterval(timer)
  })

  async function start(event: Event) {
    event.preventDefault()
    busy = true
    try {
      await xSaeStart(config)
      error = ''
    } catch (e) {
      error = (e as Error).message
    }
    await refresh()
    busy = false
  }
  async function stop() {
    busy = true
    try {
      info = await xSaeStop()
    } catch (e) {
      error = (e as Error).message
    }
    busy = false
  }

  const valid = $derived(
    Number.isInteger(config.steps) &&
      Number.isFinite(config.penalty) &&
      (limits === null ||
        (config.steps >= limits.limits.steps[0] &&
          config.steps <= limits.limits.steps[1] &&
          config.penalty >= limits.penalty[0] &&
          config.penalty <= limits.penalty[1])),
  )

  const points = $derived(run?.points ?? [])
  // the charts leave out the first tenth of the run: there the values are many times larger than later
  const charted = $derived(points.filter((p) => run !== null && p.step >= run.config.steps / 10))
  const share = (v: number) => `${(v * 100).toFixed(1)}%`
  const status = $derived(
    run === null
      ? ''
      : run.status === 'error'
        ? `The run failed: ${run.error}`
        : run.status === 'stopped'
          ? `Stopped at step ${count(run.step)} of ${count(run.config.steps)}`
          : run.status === 'done'
            ? `Finished ${count(run.config.steps)} steps in ${run.seconds.toFixed(1)} s`
            : run.phase === 'reading'
              ? 'GPT-2 reads the library…'
              : run.phase === 'training'
                ? `Training: step ${count(run.step)} of ${count(run.config.steps)}`
                : 'Measuring the result…',
  )

  // ---- the features of a finished run
  type Order = 'rate' | 'same' | 'peak'
  let order = $state<Order>('same')
  let search = $state('')
  let picked = $state<number | null>(null)
  let detail = $state<SaeFeature | null>(null)

  const rows = $derived.by<SaeFeatureRow[]>(() => {
    if (!result) return []
    const needle = search.trim().toLowerCase()
    const found = needle ? result.features.filter((f) => f.label.some((t) => t.toLowerCase().includes(needle))) : result.features
    return [...found].sort((a, b) => (order === 'same' ? b.same - a.same || b.rate - a.rate : b[order] - a[order]))
  })
  const oneToken = $derived(result ? result.features.filter((f) => f.same === 1).length : 0)

  async function pick(index: number) {
    picked = index
    try {
      detail = await xSaeFeature(index)
      error = ''
    } catch (e) {
      error = (e as Error).message
    }
  }
  // a new run has no features yet; when its result arrives, open the first feature of the list
  $effect(() => {
    if (!result) {
      picked = null
      detail = null
    } else if (picked === null && rows.length) pick(rows[0].index)
  })
</script>

<ExhibitFrame id="sae">
  <section class="block">
    <form class="row" onsubmit={start}>
      <label class="field">
        <span>Layer whose input is read</span>
        <select class="input" bind:value={config.layer}>
          {#each { length: meta?.model.n_layers ?? 12 } as _, l (l)}<option value={l}>{l}</option>{/each}
        </select>
      </label>
      <label class="field">
        <span>Features</span>
        <select class="input" bind:value={config.features}>
          {#each SIZES.filter((s) => !limits || (s >= limits.limits.features[0] && s <= limits.limits.features[1])) as s (s)}
            <option value={s}>{count(s)}</option>
          {/each}
        </select>
      </label>
      <label class="field">
        <span>Penalty{#if limits}&nbsp;({limits.penalty[0]} to {limits.penalty[1]}){/if}</span>
        <input class="input mono short" type="number" min={limits?.penalty[0]} max={limits?.penalty[1]} step="0.5" bind:value={config.penalty} />
      </label>
      <label class="field">
        <span>Training steps{#if limits}&nbsp;({limits.limits.steps[0]} to {count(limits.limits.steps[1])}){/if}</span>
        <input class="input mono mid" type="number" min={limits?.limits.steps[0]} max={limits?.limits.steps[1]} step="100" bind:value={config.steps} />
      </label>
      <button class="btn" type="submit" disabled={busy || running || !valid}>Start</button>
      {#if running}<button class="btn quiet" type="button" onclick={stop} disabled={busy}>Stop</button>{/if}
    </form>
    <p class="text">
      Inside GPT-2 every token is a vector of {meta?.model.d_model ?? 768} numbers, and no single number has a meaning that can be read.
      A <a href={href('c', 'sparse-autoencoder')}>sparse autoencoder</a> looks for a larger set of directions, called
      <a href={href('c', 'feature')}>features</a>, so that every vector is the sum of only a few of them. It is trained on two aims that
      pull against each other: rebuild the vector well, and use few features. The penalty sets the weight of the second aim.
    </p>
    <p class="muted small">
      {#if info}
        GPT-2 small reads the {info.cards} cards written so far in this library. The autoencoder is built new for every run and learns
        from the vectors of that reading. One run at a time for all visitors: a run that someone else started shows here too.
      {/if}
      {#if run && run.tokens < run.text_tokens}
        This run used {count(run.tokens)} of the {count(run.text_tokens)} tokens of that text:
        {run.cut
          ? 'the text is longer than one run may read, and its end was left out.'
          : `the text is cut into pieces of ${run.chunk} tokens, and a last, shorter piece is left out.`}
      {/if}
    </p>
    {#if error}<p class="error" role="alert">{error}</p>{/if}
  </section>

  {#if run}
    <section class="block">
      <h2 aria-live="polite">{status}</h2>
      <ul class="stats">
        <li class="stat">
          <span class="muted small">Vectors to learn from</span><strong>{count(run.tokens - run.held_out_tokens)}</strong>
          <span class="muted small">one per token; {count(run.held_out_tokens)} more are held out</span>
        </li>
        <li class="stat">
          <span class="muted small">Size</span><strong>{count(run.width)} → {count(run.config.features)}</strong>
          <span class="muted small">numbers of a vector → features, at the input of layer {run.config.layer}</span>
        </li>
        <li class="stat">
          <span class="muted small">One step</span><strong>{count(run.batch)}</strong>
          <span class="muted small">vectors, picked at random; penalty {run.config.penalty}</span>
        </li>
      </ul>
    </section>

    {#if charted.length > 1}
      <section class="block">
        <h2>How much of a vector the features miss</h2>
        <LineChart
          x={charted.map((p) => p.step)}
          series={[
            { name: 'held-out text', color: 'var(--series-2)', values: charted.map((p) => p.held_unexplained * 100) },
            { name: 'training text', color: 'var(--series-1)', values: charted.map((p) => p.train_unexplained * 100) },
          ]}
          xLabel="Training steps done"
          yLabel="missed, %"
          label="Share of the variation of the vectors that the rebuilt vectors miss, on training text and on held-out text, by training steps done"
          format={(v) => `${v.toFixed(1)}%`}
          xFormat={count}
        />
        <p class="text">
          The share is the squared distance between the vectors and their rebuilt copies, divided by the squared distance between the
          vectors and their mean. 0% is a perfect copy; 100% is as good as giving back the mean vector every time. The held-out text
          is every tenth piece of {run.chunk} tokens; the autoencoder never learns from it. Both charts start after the first tenth of
          the run. Before that the values are many times larger: the untrained autoencoder misses {share(points[0].held_unexplained)}
          and has {points[0].held_active.toFixed(0)} features active per token. The table below has every point.
        </p>
      </section>

      <section class="block">
        <h2>How many features one token uses</h2>
        <LineChart
          x={charted.map((p) => p.step)}
          series={[{ name: 'held-out text', color: 'var(--series-1)', values: charted.map((p) => p.held_active) }]}
          xLabel="Training steps done"
          yLabel="active features"
          label="Mean number of features that are active for one token of held-out text, by training steps done"
          format={(v) => v.toFixed(1)}
          xFormat={count}
        />
        <p class="text">
          The penalty pushes the number of active features down, out of {count(run.config.features)}. A higher penalty gives fewer active features and a worse copy; a lower one the opposite. Change it and run again to
          see the trade.
        </p>
        <details>
          <summary>All points as a table</summary>
          <div class="scroll">
            <table class="data">
              <thead>
                <tr>
                  <th class="num">Steps done</th><th class="num">Missed, training text</th><th class="num">Missed, held-out text</th>
                  <th class="num">Active features, held-out text</th>
                </tr>
              </thead>
              <tbody>
                {#each points as p (p.step)}
                  <tr>
                    <td class="num">{count(p.step)}</td><td class="num">{share(p.train_unexplained)}</td>
                    <td class="num">{share(p.held_unexplained)}</td><td class="num">{p.held_active.toFixed(1)}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        </details>
      </section>
    {/if}

    {#if result}
      <section class="block">
        <h2>What the trained autoencoder keeps</h2>
        <ul class="stats">
          <li class="stat">
            <span class="muted small">Variation explained</span><strong>{share(result.explained)}</strong>
            <span class="muted small">on held-out text; {share(result.explained_train)} on training text</span>
          </li>
          <li class="stat">
            <span class="muted small">Active features per token</span><strong>{result.active.toFixed(1)}</strong>
            <span class="muted small">of {count(run.config.features)}, on held-out text</span>
          </li>
          <li class="stat">
            <span class="muted small">Loss recovered</span><strong>{share(result.loss_recovered)}</strong>
            <span class="muted small">see the table below</span>
          </li>
          <li class="stat">
            <span class="muted small">Dead features</span><strong>{count(result.dead)}</strong>
            <span class="muted small">never active on the training text</span>
          </li>
        </ul>
        <div class="scroll">
          <table class="data fit">
            <thead><tr><th>GPT-2 on the held-out text, with the input of layer {run.config.layer}…</th><th class="num">Loss</th></tr></thead>
            <tbody>
              <tr><td>unchanged</td><td class="num">{result.loss_clean.toFixed(3)}</td></tr>
              <tr><td>replaced by the copy that the autoencoder rebuilds</td><td class="num">{result.loss_rebuilt.toFixed(3)}</td></tr>
              <tr><td>replaced by zeros</td><td class="num">{result.loss_zero.toFixed(3)}</td></tr>
            </tbody>
          </table>
        </div>
        <p class="text">
          A copy can be close in distance and still lose what the model needs. So the copy is put back into GPT-2 in place of the real
          vectors, and the model predicts the held-out text from there. "Loss recovered" is where the loss with the copy lies between
          the loss with zeros (0%) and the unchanged loss (100%). The vector of the start token is left as it is in all three rows.
        </p>
      </section>

      <section class="block">
        <h2>The features</h2>
        <p class="text">
          Each feature is one direction in the space of the vectors. To see what it reacts to, look at the tokens of the library where
          it is strongest. {count(oneToken)} of the {count(result.features.length)} features that are ever active have one and the same
          token at all of their {detail?.contexts.length ?? 20} strongest places.
        </p>
        <div class="row">
          <label class="field">
            <span>Order</span>
            <select class="input" bind:value={order}>
              <option value="same">Most tied to one token</option>
              <option value="rate">Most often active</option>
              <option value="peak">Strongest</option>
            </select>
          </label>
          <label class="field grow">
            <span>Token in the label</span>
            <input class="input mono" type="search" bind:value={search} placeholder="for example: train" />
          </label>
        </div>
        <p class="muted small">
          {rows.length > LISTED ? `The first ${LISTED} of ${count(rows.length)} features.` : `${count(rows.length)} features.`}
          The label of a feature is made of the tokens most frequent among its strongest places; nobody wrote it.
        </p>
        <div class="browser">
          <ul class="list" aria-label="Features">
            {#each rows.slice(0, LISTED) as f (f.index)}
              <li>
                <button type="button" class={['feature', { on: picked === f.index }]} aria-pressed={picked === f.index} onclick={() => pick(f.index)}>
                  <span class="muted small id">#{f.index}</span>
                  <span class="mono label">{#each f.label as t, i (i)}<span class="tokbox" title={exact(t)}>{show(t)}</span>{/each}</span>
                  <span class="muted small" title="Share of all tokens for which the feature is active">{pct1(f.rate)}</span>
                </button>
              </li>
            {/each}
          </ul>
          {#if detail}
            <article class="detail" aria-live="polite">
              <h3>Feature #{detail.index}</h3>
              <p class="muted small">
                Active for {pct1(detail.rate)} of all tokens. Strongest activation: {detail.peak.toFixed(1)}.
              </p>
              <span class="muted small">Where it is strongest (the token in the frame)</span>
              <ol class="contexts">
                {#each detail.contexts as c, i (i)}
                  <li>
                    <span class="num small value">{c.activation.toFixed(1)}</span>
                    <span class="mono context"
                      ><span class="muted">{visible(c.before).replace(/␣/g, ' ')}</span><mark>{show(c.token)}</mark><span class="muted"
                        >{visible(c.after).replace(/␣/g, ' ')}</span
                      >{#if c.held_out}<span class="muted small held" title="This piece of text was held out of training">held out</span>{/if}</span
                    >
                  </li>
                {/each}
              </ol>
              <span class="muted small">Tokens that its direction pushes up most at the output</span>
              <div class="toks">
                {#each detail.up as t (t.token_id)}<span class="mono tokbox" title="{exact(t.text)} {signed(t.push)}">{show(t.text)}</span>{/each}
              </div>
              <p class="muted small">
                For this reading the direction is sent straight to the output of the model, past the layers in between. It is rough,
                and for many features it shows nothing clear.
              </p>
            </article>
          {/if}
        </div>
        <p class="text">
          This autoencoder is small. It learned in seconds from {count(run.tokens - run.held_out_tokens)} tokens of one kind of text, so many
          of its features answer to a single token, and features for broader ideas are rare. Published autoencoders for language models
          are trained on billions of tokens and have many more features. A feature that looks clean in its strongest places can still be
          active for other reasons at weaker ones (see <a href={href('c', 'polysemanticity')}>polysemanticity</a>).
        </p>
      </section>
    {:else if run.status === 'stopped'}
      <p class="muted">A stopped run is not measured and shows no features.</p>
    {/if}
  {:else if info}
    <p class="muted">No run yet. Start one: with the settings above it takes about a quarter of a minute.</p>
  {/if}
</ExhibitFrame>

<style>
  .short { width: 96px; }
  .mid { width: 120px; }
  .grow { flex: 1 1 200px; max-width: 320px; }
  .quiet { background: transparent; color: var(--text); border: 1px solid var(--line); }
  .fit { width: auto; }
  summary { cursor: pointer; padding: 6px 0; }
  .browser { display: grid; grid-template-columns: minmax(220px, 320px) minmax(0, 1fr); gap: 16px; align-items: start; }
  .list { margin: 0; padding: 4px; list-style: none; display: flex; flex-direction: column; gap: 2px; max-height: 560px; overflow-y: auto; border: 1px solid var(--line); border-radius: 10px; scrollbar-color: var(--line) transparent; }
  .feature { width: 100%; display: grid; grid-template-columns: 44px minmax(0, 1fr) auto; align-items: center; gap: 8px; padding: 6px 8px; background: transparent; border: 1px solid transparent; border-radius: 6px; color: var(--text); text-align: left; cursor: pointer; }
  .feature:hover { background: var(--panel); }
  .feature.on { border-color: var(--up); background: var(--panel); }
  .label { display: flex; flex-wrap: wrap; gap: 3px; min-width: 0; }
  .tokbox { padding: 2px 6px; border: 1px solid var(--line); border-radius: 5px; background: var(--panel); font-size: 12px; overflow-wrap: anywhere; }
  .toks { display: flex; flex-wrap: wrap; gap: 4px; }
  .detail { min-width: 0; padding: 14px 16px; border: 1px solid var(--line); border-radius: 10px; background: var(--panel); display: flex; flex-direction: column; gap: 8px; }
  .detail h3 { margin: 0; font-size: 15px; font-weight: 600; }
  .detail p { margin: 0; }
  .contexts { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 2px; }
  .contexts li { display: grid; grid-template-columns: 40px minmax(0, 1fr); gap: 8px; align-items: baseline; padding: 3px 0; }
  .held { margin-left: 10px; padding: 0 6px; border: 1px solid var(--line); border-radius: 999px; white-space: nowrap; }
  .value { text-align: right; font-variant-numeric: tabular-nums; }
  .context { font-size: 12px; overflow-wrap: anywhere; }
  mark { background: transparent; color: var(--text); outline: 1px solid var(--series-1); outline-offset: 1px; border-radius: 3px; padding: 0 2px; margin: 0 3px; }
  @media (max-width: 720px) {
    .browser { grid-template-columns: minmax(0, 1fr); }
    .list { max-height: 260px; }
  }
</style>
