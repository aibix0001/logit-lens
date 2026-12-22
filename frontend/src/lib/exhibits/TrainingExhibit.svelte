<script lang="ts">
  import { getMeta, xTraining, xTrainingStart, xTrainingStop } from '../api'
  import { count, visible } from '../format'
  import { href } from '../router.svelte'
  import type { Meta, TrainingConfig, TrainingState } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'
  import LineChart from './LineChart.svelte'

  const WIDTHS = [32, 64, 96, 128, 192, 256]
  const CONTEXTS = [16, 32, 64, 128]
  let config = $state<TrainingConfig>({ layers: 3, width: 96, context: 64, steps: 1000 })
  let limits = $state<Meta['exhibits']['training']['limits'] | null>(null)
  let info = $state<TrainingState | null>(null)
  let error = $state('')
  let busy = $state(false)

  getMeta()
    .then((m) => (limits = m.exhibits.training.limits))
    .catch(() => {})

  const run = $derived(info?.run ?? null)
  const running = $derived(run?.status === 'running')

  async function refresh() {
    try {
      info = await xTraining()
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
      await xTrainingStart(config)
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
      info = await xTrainingStop()
    } catch (e) {
      error = (e as Error).message
    }
    busy = false
  }

  const inRange = (key: 'layers' | 'steps') =>
    Number.isInteger(config[key]) && (limits === null || (config[key] >= limits[key][0] && config[key] <= limits[key][1]))
  const valid = $derived(inRange('layers') && inRange('steps'))

  const points = $derived(run?.points ?? [])
  const last = $derived(points[points.length - 1])
  // the point with the lowest loss on held-out text
  const best = $derived(points.reduce<(typeof points)[number] | null>((b, p) => (b === null || p.held_out < b.held_out ? p : b), null))
  const memorises = $derived(best !== null && last !== undefined && last.held_out > best.held_out + 0.1)
  const loss = (v: number) => v.toFixed(2)
  const status = $derived(
    run === null
      ? ''
      : run.status === 'running'
        ? `Training: step ${count(run.step)} of ${count(run.config.steps)}`
        : run.status === 'done'
          ? `Finished ${count(run.config.steps)} steps in ${run.seconds.toFixed(1)} s`
          : run.status === 'stopped'
            ? `Stopped at step ${count(run.step)} of ${count(run.config.steps)}`
            : `The run failed: ${run.error}`,
  )
</script>

<ExhibitFrame id="training">
  <section class="block">
    <form class="row" onsubmit={start}>
      <label class="field">
        <span>Layers{#if limits}&nbsp;({limits.layers[0]} to {limits.layers[1]}){/if}</span>
        <input class="input mono short" type="number" min={limits?.layers[0]} max={limits?.layers[1]} step="1" bind:value={config.layers} />
      </label>
      <label class="field">
        <span>Width of a vector</span>
        <select class="input" bind:value={config.width}>
          {#each WIDTHS as w (w)}<option value={w}>{w}</option>{/each}
        </select>
      </label>
      <label class="field">
        <span>Context, characters</span>
        <select class="input" bind:value={config.context}>
          {#each CONTEXTS as c (c)}<option value={c}>{c}</option>{/each}
        </select>
      </label>
      <label class="field">
        <span>Training steps{#if limits}&nbsp;({limits.steps[0]} to {count(limits.steps[1])}){/if}</span>
        <input class="input mono mid" type="number" min={limits?.steps[0]} max={limits?.steps[1]} step="50" bind:value={config.steps} />
      </label>
      <button class="btn" type="submit" disabled={busy || running || !valid}>Start training</button>
      {#if running}<button class="btn quiet" type="button" onclick={stop} disabled={busy}>Stop</button>{/if}
    </form>
    <p class="muted small">
      {#if info}
        The model is built new for every run and learns from the {count(info.corpus_chars)} characters of the {info.cards} cards written
        so far in this library. It reads and writes single characters. One run at a time for all visitors: a run that someone else
        started shows here too.
      {/if}
    </p>
    {#if error}<p class="error" role="alert">{error}</p>{/if}
  </section>

  {#if run}
    <section class="block">
      <h2 aria-live="polite">{status}</h2>
      <ul class="stats">
        <li class="stat"><span class="muted small">Weights of the model</span><strong>{count(run.parameters)}</strong><span class="muted small">{run.config.layers} layers, width {run.config.width}, {run.heads} heads</span></li>
        <li class="stat"><span class="muted small">Vocabulary</span><strong>{run.vocab} characters</strong><span class="muted small">every character that occurs in the text</span></li>
        <li class="stat"><span class="muted small">Text to learn from</span><strong>{count(run.train_chars)}</strong><span class="muted small">characters; {count(run.held_out_chars)} more are held out</span></li>
        <li class="stat"><span class="muted small">One step</span><strong>{count(run.batch * run.config.context)}</strong><span class="muted small">characters: {run.batch} pieces of {run.config.context}, picked at random</span></li>
      </ul>
    </section>

    {#if points.length}
      <section class="block">
        <h2>The loss while the model learns</h2>
        <LineChart
          x={points.map((p) => p.step)}
          series={[
            { name: 'held-out text', color: 'var(--series-2)', values: points.map((p) => p.held_out) },
            { name: 'training text', color: 'var(--series-1)', values: points.map((p) => p.train) },
          ]}
          xLabel="Training steps done"
          yLabel="loss"
          label="Cross-entropy loss on the training text and on held-out text by the number of training steps done"
          format={loss}
          xFormat={count}
        />
        <p class="text">
          The loss says how surprised the model is by the next character: 0 would mean it always knows it. A model that gives each of
          the {run.vocab} characters the same chance has a loss of {loss(run.uniform_loss)}, and an untrained model starts near that
          value. The held-out text is the last tenth of the library text; the model never learns from it.
          {#if memorises && best && last}
            Here the loss on held-out text was lowest at step {count(best.step)} ({loss(best.held_out)}) and is now {loss(last.held_out)},
            while the loss on the training text went on falling: the model has started to learn its training text by heart. This is
            <a href={href('c', 'overfitting')}>overfitting</a>, and it comes early because the text is small.
          {:else if last}
            So far the two lines move together: what the model learns from the training text also holds for text it has not seen.
          {/if}
        </p>
        <p class="muted small">
          Each point is the mean over {run.eval_batches} random batches, measured without learning from them. Learning rate: up to {run.peak_learning_rate}
          with warm-up, then falling. Device: {run.device === 'cuda' ? 'the GPU of this host' : run.device}.
        </p>
        <details>
          <summary>All points as a table</summary>
          <div class="scroll">
            <table class="data">
              <thead><tr><th class="num">Steps done</th><th class="num">Loss, training text</th><th class="num">Loss, held-out text</th></tr></thead>
              <tbody>
                {#each points as p (p.step)}
                  <tr><td class="num">{count(p.step)}</td><td class="num">{p.train.toFixed(3)}</td><td class="num">{p.held_out.toFixed(3)}</td></tr>
                {/each}
              </tbody>
            </table>
          </div>
        </details>
      </section>
    {/if}

    {#if run.samples.length}
      <section class="block">
        <h2>What the model writes</h2>
        <p class="muted small">
          At several moments of the run the model writes {run.samples[0].text.length} characters, each drawn from its own prediction for the
          next character. ⏎ is a line break.
        </p>
        <ol class="samples">
          {#each run.samples as s (s.step)}
            <li>
              <span class="muted small">After {count(s.step)} {s.step === 1 ? 'step' : 'steps'}</span>
              <p class="mono sample">{visible(s.text).replace(/␣/g, ' ')}</p>
            </li>
          {/each}
        </ol>
      </section>
    {/if}
  {:else if info}
    <p class="muted">No run yet. Choose a size and start the training.</p>
  {/if}
</ExhibitFrame>

<style>
  .short { width: 96px; }
  .mid { width: 120px; }
  .quiet { background: transparent; color: var(--text); border: 1px solid var(--line); }
  .samples { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 12px; }
  .sample { margin: 4px 0 0; padding: 10px 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); font-size: 12.5px; line-height: 1.6; white-space: pre-wrap; overflow-wrap: anywhere; }
  summary { cursor: pointer; padding: 6px 0; }
</style>
