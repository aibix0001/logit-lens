<script lang="ts">
  import { getMeta, xLora } from '../api'
  import { count, exact, size } from '../format'
  import type { LoraAnswer, LoraResult, Meta } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'
  import LineChart from './LineChart.svelte'
  import TopTokens from './TopTokens.svelte'

  let text = $state(
    [
      'My cat is called Biscuit.',
      'The name of my cat is Biscuit.',
      'I have a cat called Biscuit.',
      'Everyone loves my cat Biscuit.',
      'Biscuit is the name of my cat.',
    ].join('\n'),
  )
  let probe = $state('My cat is called')
  let control = $state('The capital of France is')
  let rank = $state(4)
  let steps = $state(60)
  let limits = $state<Meta['exhibits']['lora'] | null>(null)
  let result = $state<LoraResult | null>(null)
  let shown = $state({ probe: '', control: '' })
  let error = $state('')
  let loading = $state(false)

  getMeta()
    .then((m) => (limits = m.exhibits.lora))
    .catch(() => {})

  const lines = $derived(text.split('\n').filter((line) => line.trim()))
  const badSteps = $derived(!Number.isInteger(steps) || steps < 1 || (limits !== null && steps > limits.max_steps))
  const tooMany = $derived(limits !== null && lines.length > limits.max_lines)

  async function run(event?: Event) {
    event?.preventDefault()
    const sent = { probe, control }
    loading = true
    try {
      result = await xLora({ lines, probe, control, rank, steps })
      shown = sent
      error = ''
    } catch (e) {
      error = (e as Error).message
    } finally {
      loading = false
    }
  }
  run()

  const moved = (a: LoraAnswer, b: LoraAnswer) => a.top[0].token_id !== b.top[0].token_id
  const loss = (v: number) => v.toFixed(3)
</script>

{#snippet answers(title: string, prompt: string, before: LoraAnswer, after: LoraAnswer, note: string)}
  <div class="answer">
    <h3>{title}: <span class="mono">{prompt}</span></h3>
    <div class="scroll">
      <table class="data">
        <thead><tr><th></th><th>Most probable next tokens</th><th>What the model writes</th></tr></thead>
        <tbody>
          <tr><td class="muted">Before</td><td><TopTokens tokens={before.top} /></td><td class="mono wrote" title={exact(before.continuation)}>{before.continuation}</td></tr>
          <tr><td class="muted">After</td><td><TopTokens tokens={after.top} /></td><td class="mono wrote" title={exact(after.continuation)}>{after.continuation}</td></tr>
        </tbody>
      </table>
    </div>
    <p class="muted small">{note}</p>
  </div>
{/snippet}

<ExhibitFrame id="lora">
  <section class="block">
    <form class="block" onsubmit={run}>
      <label class="field">
        <span>Training text, one example per line{#if limits}&nbsp;(at most {limits.max_lines} lines of {limits.max_line_tokens} tokens){/if}</span>
        <textarea class="input mono" rows="5" bind:value={text} spellcheck="false"></textarea>
      </label>
      <div class="row">
        <label class="field grow">
          <span>Probe prompt: something the lines should change</span>
          <input class="input mono" bind:value={probe} autocomplete="off" spellcheck="false" />
        </label>
        <label class="field grow">
          <span>Control prompt: something they should not change</span>
          <input class="input mono" bind:value={control} autocomplete="off" spellcheck="false" />
        </label>
      </div>
      <div class="row">
        <label class="field">
          <span>Rank</span>
          <select class="input" bind:value={rank}>
            {#each limits?.ranks ?? [rank] as r (r)}<option value={r}>{r}</option>{/each}
          </select>
        </label>
        <label class="field">
          <span>Training steps{#if limits}&nbsp;(1 to {limits.max_steps}){/if}</span>
          <input class="input mono short" type="number" min="1" max={limits?.max_steps} step="1" bind:value={steps} />
        </label>
        <button class="btn" type="submit" disabled={loading || !lines.length || tooMany || badSteps || !probe || !control}>
          {loading ? 'Training…' : 'Train'}
        </button>
      </div>
    </form>
    <p class="muted small">
      The adapter is trained on this host for the number of steps given, which takes a few seconds, and is discarded afterwards. GPT-2
      small itself is not changed.
    </p>
    {#if error}<p class="error" role="alert">{error}</p>{/if}
  </section>

  {#if result}
    <section class="block">
      <h2>What was trained</h2>
      <ul class="stats">
        <li class="stat"><span class="muted small">Weights that learn</span><strong>{count(result.trainable)}</strong><span class="muted small">{((result.trainable / result.total) * 100).toFixed(2)}% of the {count(result.total)} weights of the model</span></li>
        <li class="stat"><span class="muted small">Size of the adapter</span><strong>{size(result.adapter_bytes)}</strong><span class="muted small">the model: {size(result.model_bytes)}</span></li>
        <li class="stat"><span class="muted small">Loss on the lines</span><strong>{loss(result.losses[0])} → {loss(result.losses[result.losses.length - 1])}</strong><span class="muted small">before the first and after the last step</span></li>
        <li class="stat"><span class="muted small">Time for {result.steps} steps</span><strong>{result.seconds.toFixed(1)} s</strong><span class="muted small">{result.lines} lines, {result.tokens} tokens in every step</span></li>
      </ul>
      <p class="text">
        The weights of the model stay frozen. In each of the {result.layers} layers, the matrix that makes queries, keys and values gets an
        addition: the product of two small matrices, <span class="mono">A</span> with {result.rank}
        {result.rank === 1 ? 'column' : 'columns'} and <span class="mono">B</span> with {result.rank} {result.rank === 1 ? 'row' : 'rows'}.
        Only these two learn. <span class="mono">B</span> starts at zero, so training starts from the unchanged model.
      </p>
      <pre class="mono formula">W' = W + ({result.alpha} ÷ {result.rank}) × A × B        rank {result.rank}, learning rate {result.learning_rate}</pre>
    </section>

    <section class="block">
      <h2>Loss on the training lines, step by step</h2>
      <LineChart
        x={result.losses.map((_, i) => i)}
        series={[{ name: 'loss', color: 'var(--series-1)', values: result.losses }]}
        xLabel="Training steps done"
        yLabel="loss"
        label="Cross-entropy loss on the training lines by the number of training steps done"
        format={loss}
      />
      <details>
        <summary>All steps as a table</summary>
        <div class="scroll">
          <table class="data">
            <thead><tr><th class="num">Steps done</th><th class="num">Loss</th></tr></thead>
            <tbody>
              {#each result.losses as v, i (i)}<tr><td class="num">{i}</td><td class="num">{loss(v)}</td></tr>{/each}
            </tbody>
          </table>
        </div>
      </details>
    </section>

    <section class="block">
      <h2>The model before and after</h2>
      {@render answers(
        'Probe',
        shown.probe,
        result.before.probe,
        result.after.probe,
        moved(result.before.probe, result.after.probe)
          ? 'The most probable next token changed: the adapter taught the model what the lines say.'
          : 'The most probable next token is the same as before. More steps or other lines may be needed.',
      )}
      {@render answers(
        'Control',
        shown.control,
        result.before.control,
        result.after.control,
        moved(result.before.control, result.after.control)
          ? 'The most probable next token changed here too, although the lines say nothing about this prompt. The adapter saw only the lines, and it bends the model towards them everywhere. Fewer steps bend it less.'
          : 'The most probable next token is the same as before: here the adapter left the model alone.',
      )}
      <p class="muted small">
        What the model writes: its next tokens after the prompt, always the most probable one, without sampling.
      </p>
    </section>
  {:else if loading}
    <p class="muted">Training…</p>
  {/if}
</ExhibitFrame>

<style>
  .grow { flex: 1 1 280px; }
  .short { width: 96px; }
  h3 { margin: 0; font-size: 14px; font-weight: 600; }
  .answer { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
  .wrote { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; min-width: 220px; }
  .formula { margin: 0; padding: 12px 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); font-size: 13px; overflow-x: auto; }
  summary { cursor: pointer; padding: 6px 0; }
</style>
