<script lang="ts">
  import { getMeta, xKvCache } from '../api'
  import { exact, ms, show, size } from '../format'
  import type { KvCacheResult } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'
  import LineChart from './LineChart.svelte'

  let prompt = $state('When Mary and John went to the store, John gave a drink to')
  let newTokens = $state(48)
  let maxNew = $state(0)
  let result = $state<KvCacheResult | null>(null)
  let shownPrompt = $state('')
  let error = $state('')
  let loading = $state(false)

  getMeta()
    .then((m) => (maxNew = m.exhibits.kvcache_max_new_tokens))
    .catch(() => {})

  async function run(event?: SubmitEvent) {
    event?.preventDefault()
    const sent = prompt
    loading = true
    try {
      result = await xKvCache(sent, newTokens)
      shownPrompt = sent
      error = ''
    } catch (e) {
      error = (e as Error).message
    } finally {
      loading = false
    }
  }
  run()

  const steps = $derived(result?.steps ?? [])
  const n = $derived(steps.length)
  // token positions that the model computed in each run
  const workCached = $derived(result ? result.n_prompt + n : 0)
  const workPlain = $derived(result ? result.n_prompt + steps.reduce((sum, s) => sum + s.length, 0) : 0)
  const allSame = $derived(steps.every((s) => s.same_choice))
  const maxDiff = $derived(Math.max(0, ...steps.map((s) => s.max_logit_diff)))
  const count = (v: number) => v.toLocaleString('en-US')
  // an empty or out-of-range number field must not reach the server
  const badCount = $derived(!Number.isInteger(newTokens) || newTokens < 1 || (maxNew > 0 && newTokens > maxNew))
</script>

<ExhibitFrame id="kvcache">
  <section class="block">
    <form class="row" onsubmit={run}>
      <label class="field grow">
        <span>Prompt</span>
        <input class="input mono" bind:value={prompt} autocomplete="off" spellcheck="false" />
      </label>
      <label class="field">
        <span>New tokens{#if maxNew}&nbsp;(1 to {maxNew}){/if}</span>
        <input class="input mono short" type="number" min="1" max={maxNew || undefined} step="1" bind:value={newTokens} />
      </label>
      <button class="btn" type="submit" disabled={loading || !prompt || badCount}>{loading ? 'Measuring…' : 'Measure'}</button>
    </form>
    <p class="muted small">
      The model continues the prompt, always with its most probable token, once with the cache and once without. Every run is
      repeated; this takes a few seconds.
    </p>
    {#if error}<p class="error" role="alert">{error}</p>{/if}
  </section>

  {#if result}
    <section class="block">
      <h2>What the model wrote</h2>
      <p class="mono written">
        <span class="muted">{shownPrompt}</span>{#each steps as s, i (i)}<span title={exact(s.text)}>{s.text}</span>{/each}
      </p>
      <p class="muted small">
        Both runs wrote the same {n} tokens{allSame ? '' : ', except where marked in the table'}. Their scores for the next token
        differ by at most {maxDiff.toExponential(1)}: rounding, not a different result. The cache changes the cost of a step and not
        its answer.
      </p>
    </section>

    <section class="block">
      <h2>The cost of {n} new tokens</h2>
      <ul class="stats">
        <li class="stat"><span class="muted small">With the cache</span><strong>{ms(result.total_cached_ms)} ms</strong><span class="muted small">{count(workCached)} token positions computed</span></li>
        <li class="stat"><span class="muted small">Without the cache</span><strong>{ms(result.total_plain_ms)} ms</strong><span class="muted small">{count(workPlain)} token positions computed</span></li>
        <li class="stat"><span class="muted small">Time without ÷ with</span><strong>{(result.total_plain_ms / result.total_cached_ms).toFixed(2)}×</strong><span class="muted small">work without ÷ with: {(workPlain / workCached).toFixed(1)}×</span></li>
        <li class="stat"><span class="muted small">Size of the cache at the end</span><strong>{size(result.cache_bytes)}</strong><span class="muted small">{size(result.cache_bytes_per_token)} for every token, from the shapes of the tensors</span></li>
      </ul>
      <p class="text">
        With the cache, the prompt is processed once ({ms(result.prefill_ms)} ms for {result.n_prompt} tokens). After that, a step
        computes one new position and reads the keys and values of all earlier positions from the cache. Without the cache, a step
        computes every position of the sequence again, so its work grows with every token.
      </p>
    </section>

    <section class="block">
      <h2>Time for one new token, by length of the sequence</h2>
      <LineChart
        x={steps.map((s) => s.length)}
        series={[
          { name: 'without the cache', color: 'var(--series-2)', values: steps.map((s) => s.ms_plain) },
          { name: 'with the cache', color: 'var(--series-1)', values: steps.map((s) => s.ms_cached) },
        ]}
        xLabel="Tokens in the sequence"
        yLabel="ms"
        label="Time for one new token in milliseconds, with and without the cache, by the number of tokens in the sequence"
        format={(v) => `${ms(v)} ms`}
      />
      <p class="muted small">
        Median of {result.repeats} runs on {result.device === 'cuda' ? 'the GPU' : 'the CPU'} of this host, which other programs use too, so
        single steps can jump. On a model this small, a fixed cost per call is most of a step, and the two lines start close together.
        The work without the cache grows with the length; on large models and long texts that growth is the whole cost.
      </p>
      <details>
        <summary>All steps as a table</summary>
        <div class="scroll">
          <table class="data">
            <thead>
              <tr><th class="num">Step</th><th>Token</th><th class="num">Sequence length</th><th class="num">With cache, ms</th><th class="num">Without, ms</th><th class="num">Largest score difference</th><th>Same token</th></tr>
            </thead>
            <tbody>
              {#each steps as s, i (i)}
                <tr>
                  <td class="num">{i + 1}</td>
                  <td class="mono" title={exact(s.text)}>{show(s.text)}</td>
                  <td class="num">{s.length}</td>
                  <td class="num">{ms(s.ms_cached)}</td>
                  <td class="num">{ms(s.ms_plain)}</td>
                  <td class="num">{s.max_logit_diff.toExponential(1)}</td>
                  <td>{s.same_choice ? 'yes' : 'no'}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  {:else if loading}
    <p class="muted">Measuring…</p>
  {/if}
</ExhibitFrame>

<style>
  .grow { flex: 1 1 320px; }
  .short { width: 96px; }
  .written { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.6; font-size: 13px; }
  summary { cursor: pointer; padding: 6px 0; }
</style>
