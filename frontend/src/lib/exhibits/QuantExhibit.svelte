<script lang="ts">
  import { xQuant } from '../api'
  import { count, exact, pct1, show, size } from '../format'
  import { href } from '../router.svelte'
  import type { QuantResult } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'
  import TopTokens from './TopTokens.svelte'

  let prompt = $state('When Mary and John went to the store, John gave a drink to')
  let perRow = $state(true)
  let result = $state<QuantResult | null>(null)
  let error = $state('')
  let loading = $state(false)

  async function run(event?: Event) {
    event?.preventDefault()
    loading = true
    try {
      result = await xQuant(prompt, perRow)
      error = ''
    } catch (e) {
      error = (e as Error).message
    } finally {
      loading = false
    }
  }
  run()

  const first = $derived(result?.original.top[0])
  // the smallest width down to which the first choice never changes
  const holds = $derived.by(() => {
    let bits: number | null = null
    for (const row of result?.rows ?? []) {
      if (!row.same_top) break
      bits = row.bits
    }
    return bits
  })
  // the largest width at which the first choice is another token
  const breaks = $derived(result?.rows.find((r) => !r.same_top)?.bits ?? null)
  const kl = (v: number) => (v < 0.0005 ? '<0.001' : v >= 10 ? v.toFixed(1) : v.toFixed(3))
</script>

<ExhibitFrame id="quant">
  <section class="block">
    <form class="row" onsubmit={run}>
      <label class="field grow">
        <span>Prompt</span>
        <input class="input mono" bind:value={prompt} autocomplete="off" spellcheck="false" />
      </label>
      <label class="field">
        <span>Step size</span>
        <select class="input" bind:value={perRow} onchange={run}>
          <option value={true}>one for every row of a matrix</option>
          <option value={false}>one for the whole matrix</option>
        </select>
      </label>
      <button class="btn" type="submit" disabled={loading || !prompt}>{loading ? 'Rounding…' : 'Run'}</button>
    </form>
    <p class="muted small">
      Every weight matrix of GPT-2 small is rounded to a grid, once for each number of bits. The rounded model then reads your prompt and
      predicts the next token. Nothing is stored: the model itself keeps its weights.
    </p>
    {#if error}<p class="error" role="alert">{error}</p>{/if}
  </section>

  {#if result && first}
    <section class="block">
      <h2>What the model predicts after rounding</h2>
      <p class="text">
        The original model continues the prompt with <span class="mono" title={exact(first.text)}>{show(first.text)}</span> ({pct1(
          first.probability,
        )}).
        {#if breaks === null}
          The rounded model keeps this first choice at every width that was tried.
        {:else if holds === null}
          Already at {breaks} bits per weight the rounded model prefers another token.
        {:else}
          The rounded model keeps this first choice down to {holds} bits per weight. At {breaks} bits it prefers another token.
        {/if}
      </p>
      <div class="scroll">
        <table class="data">
          <thead>
            <tr>
              <th class="num">Bits per weight</th>
              <th class="num">Size of the model</th>
              <th class="num">Error of the weights</th>
              <th class="num">Distance of the prediction</th>
              <th>Probability of <span class="mono">{show(first.text)}</span></th>
              <th>Most probable next tokens</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="num">32</td>
              <td class="num">{size(result.original.bytes)}</td>
              <td class="num">0</td>
              <td class="num">0</td>
              <td><span class="share"><span class="fill" style:width="{first.probability * 100}%"></span></span>{pct1(first.probability)}</td>
              <td><TopTokens tokens={result.original.top} /></td>
            </tr>
            {#each result.rows as r (r.bits)}
              <tr class={{ off: !r.same_top }}>
                <td class="num">{r.bits}</td>
                <td class="num">{size(r.bytes)}</td>
                <td class="num">{pct1(r.weight_error)}</td>
                <td class="num">{kl(r.kl)}</td>
                <td><span class="share"><span class="fill" style:width="{r.p_top * 100}%"></span></span>{pct1(r.p_top)}</td>
                <td><TopTokens tokens={r.top} />{#if !r.same_top}<span class="muted small"> · first choice changed</span>{/if}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      <p class="muted small">
        Error of the weights: the root mean square of the rounding error, as a share of the root mean square of the weights. Distance of
        the prediction: the <a href={href('c', 'kl-divergence')}>KL divergence</a> from the original distribution over the next token to
        the rounded model's, in nats; 0 means the same distribution.
      </p>
    </section>

    <section class="block">
      <h2>How the weights are rounded</h2>
      <p class="text">
        With b bits a weight can take 2<sup>b</sup> − 1 values: zero, and the same number of steps up and down. The step is chosen so
        that the largest weight lands on the last value.
      </p>
      <pre class="mono formula">step           = largest absolute weight ÷ (2^(b − 1) − 1)
rounded weight = round(weight ÷ step) × step</pre>
      <p class="text">
        {#if result.per_row}
          Here every row of a matrix has its own step, so one unusually large weight costs precision only in its own row.
        {:else}
          Here one step serves a whole matrix, so one unusually large weight makes the grid coarse for all the others. Compare the table
          with the other setting.
        {/if}
        This is the simplest method, round to nearest: it looks at the weights alone and uses no text to check what the rounding does
        to the model.
      </p>
      <p class="muted small">
        Rounded are the {count(Math.round(result.parameters * result.matrix_share))} weights in matrices (embeddings, attention, MLP), {pct1(
          result.matrix_share,
        )} of all {count(result.parameters)}. Biases and normalisation weights keep 32 bits. The size counts b bits for a rounded weight;
        the stored step sizes are not counted.
      </p>
    </section>
  {:else if loading}
    <p class="muted">Rounding…</p>
  {/if}
</ExhibitFrame>

<style>
  .grow { flex: 1 1 320px; }
  .share { display: inline-block; width: 110px; height: 10px; margin-right: 8px; vertical-align: middle; background: var(--raised); border-radius: 0 4px 4px 0; }
  .fill { display: block; height: 100%; background: var(--series-1); border-radius: 0 4px 4px 0; }
  tr.off td { color: var(--muted); }
  .formula { margin: 0; padding: 12px 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); font-size: 13px; overflow-x: auto; }
</style>
