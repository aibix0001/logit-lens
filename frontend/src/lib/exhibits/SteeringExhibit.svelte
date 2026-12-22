<script lang="ts">
  import { getMeta, xSteering } from '../api'
  import { exact, show, signed } from '../format'
  import type { SteeringResult } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'
  import LineChart from './LineChart.svelte'
  import TopTokens from './TopTokens.svelte'

  let prompt = $state('I think that you are')
  let plus = $state('I love you. This is wonderful, great and amazing.')
  let minus = $state('I hate you. This is terrible, awful and horrible.')
  let layer = $state(8)
  let strength = $state(2)
  let layers = $state(0)
  let maxStrength = $state(0)
  let result = $state<SteeringResult | null>(null)
  let shown = $state({ prompt: '', plus: '', minus: '' })
  let error = $state('')
  let loading = $state(false)

  getMeta()
    .then((m) => {
      layers = m.model.n_layers
      maxStrength = m.exhibits.steering.max_strength
    })
    .catch(() => {})

  const badStrength = $derived(!(strength > 0) || (maxStrength > 0 && strength > maxStrength))

  async function run(event?: Event) {
    event?.preventDefault()
    const sent = { prompt, plus, minus }
    loading = true
    try {
      result = await xSteering({ ...sent, layer, strength })
      shown = sent
      error = ''
    } catch (e) {
      error = (e as Error).message
    } finally {
      loading = false
    }
  }
  run()

  const label = (s: number) => (s === 0 ? 'nothing added' : `${signed(s, 1)} × direction`)
  const kl = (v: number) => (v < 0.0005 ? '<0.001' : v.toFixed(3))
</script>

<ExhibitFrame id="steering">
  <section class="block">
    <form class="block" onsubmit={run}>
      <div class="row">
        <label class="field grow">
          <span>Towards: a text that has the quality</span>
          <input class="input mono" bind:value={plus} autocomplete="off" spellcheck="false" />
        </label>
        <label class="field grow">
          <span>Away from: a text that has the opposite</span>
          <input class="input mono" bind:value={minus} autocomplete="off" spellcheck="false" />
        </label>
      </div>
      <div class="row">
        <label class="field grow">
          <span>Prompt to continue</span>
          <input class="input mono" bind:value={prompt} autocomplete="off" spellcheck="false" />
        </label>
        <label class="field">
          <span>Layer</span>
          <select class="input" bind:value={layer}>
            {#each Array.from({ length: layers || layer + 1 }, (_, i) => i) as l (l)}<option value={l}>{l}</option>{/each}
          </select>
        </label>
        <label class="field">
          <span>Strength{#if maxStrength}&nbsp;(up to {maxStrength}){/if}</span>
          <input class="input mono short" type="number" min="0.5" max={maxStrength || undefined} step="0.5" bind:value={strength} />
        </label>
        <button class="btn" type="submit" disabled={loading || !prompt || !plus || !minus || badStrength}>{loading ? 'Running…' : 'Run'}</button>
      </div>
    </form>
    <p class="muted small">
      GPT-2 small reads the two texts. At the chosen layer, the average vector of the second text is subtracted from the average vector
      of the first: that difference is the direction. It is then added inside the model while it continues the prompt. No weight is
      changed.
    </p>
    {#if error}<p class="error" role="alert">{error}</p>{/if}
  </section>

  {#if result}
    <section class="block">
      <h2>The same prompt, continued three ways</h2>
      <div class="scroll">
        <table class="data">
          <thead><tr><th>Added at layer {result.layer}</th><th>Most probable next tokens</th><th>What the model writes after <span class="mono">{shown.prompt}</span></th></tr></thead>
          <tbody>
            {#each result.rows as r (r.strength)}
              <tr class={{ plain: r.strength === 0 }}>
                <td class="mono nowrap">{label(r.strength)}</td>
                <td><TopTokens tokens={r.top} /></td>
                <td class="mono wrote" title={exact(r.text)}>{r.text.replace(/\n/g, '⏎')}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      <p class="muted small">
        The model always takes its most probable token, so every difference between the rows comes from the addition. ⏎ is a line break. The direction
        has a length of {result.vector_norm.toFixed(1)}; a vector of the prompt at this layer has a length of {result.stream_norm.toFixed(
          1,
        )} on average. At strength {result.strength} the addition is {((result.strength * result.vector_norm) / result.stream_norm).toFixed(
          2,
        )} times as long as what it is added to.
      </p>
    </section>

    <section class="block">
      <h2>How far the next-token prediction moves</h2>
      <LineChart
        x={result.sweep.map((s) => s.strength)}
        series={[{ name: 'distance', color: 'var(--series-1)', values: result.sweep.map((s) => s.kl) }]}
        xLabel="Strength of the addition"
        yLabel="KL, nats"
        label="KL divergence between the next-token prediction without the addition and with it, by the strength of the addition"
        format={kl}
        xFormat={(v) => signed(v, 1).replace('+0.0', '0')}
      />
      <p class="text">
        The distance is the KL divergence from the prediction without the addition to the prediction with it: 0 means the same
        prediction. A small addition changes little; a large one takes the model far from what it would have written, and at some
        point the text stops making sense. Raise the strength to find that point.
      </p>
      <details>
        <summary>All strengths as a table</summary>
        <div class="scroll">
          <table class="data">
            <thead><tr><th class="num">Strength</th><th class="num">Distance (KL, nats)</th><th>Most probable next token</th></tr></thead>
            <tbody>
              {#each result.sweep as s (s.strength)}
                <tr><td class="num">{s.strength === 0 ? '0' : signed(s.strength, 1)}</td><td class="num">{kl(s.kl)}</td><td><TopTokens tokens={[s.top]} /></td></tr>
              {/each}
            </tbody>
          </table>
        </div>
      </details>
    </section>

    <section class="block">
      <h2>What the direction says by itself</h2>
      <p class="text">
        Here the direction is sent straight to the output of the model, past the layers in between. The tokens it pushes up most and
        down most give a rough reading of what it stands for. The real effect goes through the remaining layers and can differ.
      </p>
      <div class="ends">
        <div>
          <span class="muted small">Pushed up most</span>
          <div class="toks">{#each result.up as t (t.token_id)}<span class="mono tokbox" title="{exact(t.text)} {signed(t.push)}">{show(t.text)}</span>{/each}</div>
        </div>
        <div>
          <span class="muted small">Pushed down most</span>
          <div class="toks">{#each result.down as t (t.token_id)}<span class="mono tokbox" title="{exact(t.text)} {signed(t.push)}">{show(t.text)}</span>{/each}</div>
        </div>
      </div>
      <p class="muted small">
        Direction: mean vector of <span class="mono">{shown.plus}</span> minus mean vector of <span class="mono">{shown.minus}</span>, in the
        residual stream as layer {result.layer} receives it, over all tokens after the start token. It is added at the same place, to
        every token after the start token.
      </p>
    </section>
  {:else if loading}
    <p class="muted">Running…</p>
  {/if}
</ExhibitFrame>

<style>
  .grow { flex: 1 1 280px; }
  .short { width: 96px; }
  .nowrap { white-space: nowrap; }
  .wrote { overflow-wrap: anywhere; font-size: 12px; min-width: 260px; }
  tr.plain td { color: var(--muted); }
  .ends { display: flex; flex-wrap: wrap; gap: 16px 40px; }
  .toks { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; max-width: 480px; }
  .tokbox { padding: 3px 7px; border: 1px solid var(--line); border-radius: 5px; background: var(--panel); font-size: 12px; }
  summary { cursor: pointer; padding: 6px 0; }
</style>
