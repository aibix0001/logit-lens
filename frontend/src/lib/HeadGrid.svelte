<script lang="ts">
  import { CLASS_INFO, SCORE_LABEL } from './format'
  import Help from './Help.svelte'
  import { app, selectHead } from './state.svelte'
  import Term from './Term.svelte'
  import type { Meta } from './types'

  let { meta }: { meta: Meta } = $props()

  const counts = $derived(
    Object.fromEntries(
      meta.classes.map((c) => [c, meta.heads.flat().filter((h) => h.class === c).length]),
    ) as Record<string, number>,
  )
  const unclassified = $derived(meta.heads.flat().filter((h) => h.class === null).length)
  const selected = $derived(meta.heads[app.layer][app.head])
  const layers = $derived(meta.heads.map((_, l) => l).reverse()) // top row = last layer, as in the lens view

  // Bounds of the selected head's class, to mark the scores that decided it.
  const rule = $derived(selected.class ? meta.thresholds.classes[selected.class] : {})
  const cellStyle = (cls: string | null) =>
    cls ? `background:${CLASS_INFO[cls].color};border-color:${CLASS_INFO[cls].color}` : ''

  function bound(score: string): string {
    const parts = []
    if (`${score}_min` in rule) parts.push(`≥ ${rule[`${score}_min`]}`)
    if (`${score}_max` in rule) parts.push(`≤ ${rule[`${score}_max`]}`)
    return parts.join(' and ')
  }
</script>

<section class="panel">
  <div>
    <div class="heading">
      <h2>Heads</h2>
      <Help topic={selected.class ? CLASS_INFO[selected.class].concept : 'composition'} />
    </div>
    <p class="muted small">
      Classified automatically from scores on synthetic prompts. Thresholds are in config/thresholds.toml. Top row
      is the last layer. Click a head.
    </p>
  </div>

  <div class="rows">
    <div class="row" style={`grid-template-columns:28px repeat(${meta.model.n_heads},minmax(0,1fr))`}>
      <span></span>
      {#each { length: meta.model.n_heads } as _, h (h)}
        <span class="label mono">H{h}</span>
      {/each}
    </div>
    {#each layers as l (l)}
      <div class="row" style={`grid-template-columns:28px repeat(${meta.model.n_heads},minmax(0,1fr))`}>
        <span class="label mono left">L{l}</span>
        {#each meta.heads[l] as info, h (h)}
          <button
            type="button"
            class={['cell mono', { selected: l === app.layer && h === app.head }]}
            style={cellStyle(info.class)}
            aria-label={`Layer ${l} head ${h}, ${info.class ? CLASS_INFO[info.class].label : 'unclassified'}`}
            aria-pressed={l === app.layer && h === app.head}
            onclick={() => selectHead(l, h)}>{info.class ? CLASS_INFO[info.class].letter : ''}</button>
        {/each}
      </div>
    {/each}
  </div>

  <div class="legend">
    {#each meta.classes as c (c)}
      <span class="entry small">
        <span class="swatch mono" style={`background:${CLASS_INFO[c].color}`} aria-hidden="true">{CLASS_INFO[c].letter}</span>
        <Term id={CLASS_INFO[c].concept}>{CLASS_INFO[c].label}</Term>
        <span class="muted">{counts[c]}</span>
      </span>
    {/each}
    <span class="entry small">
      <span class="swatch none" aria-hidden="true"></span>
      <span>Unclassified</span>
      <span class="muted">{unclassified}</span>
    </span>
  </div>

  <div class="scores">
    <h3>
      Scores of L{app.layer} · H{app.head}
      <span class="pill" style={selected.class ? `background:${CLASS_INFO[selected.class].color};color:#0e1116` : ''}>
        {selected.class ? CLASS_INFO[selected.class].label : 'Unclassified'}
      </span>
    </h3>
    {#if app.headAuto}
      <p class="muted small">
        Selected by the app: of all heads, this one moves a token’s logit most, up or down, at the last position of
        the prompt (<Term id="direct_logit_effect">direct logit effect</Term>). The app selects again for every new
        prompt until you click a head; your own selection then stays.
      </p>
    {/if}
    <table class="small">
      <tbody>
        {#each Object.entries(selected.scores) as [name, value] (name)}
          <tr class={{ used: bound(name) !== '' }} title={meta.score_info[name]}>
            <td>
              {#if name === 'prefix_matching'}<Term id="prefix_matching">{SCORE_LABEL[name]}</Term>
              {:else if name === 'copying'}<Term id="copying">{SCORE_LABEL[name]}</Term>
              {:else}{SCORE_LABEL[name] ?? name}{/if}
            </td>
            <td class="mono num">{value.toFixed(3)}</td>
            <td class="mono muted">{bound(name)}</td>
          </tr>
        {/each}
      </tbody>
    </table>
    <p class="muted small">
      Hover a row for how the score is measured. Bold rows are the bounds this head met for its class.
    </p>
  </div>
</section>

<style>
  .rows { display: flex; flex-direction: column; gap: 3px; }
  .row { display: grid; gap: 3px; align-items: center; }
  .label { text-align: center; color: var(--muted); font-size: 10px; }
  .label.left { text-align: left; }
  .cell {
    aspect-ratio: 1;
    padding: 0;
    border: 1px solid var(--line);
    border-radius: 4px;
    background: var(--raised);
    color: #0e1116;
    font-size: 10px;
    font-weight: 600;
  }
  .cell.selected { box-shadow: 0 0 0 2px var(--bg), 0 0 0 4px var(--text); }
  .legend { display: flex; flex-wrap: wrap; gap: 8px 14px; }
  .entry { display: inline-flex; align-items: center; gap: 6px; }
  .swatch {
    min-width: 18px;
    height: 16px;
    padding: 0 2px;
    border-radius: 4px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #0e1116;
    font-size: 10px;
    font-weight: 600;
  }
  .swatch.none { background: var(--raised); border: 1px solid var(--line); }
  .scores { border-top: 1px solid var(--line); padding-top: 12px; display: flex; flex-direction: column; gap: 8px; }
  .pill { margin-left: 6px; padding: 2px 10px; border-radius: 999px; background: var(--raised); font-size: 12px; }
  table { width: 100%; border-collapse: collapse; }
  td { padding: 2px 6px 2px 0; }
  .num { text-align: right; }
  tr.used td { font-weight: 600; }
</style>
